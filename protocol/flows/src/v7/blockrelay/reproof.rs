//! Bounded per-peer proof repair, independent of live block inventory processing.
use crate::{
    flow_context::{FlowContext, RequestScope},
    flow_trait::Flow,
};
use keryx_consensus_core::{block::Block, blockstatus::BlockStatus, config::params::POM_PROOF_SERVE_DEPTH_DAA};
use keryx_core::{debug, info};
use keryx_hashes::Hash;
use keryx_p2p_lib::{
    IncomingRoute, Router,
    common::{DEFAULT_TIMEOUT, ProtocolError},
    convert::header::{HeaderFormat, Versioned},
    make_request,
    pb::{KaspadMessage, RequestRelayBlocksMessage, kaspad_message::Payload},
};
use std::{sync::Arc, time::Duration};

const POM_REPROOF_MIN_INTERVAL: Duration = Duration::from_secs(1);

/// Exactly one repair flow per peer. One in-flight block, a capacity-one response route,
/// and the existing bounded/deduplicated global queue provide backpressure. There are no
/// per-candidate tasks. Live relay flows never await this flow or consume its responses.
pub struct PomReproofFlow {
    ctx: FlowContext,
    router: Arc<Router>,
    msg_route: IncomingRoute,
    header_format: HeaderFormat,
}

#[async_trait::async_trait]
impl Flow for PomReproofFlow {
    fn router(&self) -> Option<Arc<Router>> {
        Some(self.router.clone())
    }
    async fn start(&mut self) -> Result<(), ProtocolError> {
        self.start_impl().await
    }
}

impl PomReproofFlow {
    pub fn new(ctx: FlowContext, router: Arc<Router>, header_format: HeaderFormat) -> Self {
        let msg_route = router.subscribe_with_capacity(vec![], 1);
        Self { ctx, router, msg_route, header_format }
    }

    async fn start_impl(&mut self) -> Result<(), ProtocolError> {
        let mut interval = tokio::time::interval_at(tokio::time::Instant::now() + POM_REPROOF_MIN_INTERVAL, POM_REPROOF_MIN_INTERVAL);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            // An idle flow must terminate when Router::close drops its route sender.
            tokio::select! {
                msg = self.msg_route.recv() => return Err(if msg.is_none() {
                    ProtocolError::ConnectionClosed
                } else {
                    ProtocolError::Other("unsolicited PoM repair response")
                }),
                _ = interval.tick() => {}
            }
            let Some(hash) = self.ctx.take_pom_reproof_candidates(1).into_iter().next() else { continue };
            let session = self.ctx.consensus().unguarded_session();
            if session.async_get_block_status(hash).await == Some(BlockStatus::StatusHeaderOnly) {
                self.ctx.abandon_pom_reproof(hash);
                debug!("PoM re-proof: {} is header-only here, dropped from the re-fetch queue", hash);
                continue;
            }
            if let Ok(header) = session.async_get_header(hash).await {
                let sink_daa = session.async_get_sink_daa_score_timestamp().await.daa_score;
                if sink_daa.saturating_sub(header.daa_score) > POM_PROOF_SERVE_DEPTH_DAA {
                    self.ctx.abandon_pom_reproof(hash);
                    debug!("PoM re-proof: {} is below the proof serve depth, dropped from the re-fetch queue", hash);
                    continue;
                }
            }
            drop(session);
            if let Err(e) = self.try_readopt_pom_proof(hash).await {
                self.ctx.enqueue_pom_reproof(hash);
                // Never reuse a response route after a timeout: a late response could belong
                // to the previous request. Flow::launch closes this connection on error.
                return Err(e);
            }
        }
    }

    /// Re-fetches a block whose possession proof is missing locally and adopts the proof it
    /// carries. Every path that fails to obtain a usable proof re-queues the hash at the tail, so
    /// another peer (or the same one, once healed itself) gets a turn.
    ///
    /// Two cases: the block is stored but naked (graft the proof onto it), or it was never
    /// inserted because the proof-required relay path skipped it (submit the proof-carrying block
    /// through the enforcing path — there is no stored header to graft onto).
    async fn try_readopt_pom_proof(&mut self, requested_hash: Hash) -> Result<(), ProtocolError> {
        let Some((block, request_scope)) = self.request_block(requested_hash).await? else {
            self.ctx.enqueue_pom_reproof(requested_hash);
            return Ok(());
        };
        request_scope.report_obtained();
        let Some(proof) = block.pom_proof else {
            self.ctx.enqueue_pom_reproof(requested_hash);
            debug!("PoM re-proof: peer {} also serves {} without its proof — re-queued", self.router, requested_hash);
            return Ok(());
        };
        let session = self.ctx.consensus().unguarded_session();
        // Adoption grafts the proof onto a block we already store. A block skipped by the
        // proof-required relay path was never inserted, so there is no stored header to graft
        // onto — submit the proof-carrying block itself through the enforcing path instead.
        if session.async_get_block_status(requested_hash).await.is_none() {
            let block =
                Block { header: block.header, transactions: block.transactions, pom_proof: Some(proof), pom_tier: block.pom_tier };
            match session.validate_and_insert_block(block).block_task.await {
                Ok(_) => info!("PoM re-proof: inserted {} with the proof served by peer {}", requested_hash, self.router),
                Err(e) => {
                    self.ctx.enqueue_pom_reproof(requested_hash);
                    debug!(
                        "PoM re-proof: proof-carrying {} from peer {} still rejected: {} — re-queued",
                        requested_hash, self.router, e
                    );
                }
            }
            return Ok(());
        }
        match session.async_adopt_pom_proof(requested_hash, (*proof).clone()).await {
            Ok(true) => info!("PoM re-proof: adopted the possession proof of {} from peer {}", requested_hash, self.router),
            Ok(false) => {}
            Err(e) => {
                self.ctx.enqueue_pom_reproof(requested_hash);
                debug!("PoM re-proof: proof of {} from peer {} not adopted: {} — re-queued", requested_hash, self.router, e);
            }
        }
        Ok(())
    }

    async fn request_block(&mut self, requested_hash: Hash) -> Result<Option<(Block, RequestScope<Hash>)>, ProtocolError> {
        let Some(request_scope) = self.ctx.try_adding_block_request(requested_hash) else { return Ok(None) };
        self.router
            .enqueue(make_request!(
                Payload::RequestRelayBlocks,
                RequestRelayBlocksMessage { hashes: vec![requested_hash.into()], rebuildable_tiers: 0 },
                self.msg_route.id()
            ))
            .await?;
        let msg = tokio::time::timeout(DEFAULT_TIMEOUT, self.msg_route.recv())
            .await
            .map_err(|_| ProtocolError::Timeout(DEFAULT_TIMEOUT))?
            .ok_or(ProtocolError::ConnectionClosed)?;
        let Some(block) = parse_repair_response(msg, requested_hash, self.header_format)? else {
            debug!("PoM re-proof: peer {} cannot serve {}", self.router, requested_hash);
            return Ok(None);
        };
        Ok(Some((block, request_scope)))
    }
}

/// The requested block, or `None` when the peer answers that it cannot serve it.
fn parse_repair_response(msg: KaspadMessage, requested: Hash, header_format: HeaderFormat) -> Result<Option<Block>, ProtocolError> {
    let (served, block) = match msg.payload {
        Some(Payload::Block(block)) => {
            let block: Block = Versioned(header_format, block).try_into()?;
            (block.hash(), Some(block))
        }
        Some(Payload::BlockNotFound(not_found)) => {
            let hash = not_found.hash.ok_or(ProtocolError::Other("BlockNotFound without a hash"))?;
            (hash.try_into()?, None)
        }
        payload => return Err(ProtocolError::UnexpectedMessage("Block | BlockNotFound", payload.as_ref().map(|p| p.into()))),
    };
    if served != requested {
        return Err(ProtocolError::OtherOwned(format!("requested PoM repair block {} but got block {}", requested, served)));
    }
    Ok(block)
}

#[cfg(test)]
mod tests {
    use super::*;
    use keryx_consensus_core::header::Header;
    use keryx_p2p_lib::{
        convert::block::EncodedPomProof,
        make_message,
        pb::{BlockNotFoundMessage, RejectMessage},
    };

    #[test]
    fn repair_response_tells_a_missing_block_from_a_bad_answer() {
        let format = HeaderFormat::Compressed;
        let mut header = Header::from_precomputed_hash(Default::default(), vec![]);
        header.finalize();
        let block = Block::from_header(header);
        let hash = block.hash();
        let parse = |msg| parse_repair_response(msg, hash, format);

        let served = make_message!(Payload::Block, (format, EncodedPomProof::default(), &block).into());
        assert_eq!(parse(served).unwrap().map(|b| b.hash()), Some(hash));
        let missing = |hash| make_message!(Payload::BlockNotFound, BlockNotFoundMessage { hash });
        assert!(parse(missing(Some(hash.into()))).unwrap().is_none());
        assert!(parse(missing(Some(Hash::from_u64_word(9).into()))).is_err());
        assert!(parse(missing(None)).is_err());
        assert!(parse(make_message!(Payload::Reject, RejectMessage { reason: String::new() })).is_err());
    }
}
