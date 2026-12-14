use crate::{flow_context::FlowContext, flow_trait::Flow, pom_rebuild::peer_rebuilds_proof};
use keryx_core::debug;
use keryx_p2p_lib::{
    IncomingRoute, Router,
    common::ProtocolError,
    convert::{
        block::{EncodedPomProof, PomWireFormat},
        header::HeaderFormat,
    },
    dequeue_with_request_id, make_message, make_response,
    pb::{BlockNotFoundMessage, InvRelayBlockMessage, KaspadMessage, RejectMessage, kaspad_message::Payload},
};
use keryx_hashes::Hash;
use std::sync::Arc;

/// First protocol version that understands `BlockNotFound`.
pub(crate) const BLOCK_NOT_FOUND_PROTOCOL_VERSION: u32 = 15;

/// The reply to a request for a block we cannot serve in full. Older peers only know `Reject`.
fn cannot_serve_reply(protocol_version: u32, hash: Hash, reason: String, request_id: u32) -> KaspadMessage {
    if protocol_version >= BLOCK_NOT_FOUND_PROTOCOL_VERSION {
        make_response!(Payload::BlockNotFound, BlockNotFoundMessage { hash: Some(hash.into()) }, request_id)
    } else {
        make_message!(Payload::Reject, RejectMessage { reason })
    }
}

pub struct HandleRelayBlockRequests {
    ctx: FlowContext,
    router: Arc<Router>,
    incoming_route: IncomingRoute,
    header_format: HeaderFormat,
    pom_format: PomWireFormat,
    protocol_version: u32,
}

#[async_trait::async_trait]
impl Flow for HandleRelayBlockRequests {
    fn router(&self) -> Option<Arc<Router>> {
        Some(self.router.clone())
    }

    async fn start(&mut self) -> Result<(), ProtocolError> {
        self.start_impl().await
    }
}

impl HandleRelayBlockRequests {
    pub fn new(
        ctx: FlowContext,
        router: Arc<Router>,
        incoming_route: IncomingRoute,
        header_format: HeaderFormat,
        pom_format: PomWireFormat,
        protocol_version: u32,
    ) -> Self {
        Self { ctx, router, incoming_route, header_format, pom_format, protocol_version }
    }

    async fn start_impl(&mut self) -> Result<(), ProtocolError> {
        // We begin by sending the current sink to the new peer. This is to help nodes to exchange
        // state even if no new blocks arrive for some reason.
        // Note: in go-keryxd this was done via a dedicated one-time flow.
        self.send_sink().await?;

        loop {
            let (msg, request_id) = dequeue_with_request_id!(self.incoming_route, Payload::RequestRelayBlocks)?;
            let rebuildable_tiers = msg.rebuildable_tiers;
            let hashes: Vec<_> = msg.try_into()?;

            let session = self.ctx.consensus().unguarded_session();

            for hash in hashes {
                let block = match session.async_get_block(hash).await {
                    Ok(block) => block,
                    Err(e) => {
                        debug!("cannot serve block {} to peer {}: {}", hash, self.router, e);
                        self.router.enqueue(cannot_serve_reply(self.protocol_version, hash, e.to_string(), request_id)).await?;
                        continue;
                    }
                };
                self.ctx.warn_if_serving_naked_pom_block(&block);
                let proof = if peer_rebuilds_proof(&self.ctx.config, &block, rebuildable_tiers) {
                    EncodedPomProof::default()
                } else {
                    self.ctx.encode_pom_proof_cached(self.pom_format, &block)
                };
                self.router
                    .enqueue(make_response!(
                        Payload::Block,
                        (self.header_format, proof, &block).into(),
                        request_id
                    ))
                    .await?;
                debug!("relayed block with hash {} to peer {}", hash, self.router);
            }
        }
    }

    async fn send_sink(&mut self) -> Result<(), ProtocolError> {
        let session = self.ctx.consensus().unguarded_session();
        let is_in_transitional_ibd_state = session.async_is_consensus_in_transitional_ibd_state().await;
        drop(session);
        // The sink may miss block body while in a transitional state, hence syncing with others must be prevented in the meanwhile
        if is_in_transitional_ibd_state {
            return Ok(());
        }
        let sink = self.ctx.consensus().unguarded_session().async_get_sink().await;
        if sink == self.ctx.config.genesis.hash {
            return Ok(());
        }
        self.router.enqueue(make_message!(Payload::InvRelayBlock, InvRelayBlockMessage { hash: Some(sink.into()) })).await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unservable_block_reply_follows_the_protocol_version() {
        let hash = Hash::from_u64_word(7);
        let old = cannot_serve_reply(BLOCK_NOT_FOUND_PROTOCOL_VERSION - 1, hash, "missing".to_string(), 42);
        assert!(matches!(old.payload, Some(Payload::Reject(RejectMessage { reason })) if reason == "missing"));
        let new = cannot_serve_reply(BLOCK_NOT_FOUND_PROTOCOL_VERSION, hash, "missing".to_string(), 42);
        assert_eq!(new.response_id, 42);
        assert!(matches!(new.payload, Some(Payload::BlockNotFound(BlockNotFoundMessage { hash: Some(h) })) if h == hash.into()));
    }
}
