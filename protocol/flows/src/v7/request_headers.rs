use std::{cmp::max, mem::size_of, sync::Arc};

use keryx_consensus_core::{api::ConsensusApi, header::Header};
use keryx_core::warn;
use keryx_hashes::Hash;
use keryx_p2p_lib::{
    IncomingRoute, Router,
    common::ProtocolError,
    convert::header::HeaderFormat,
    dequeue, dequeue_with_request_id, make_response,
    pb::{self, BlockHeadersMessage, DoneHeadersMessage, kaspad_message::Payload},
};
use log::debug;

use crate::{flow_context::FlowContext, flow_trait::Flow};

/// First protocol version receiving the pruning proof and the trusted data in chunks.
pub(crate) const IBD_CHUNKS_PROTOCOL_VERSION: u32 = 15;

pub(crate) const HEADERS_CHUNK_SIZE: usize = 20 * 1024 * 1024;

pub struct RequestHeadersFlow {
    ctx: FlowContext,
    router: Arc<Router>,
    incoming_route: IncomingRoute,
    header_format: HeaderFormat,
}

#[async_trait::async_trait]
impl Flow for RequestHeadersFlow {
    fn router(&self) -> Option<Arc<Router>> {
        Some(self.router.clone())
    }

    async fn start(&mut self) -> Result<(), ProtocolError> {
        self.start_impl().await
    }
}

impl RequestHeadersFlow {
    pub fn new(ctx: FlowContext, router: Arc<Router>, incoming_route: IncomingRoute, header_format: HeaderFormat) -> Self {
        Self { ctx, router, incoming_route, header_format }
    }

    async fn start_impl(&mut self) -> Result<(), ProtocolError> {
        const MAX_BLOCKS: usize = 1 << 10;
        // Internal consensus logic requires that `max_blocks > mergeset_size_limit`

        #[allow(clippy::arithmetic_side_effects, reason = "self.ctx.config.mergeset_size_limit() << usize::MAX")]
        let max_blocks = max(MAX_BLOCKS, self.ctx.config.mergeset_size_limit() as usize + 1);
        let header_format = self.header_format;

        loop {
            let (msg, request_id) = dequeue_with_request_id!(self.incoming_route, Payload::RequestHeaders)?;
            let (high, mut low) = msg.try_into()?;

            let consensus = self.ctx.consensus();
            debug!("Received RequestHeaders: high {}, low {}", high, low);

            {
                // Keep the validated endpoints available through the first batch read.
                let mut session = consensus.session().await;
                if !session.async_is_chain_ancestor_of(low, high).await? {
                    return Err(ProtocolError::OtherOwned(format!(
                        "get_hashes_between's low hash {} is not a chain ancestor of {}",
                        low, high
                    )));
                }

                // max_blocks MUST be > merge_set_size_limit
                while low != high {
                    debug!("Getting block headers between {} and {}", high, low);

                    // We spawn the I/O-intensive operation of reading a bunch of headers as a tokio blocking task.
                    // `spawn_blocking` consumes the session, so pruning can proceed while `enqueue` waits
                    // for outbound queue capacity or we wait for RequestNextHeaders.
                    let (block_headers, last) =
                        session.spawn_blocking(move |c| Self::get_headers_between(c, low, high, max_blocks)).await?;
                    debug!("Got {} header hashes above {}", block_headers.len(), low);
                    low = last;
                    for block_headers in header_chunks(block_headers.into_iter(), HEADERS_CHUNK_SIZE, header_format) {
                        self.router
                            .enqueue(make_response!(Payload::BlockHeaders, BlockHeadersMessage { block_headers }, request_id))
                            .await?;

                        dequeue!(self.incoming_route, Payload::RequestNextHeaders)?;
                    }
                    if low == high {
                        break;
                    }
                    session = consensus.session().await;
                }
            }

            self.router.enqueue(make_response!(Payload::DoneHeaders, DoneHeadersMessage {}, request_id)).await?;
        }
    }

    /// Helper function to get a bunch of headers between `low` and `high`.
    /// Returns the hash of the highest block obtained, to be used as `low` for the next call
    fn get_headers_between(
        consensus: &dyn ConsensusApi,
        low: Hash,
        high: Hash,
        max_blocks: usize,
    ) -> Result<(Vec<Arc<Header>>, Hash), ProtocolError> {
        let hashes = consensus.get_hashes_between(low, high, max_blocks)?.0;
        let last = *hashes.last().expect("caller ensured that high and low are valid and different");
        debug!("obtained {} header hashes above {}", hashes.len(), low);
        let mut block_headers = Vec::with_capacity(hashes.len());
        for hash in hashes {
            block_headers.push(consensus.get_header(hash)?);
        }
        Ok((block_headers, last))
    }
}

#[allow(clippy::arithmetic_side_effects, reason = "ARITH-SAFETY(LENGTH)")]
pub(super) fn estimated_header_size(header: &Header) -> usize {
    const TAG_SIZE: usize = 1; // Field numbers below 16.
    const LONG_TAG_SIZE: usize = 2; // Field numbers from 16.
    const MAX_U32_VARINT_SIZE: usize = 5;
    const MAX_U64_VARINT_SIZE: usize = 10;
    // Each BlockLevelParents entry in BlockHeader.parents is prefixed with its encoded byte length.
    const MAX_BLOCK_LEVEL_PARENTS_LENGTH_PREFIX_SIZE: usize = 4;
    const HASH_MESSAGE_SIZE: usize = TAG_SIZE + 1 + size_of::<Hash>(); // bytes field: tag, length and value.
    const HASH_FIELD_SIZE: usize = TAG_SIZE + 1 + HASH_MESSAGE_SIZE; // Hash field: tag, message length and message.

    let parents_size = header
        .parents_by_level
        .raw()
        .iter()
        .map(|(_, parents)| {
            let block_level_parents_size = HASH_FIELD_SIZE * parents.len() + TAG_SIZE + MAX_U32_VARINT_SIZE;
            TAG_SIZE + MAX_BLOCK_LEVEL_PARENTS_LENGTH_PREFIX_SIZE + block_level_parents_size
        })
        .sum::<usize>();

    // Estimate each transmitted field; the cached header hash is not sent. Scalar values use their
    // maximum protobuf varint size, while hashes and blue work include their tags and length prefixes.
    TAG_SIZE + MAX_U32_VARINT_SIZE // version
        + parents_size
        + 4 * HASH_FIELD_SIZE // hashMerkleRoot, acceptedIdMerkleRoot, utxoCommitment and pruningPoint
        + TAG_SIZE + MAX_U64_VARINT_SIZE // timestamp
        + TAG_SIZE + MAX_U32_VARINT_SIZE // bits
        + TAG_SIZE + MAX_U64_VARINT_SIZE // nonce
        + TAG_SIZE + MAX_U64_VARINT_SIZE // daaScore
        + TAG_SIZE + 1 + header.blue_work.to_be_bytes_var().len() // blueWork
        + TAG_SIZE + MAX_U64_VARINT_SIZE // blueScore
        + TAG_SIZE + MAX_U64_VARINT_SIZE // pomFinalState
        + 2 * (LONG_TAG_SIZE - TAG_SIZE + HASH_FIELD_SIZE) // serviceStateHash and taskRoot
        + LONG_TAG_SIZE + MAX_U32_VARINT_SIZE // pomTier
}

pub(crate) fn header_chunks<T: AsRef<Header>>(
    headers: impl Iterator<Item = T>,
    max_chunk_size: usize,
    header_format: HeaderFormat,
) -> impl Iterator<Item = Vec<pb::BlockHeader>> {
    let mut headers = headers.map(move |header| {
        // Account for the repeated BlockHeader field's tag and length prefix in the containing chunk message.
        #[allow(clippy::arithmetic_side_effects, reason = "ARITH-SAFETY(LENGTH)")]
        let header_size = 1 + 4 + estimated_header_size(header.as_ref());
        (header, header_size)
    });
    let mut next_header = headers.next();

    std::iter::from_fn(move || {
        next_header.as_ref()?;
        let mut chunk = Vec::new();
        let mut chunk_size: usize = 0;

        while let Some((header, header_size)) = next_header.take() {
            // We allow a single header to exceed the chunk size budget. The rationale is that the receiver can
            // change its message size policy to accommodate the large header, so we let the receiver decide
            // whether to accept it or not.
            if !chunk.is_empty() && chunk_size.saturating_add(header_size) > max_chunk_size {
                next_header = Some((header, header_size));
                break;
            }
            if header_size > max_chunk_size {
                warn!(
                    "Header with hash {} is larger than the chunk size budget ({} > {})",
                    header.as_ref().hash,
                    header_size,
                    max_chunk_size
                );
            }
            chunk_size += header_size;
            chunk.push((header_format, header.as_ref()).into());
            next_header = headers.next();
        }

        Some(chunk)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use keryx_consensus_core::BlueWorkType;
    use prost::Message;

    #[test]
    fn estimated_header_size_covers_protobuf_size() {
        let headers = [
            Header::new_finalized(
                u16::MAX,
                vec![vec![Hash::from(1u64)]].try_into().unwrap(),
                Hash::from(2u64),
                Hash::from(3u64),
                Hash::from(4u64),
                i64::MAX as u64,
                u32::MAX,
                u64::MAX,
                u64::MAX,
                BlueWorkType::from_be_bytes_var(&[u8::MAX; 24]).unwrap(),
                u64::MAX,
                Hash::from(5u64),
                u64::MAX,
                Hash::from(6u64),
                u8::MAX,
                Hash::from(7u64),
            ),
            Header::new_finalized(
                u16::MAX,
                vec![(100, vec![Hash::from(1u64); 3_000])].try_into().unwrap(),
                Hash::from(2u64),
                Hash::from(3u64),
                Hash::from(4u64),
                i64::MAX as u64,
                u32::MAX,
                u64::MAX,
                u64::MAX,
                BlueWorkType::from_be_bytes_var(&[u8::MAX; 24]).unwrap(),
                u64::MAX,
                Hash::from(5u64),
                u64::MAX,
                Hash::from(6u64),
                u8::MAX,
                Hash::from(7u64),
            ),
        ];

        for header in &headers {
            let encoded_header = pb::BlockHeader::from((HeaderFormat::Compressed, header));
            assert!(encoded_header.encoded_len() <= estimated_header_size(header));
        }
    }
}
