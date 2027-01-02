use crate::{
    consensus::test_consensus::TestConsensus,
    model::{
        services::reachability::ReachabilityService,
        stores::{ai_slash::AiResponseStoreReader, pom_tier::PomTierStoreReader},
    },
};
use keryx_inference::{self, AiResponsePayload, compute_ai_commitment};
use keryx_consensus_core::{
    BlockHashSet,
    api::ConsensusApi,
    block::{Block, BlockTemplate, MutableBlock, TemplateBuildMode, TemplateTransactionSelector},
    blockhash,
    blockstatus::BlockStatus,
    coinbase::MinerData,
    config::{
        ConfigBuilder,
        params::{ForkActivation, MAINNET_PARAMS},
    },
    constants::{BLOCK_VERSION, TOCCATA_BLOCK_VERSION},
    subnets::SUBNETWORK_ID_AI_RESPONSE,
    tx::{ScriptPublicKey, ScriptVec, Transaction},
};
use crate::constants::TX_VERSION;
use keryx_hashes::Hash;
use std::{collections::VecDeque, thread::JoinHandle};

struct OnetimeTxSelector {
    txs: Option<Vec<Transaction>>,
}

impl OnetimeTxSelector {
    fn new(txs: Vec<Transaction>) -> Self {
        Self { txs: Some(txs) }
    }
}

impl TemplateTransactionSelector for OnetimeTxSelector {
    fn select_transactions(&mut self) -> Vec<Transaction> {
        self.txs.take().unwrap()
    }

    fn reject_selection(&mut self, _tx_id: keryx_consensus_core::tx::TransactionId) {
        unimplemented!()
    }

    fn is_successful(&self) -> bool {
        true
    }
}

struct TestContext {
    consensus: TestConsensus,
    join_handles: Vec<JoinHandle<()>>,
    miner_data: MinerData,
    simulated_time: u64,
    current_templates: VecDeque<BlockTemplate>,
    current_tips: BlockHashSet,
}

impl Drop for TestContext {
    fn drop(&mut self) {
        self.consensus.shutdown(std::mem::take(&mut self.join_handles));
    }
}

impl TestContext {
    fn new(consensus: TestConsensus) -> Self {
        let join_handles = consensus.init();
        let genesis_hash = consensus.params().genesis.hash;
        let simulated_time = consensus.params().genesis.timestamp;
        Self {
            consensus,
            join_handles,
            miner_data: new_miner_data(),
            simulated_time,
            current_templates: Default::default(),
            current_tips: BlockHashSet::from_iter([genesis_hash]),
        }
    }

    pub fn build_block_template_row(&mut self, nonces: impl Iterator<Item = usize>) -> &mut Self {
        for nonce in nonces {
            self.simulated_time += self.consensus.params().target_time_per_block();
            self.current_templates.push_back(self.build_block_template(nonce as u64, self.simulated_time));
        }
        self
    }

    pub fn assert_row_parents(&mut self) -> &mut Self {
        for t in self.current_templates.iter() {
            assert_eq!(self.current_tips, BlockHashSet::from_iter(t.block.header.direct_parents().iter().copied()));
        }
        self
    }

    pub async fn validate_and_insert_row(&mut self) -> &mut Self {
        self.current_tips.clear();
        while let Some(t) = self.current_templates.pop_front() {
            self.current_tips.insert(t.block.header.hash);
            self.validate_and_insert_block(t.block.to_immutable()).await;
        }
        self
    }

    pub async fn build_and_insert_disqualified_chain(&mut self, mut parents: Vec<Hash>, len: usize) -> Hash {
        // The chain will be disqualified since build_block_with_parents builds utxo-invalid blocks
        for _ in 0..len {
            self.simulated_time += self.consensus.params().target_time_per_block();
            let b = self.build_block_with_parents(parents, 0, self.simulated_time);
            parents = vec![b.header.hash];
            self.validate_and_insert_block(b.to_immutable()).await;
        }
        parents[0]
    }

    pub fn build_block_template(&self, nonce: u64, timestamp: u64) -> BlockTemplate {
        let mut t = self
            .consensus
            .build_block_template(
                self.miner_data.clone(),
                Box::new(OnetimeTxSelector::new(Default::default())),
                TemplateBuildMode::Standard,
            )
            .unwrap();
        t.block.header.timestamp = timestamp;
        t.block.header.nonce = nonce;
        t.block.header.finalize();
        t
    }

    pub fn build_block_with_parents(&self, parents: Vec<Hash>, nonce: u64, timestamp: u64) -> MutableBlock {
        let mut b = self.consensus.build_block_with_parents_and_transactions(blockhash::NONE, parents, Default::default());
        b.header.timestamp = timestamp;
        b.header.nonce = nonce;
        b.header.finalize(); // This overrides the NONE hash we passed earlier with the actual hash
        b
    }

    pub async fn validate_and_insert_block(&mut self, block: Block) -> &mut Self {
        let status = self.consensus.validate_and_insert_block(block).virtual_state_task.await.unwrap();
        assert!(status.has_block_body());
        self
    }

    pub fn assert_tips(&mut self) -> &mut Self {
        assert_eq!(BlockHashSet::from_iter(self.consensus.get_tips().into_iter()), self.current_tips);
        self
    }

    pub fn assert_tips_num(&mut self, expected_num: usize) -> &mut Self {
        assert_eq!(BlockHashSet::from_iter(self.consensus.get_tips().into_iter()).len(), expected_num);
        self
    }

    pub fn assert_virtual_parents_subset(&mut self) -> &mut Self {
        assert!(self.consensus.get_virtual_parents().is_subset(&self.current_tips));
        self
    }

    pub fn assert_valid_utxo_tip(&mut self) -> &mut Self {
        // Assert that at least one body tip was resolved with valid UTXO
        assert!(self.consensus.body_tips().iter().copied().any(|h| self.consensus.block_status(h) == BlockStatus::StatusUTXOValid));
        self
    }
}

#[tokio::test]
async fn ibd_does_not_persist_forged_tier_without_pom_proof() {
    let mut params = MAINNET_PARAMS;
    params.pom_activation = keryx_consensus_core::config::params::ForkActivation::always();
    let config = ConfigBuilder::new(params).build();
    let ctx = TestContext::new(TestConsensus::new(&config));
    let timestamp = ctx.simulated_time + ctx.consensus.params().target_time_per_block();
    let block = ctx.build_block_template(0, timestamp).block.to_immutable().with_pom_tier(Some(4));

    assert!(block.pom_proof.is_none());
    assert_eq!(block.pom_tier, Some(4));
    let block_hash = block.hash();
    let normal = ctx.consensus.validate_and_insert_block(block.clone()).virtual_state_task.await;
    let ibd = ctx.consensus.validate_and_insert_block_ibd(block).virtual_state_task.await;
    assert!(matches!(normal, Err(keryx_consensus_core::errors::block::RuleError::PomProofMissing)), "normal={normal:?}");
    assert!(matches!(ibd, Ok(BlockStatus::StatusUTXOValid)), "ibd={ibd:?}");
    assert!(!ctx.consensus.pom_tier_store().has(block_hash).unwrap());
}

#[tokio::test]
async fn template_mining_sanity_test() {
    let config = ConfigBuilder::new(MAINNET_PARAMS).skip_proof_of_work().build();
    let mut ctx = TestContext::new(TestConsensus::new(&config));
    let rounds = 10;
    let width = 3;
    for _ in 0..rounds {
        ctx.build_block_template_row(0..width)
            .assert_row_parents()
            .validate_and_insert_row()
            .await
            .assert_tips()
            .assert_virtual_parents_subset()
            .assert_valid_utxo_tip();
    }
}

#[tokio::test]
async fn block_template_version_changes_to_v2_upon_activation() {
    let activation = MAINNET_PARAMS.genesis.daa_score + 10;
    let config = ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| p.toccata_activation = ForkActivation::new(activation))
        .build();
    let consensus = TestConsensus::new(&config);
    let join_handles = consensus.init();
    let miner_data = new_miner_data();

    let mut saw_pre_activation_template = false;
    loop {
        let template = consensus
            .build_block_template(
                miner_data.clone(),
                Box::new(OnetimeTxSelector::new(Default::default())),
                TemplateBuildMode::Standard,
            )
            .unwrap();
        if template.block.header.daa_score >= activation {
            assert!(saw_pre_activation_template);
            assert_eq!(template.block.header.version, TOCCATA_BLOCK_VERSION);
            break;
        }

        saw_pre_activation_template = true;
        assert_eq!(template.block.header.version, BLOCK_VERSION);
        let status = consensus.validate_and_insert_block(template.block.to_immutable()).virtual_state_task.await.unwrap();
        assert!(status.has_block_body());
    }

    consensus.shutdown(join_handles);
}

#[tokio::test]
async fn antichain_merge_test() {
    let config = ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| {
            p.max_block_parents = 4;
            p.mergeset_size_limit = 10;
        })
        .build();

    let mut ctx = TestContext::new(TestConsensus::new(&config));

    // Build a large 32-wide antichain
    ctx.build_block_template_row(0..32)
        .validate_and_insert_row()
        .await
        .assert_tips()
        .assert_virtual_parents_subset()
        .assert_valid_utxo_tip();

    // Mine a long enough chain s.t. the antichain is fully merged
    for _ in 0..32 {
        ctx.build_block_template_row(0..1).validate_and_insert_row().await.assert_valid_utxo_tip();
    }
    ctx.assert_tips_num(1);
}

#[tokio::test]
async fn basic_utxo_disqualified_test() {
    keryx_core::log::try_init_logger("info");
    let config = ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| {
            p.max_block_parents = 4;
            p.mergeset_size_limit = 10;
        })
        .build();

    let mut ctx = TestContext::new(TestConsensus::new(&config));

    // Mine a valid chain
    for _ in 0..10 {
        ctx.build_block_template_row(0..1).validate_and_insert_row().await.assert_valid_utxo_tip();
    }

    // Get current sink
    let sink = ctx.consensus.get_sink();

    // Mine a longer disqualified chain
    let disqualified_tip = ctx.build_and_insert_disqualified_chain(vec![config.genesis.hash], 20).await;

    assert_ne!(sink, disqualified_tip);
    assert_eq!(sink, ctx.consensus.get_sink());
    assert_eq!(BlockHashSet::from_iter([sink, disqualified_tip]), BlockHashSet::from_iter(ctx.consensus.get_tips().into_iter()));
    assert!(!ctx.consensus.get_virtual_parents().contains(&disqualified_tip));
}

#[tokio::test]
async fn double_search_disqualified_test() {
    // TODO: add non-coinbase transactions and concurrency in order to complicate the test

    keryx_core::log::try_init_logger("info");
    let config = ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| {
            p.max_block_parents = 4;
            p.mergeset_size_limit = 10;
            p.min_difficulty_window_size = p.difficulty_window_size;
        })
        .build();
    let mut ctx = TestContext::new(TestConsensus::new(&config));

    // Mine 3 valid blocks over genesis
    ctx.build_block_template_row(0..3)
        .validate_and_insert_row()
        .await
        .assert_tips()
        .assert_virtual_parents_subset()
        .assert_valid_utxo_tip();

    // Mark the one expected to remain on virtual chain
    let original_sink = ctx.consensus.get_sink();

    // Find the roots to be used for the disqualified chains
    let mut virtual_parents = ctx.consensus.get_virtual_parents();
    assert!(virtual_parents.remove(&original_sink));
    let mut iter = virtual_parents.into_iter();
    let root_1 = iter.next().unwrap();
    let root_2 = iter.next().unwrap();
    assert_eq!(iter.next(), None);

    // Mine a valid chain
    for _ in 0..10 {
        ctx.build_block_template_row(0..1).validate_and_insert_row().await.assert_valid_utxo_tip();
    }

    // Get current sink
    let sink = ctx.consensus.get_sink();

    assert!(ctx.consensus.reachability_service().is_chain_ancestor_of(original_sink, sink));

    // Mine a long disqualified chain
    let disqualified_tip_1 = ctx.build_and_insert_disqualified_chain(vec![root_1], 30).await;

    // And another shorter disqualified chain
    let disqualified_tip_2 = ctx.build_and_insert_disqualified_chain(vec![root_2], 20).await;

    assert_eq!(ctx.consensus.get_block_status(root_1), Some(BlockStatus::StatusUTXOValid));
    assert_eq!(ctx.consensus.get_block_status(root_2), Some(BlockStatus::StatusUTXOValid));

    assert_ne!(sink, disqualified_tip_1);
    assert_ne!(sink, disqualified_tip_2);
    assert_eq!(sink, ctx.consensus.get_sink());
    assert_eq!(
        BlockHashSet::from_iter([sink, disqualified_tip_1, disqualified_tip_2]),
        BlockHashSet::from_iter(ctx.consensus.get_tips().into_iter())
    );
    assert!(!ctx.consensus.get_virtual_parents().contains(&disqualified_tip_1));
    assert!(!ctx.consensus.get_virtual_parents().contains(&disqualified_tip_2));

    // Mine a long enough valid chain s.t. both disqualified chains are fully merged
    for _ in 0..30 {
        ctx.build_block_template_row(0..1).validate_and_insert_row().await.assert_valid_utxo_tip();
    }
    ctx.assert_tips_num(1);
}

fn new_miner_data() -> MinerData {
    let secp = secp256k1::Secp256k1::new();
    let mut rng = rand::thread_rng();
    let (_sk, pk) = secp.generate_keypair(&mut rng);
    let script = ScriptVec::from_slice(&pk.serialize());
    MinerData::new(ScriptPublicKey::new(0, script), keryx_inference::gen_opoi_extra_data(0))
}

// ── OPoI E2E helpers ──────────────────────────────────────────────────────────

fn opoi_config() -> keryx_consensus_core::config::Config {
    ConfigBuilder::new(MAINNET_PARAMS).skip_proof_of_work().build()
}

/// Build an AiResponse TX whose 34-byte response_ipfs_cid carries the given 32-byte commitment
/// in bytes [2..34] (the slice the consensus reads as claimed_commitment).
fn make_ai_response_tx(request_hash: [u8; 32], commitment: [u8; 32]) -> Transaction {
    let mut response_ipfs_cid = [0u8; 34];
    response_ipfs_cid[0] = 0x12; // sha2-256 multihash code
    response_ipfs_cid[1] = 0x20; // digest length (32 bytes)
    response_ipfs_cid[2..34].copy_from_slice(&commitment);
    let payload = AiResponsePayload::new(request_hash, 0, response_ipfs_cid, 0).serialize();
    Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_RESPONSE, 0, payload)
}

/// Compute the response_hash key used by the consensus: blake2b(tx.payload)[0..32].
fn response_hash_of(tx: &Transaction) -> Hash {
    let h = blake2b_simd::blake2b(&tx.payload);
    let mut bytes = [0u8; 32];
    bytes.copy_from_slice(&h.as_bytes()[..32]);
    Hash::from_bytes(bytes)
}

// ── OPoI E2E tests ────────────────────────────────────────────────────────────

/// After a block containing an AiResponse TX is accepted, the consensus must
/// have registered the response in the ai_response_store so challengers can
/// look it up by response_hash.
#[tokio::test]
async fn opoi_response_registered_on_chain() {
    let config = opoi_config();
    let tc = TestConsensus::new(&config);
    let handles = tc.init();

    let genesis = config.genesis.hash;
    let request_hash = [0x01u8; 32];
    let commitment = compute_ai_commitment(&request_hash);
    let response_tx = make_ai_response_tx(request_hash, commitment);
    let rh = response_hash_of(&response_tx);

    tc.add_utxo_valid_block_with_parents(1u64.into(), vec![genesis], vec![response_tx]).await.unwrap();

    let record = tc.ai_response_store().get(rh).expect("AiResponse must be registered");
    assert_eq!(record.request_hash, request_hash);
    assert_eq!(record.claimed_commitment, commitment);

    tc.shutdown(handles);
}

/// Private inference: a signed AiResponse carrying an inline (sealed) body is rejected at mempool
/// admission before `private_inference_activation` — the same rule the block check enforces — and
/// admitted at/after it.
#[tokio::test]
async fn private_response_body_is_gated_at_mempool_admission() {
    use keryx_consensus_core::api::ConsensusApi;
    use keryx_consensus_core::api::args::TransactionValidationArgs;
    use keryx_consensus_core::config::params::ForkActivation;
    use keryx_consensus_core::errors::tx::TxRuleError;
    use keryx_consensus_core::tx::MutableTransaction;
    use keryx_inference::{AI_RESPONSE_PAYLOAD_V2_LEN, AiResponder};

    fn body_response() -> Transaction {
        let responder = AiResponder { escrow_pubkey: [0x33u8; 32], signature: [0x44u8; 64] };
        let payload = AiResponsePayload::new_v2([7u8; 32], 1, [0x12u8; 34], 1, responder).with_private_body(vec![0xAB; 64]).serialize();
        Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_RESPONSE, 0, payload)
    }

    for (gate, admitted) in [(ForkActivation::never(), false), (ForkActivation::always(), true)] {
        let mut params = MAINNET_PARAMS;
        params.pom_v3_activation = ForkActivation::always();
        params.private_inference_activation = gate;
        let config = ConfigBuilder::new(params).skip_proof_of_work().build();
        let tc = TestConsensus::new(&config);
        let handles = tc.init();

        let mut mtx = MutableTransaction::from_tx(body_response());
        let result = tc.validate_mempool_transaction(&mut mtx, &TransactionValidationArgs::new(None));
        if admitted {
            result.unwrap();
        } else {
            assert!(matches!(result, Err(TxRuleError::AiPayloadTooLong(_, AI_RESPONSE_PAYLOAD_V2_LEN))), "{result:?}");
        }
        // A body-less V2 response is admitted on both sides of the gate.
        let responder = AiResponder { escrow_pubkey: [0x33u8; 32], signature: [0x44u8; 64] };
        let plain = AiResponsePayload::new_v2([7u8; 32], 1, [0x12u8; 34], 1, responder).serialize();
        let mut mtx = MutableTransaction::from_tx(Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_RESPONSE, 0, plain));
        tc.validate_mempool_transaction(&mut mtx, &TransactionValidationArgs::new(None)).unwrap();

        tc.shutdown(handles);
    }
}

/// Private inference: before `private_inference_activation` a block carrying an AiResponse with an
/// inline body is Invalid, the verdict a node without private inference reaches in isolation; at/after
/// it the block is accepted.
#[tokio::test]
async fn private_response_body_invalidates_the_block_before_the_gate() {
    use crate::errors::RuleError;
    use keryx_consensus_core::config::params::ForkActivation;
    use keryx_inference::AiResponder;

    for (gate, accepted) in [(ForkActivation::never(), false), (ForkActivation::always(), true)] {
        let mut params = MAINNET_PARAMS;
        params.pom_v3_activation = ForkActivation::always();
        params.private_inference_activation = gate;
        let config = ConfigBuilder::new(params).skip_proof_of_work().build();
        let tc = TestConsensus::new(&config);
        let handles = tc.init();

        let responder = AiResponder { escrow_pubkey: [0x33u8; 32], signature: [0x44u8; 64] };
        let payload = AiResponsePayload::new_v2([7u8; 32], 1, [0x12u8; 34], 1, responder).with_private_body(vec![0xAB; 64]).serialize();
        let tx = Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_RESPONSE, 0, payload);
        let block: Hash = 1u64.into();
        if accepted {
            let result = tc.add_utxo_valid_block_with_parents(block, vec![config.genesis.hash], vec![tx]).await;
            assert_eq!(result.unwrap(), BlockStatus::StatusUTXOValid);
        } else {
            // A template no longer takes it: the block is built by hand.
            let raw = tc.build_block_with_parents_and_transactions(block, vec![config.genesis.hash], vec![tx]);
            let result = tc.validate_and_insert_block(raw.to_immutable()).block_task.await;
            assert!(matches!(result, Err(RuleError::AiResponseBodyBeforeActivation(_))), "{result:?}");
            assert_eq!(tc.get_block_status(block), Some(BlockStatus::StatusInvalid));
        }

        tc.shutdown(handles);
    }
}

/// Private inference: before the gate an AiRequest above the historical maximum invalidates the
/// block; from the gate on a plaintext AiRequest does.
#[tokio::test]
async fn private_inference_era_rules_for_requests_invalidate_the_block() {
    use crate::errors::RuleError;
    use keryx_consensus_core::config::params::ForkActivation;
    use keryx_consensus_core::subnets::SUBNETWORK_ID_AI_REQUEST;
    use keryx_inference::{AiRequestPayload, MAX_AI_REQUEST_PAYLOAD_LEN};

    type Case = (ForkActivation, Vec<u8>, fn(&RuleError) -> bool);
    let cases: [Case; 2] = [
        (ForkActivation::never(), vec![0u8; MAX_AI_REQUEST_PAYLOAD_LEN + 1], |e| {
            matches!(e, RuleError::AiRequestTooLongBeforeActivation(_, _))
        }),
        (ForkActivation::always(), AiRequestPayload::new([5u8; 32], 64, 1, 1, b"plain".to_vec()).serialize(), |e| {
            matches!(e, RuleError::AiRequestNotPrivate(_, _))
        }),
    ];
    for (gate, payload, expected) in cases {
        let mut params = MAINNET_PARAMS;
        params.pom_v3_activation = ForkActivation::always();
        params.private_inference_activation = gate;
        let config = ConfigBuilder::new(params).skip_proof_of_work().build();
        let tc = TestConsensus::new(&config);
        let handles = tc.init();

        let input = keryx_consensus_core::tx::TransactionInput::new(
            keryx_consensus_core::tx::TransactionOutpoint::new(Default::default(), 0),
            vec![],
            0,
            0,
        );
        let tx = Transaction::new(TX_VERSION, vec![input], vec![], 0, SUBNETWORK_ID_AI_REQUEST, 0, payload);
        let block = tc.build_block_with_parents_and_transactions(1u64.into(), vec![config.genesis.hash], vec![tx]);
        let hash = block.header.hash;
        let result = tc.validate_and_insert_block(block.to_immutable()).block_task.await;
        assert!(result.as_ref().is_err_and(expected), "{result:?}");
        assert_eq!(tc.get_block_status(hash), Some(BlockStatus::StatusInvalid));

        tc.shutdown(handles);
    }
}

// OPoI slashing removed (v1.2.3): the slash-behavior tests (fraud→slash, honest→no-slash,
// unknown→no-slash, outside-window→no-slash) were dropped together with the slashing mechanism.
// Escrows are now always spendable; there is no slash state to assert.

// ── tier-reward E2E (full pipeline: commit → store → coinbase split) ──────────

/// End-to-end: a merged block's miner cut in its merging block's coinbase is scaled by the
/// merged block's cryptographically-proven PoM tier — persisted at body commit (`pom_tier_store`),
/// read back by the virtual processor when it builds the coinbase. The floor tier (0, −18 %) pays
/// its miner exactly 82 % of what the top tier (3, 0 %) pays, while the total block reward is
/// identical (the shortfall is burned). `skip_proof_of_work` skips `check_pom_proof`, so the test
/// can attach a chosen-tier proof without a real possession witness; only `tier` is read.
#[tokio::test]
async fn tier_reward_e2e_scales_merged_block_miner_cut() {
    use keryx_consensus_core::config::params::{ForkActivation, TIER_REWARD_BPS, TIER_REWARD_BPS_DIVISOR};
    use keryx_consensus_core::pom::PomProof;

    fn proof_with_tier(tier: u8) -> PomProof {
        // Contents are irrelevant (check_pom_proof is skipped); only `tier` is persisted/read.
        PomProof {
            tier,
            trace_root: [0; 32],
            pow_value: [0; 32],
            final_state: 0,
            initial_trace_path: vec![],
            final_trace_path: vec![],
            openings: vec![],
            steps_v2: None,
            v3: None,
            v4: None,
            task: None,
        }
    }

    // (total coinbase payout of the block merging A, the part paid to the shared miner SPK).
    async fn payout_for_tier(tier: u8) -> (u64, u64) {
        let mut params = MAINNET_PARAMS;
        params.pom_activation = ForkActivation::always();
        let config = ConfigBuilder::new(params).skip_proof_of_work().build();
        let mut ctx = TestContext::new(TestConsensus::new(&config));
        let miner_spk = ctx.miner_data.script_public_key.clone();

        // Block A over genesis, carrying a possession proof of `tier` → tier stored at commit.
        ctx.simulated_time += ctx.consensus.params().target_time_per_block();
        let a = ctx.build_block_template(0, ctx.simulated_time).block.to_immutable().with_pom_proof(proof_with_tier(tier));
        ctx.validate_and_insert_block(a).await;

        // Block B merges A: its coinbase rewards A, scaling A's miner cut by A's proven tier.
        ctx.simulated_time += ctx.consensus.params().target_time_per_block();
        let mut template_b = ctx.build_block_template(0, ctx.simulated_time);
        let coinbase_b = template_b.block.transactions.remove(0);
        let total: u64 = coinbase_b.outputs.iter().map(|o| o.value).sum();
        let miner: u64 = coinbase_b.outputs.iter().filter(|o| o.script_public_key == miner_spk).map(|o| o.value).sum();
        (total, miner)
    }

    let (total_top, miner_top) = payout_for_tier(3).await; // 0 %
    let (total_floor, miner_floor) = payout_for_tier(0).await; // −18 %

    assert!(miner_top > 0, "top-tier block must pay its miner");
    assert_eq!(total_top, total_floor, "tier penalty must not change the total block reward");
    assert_eq!(
        miner_floor,
        miner_top * TIER_REWARD_BPS[0] / TIER_REWARD_BPS_DIVISOR,
        "floor-tier miner must get exactly 82 % of the top-tier cut"
    );
    assert!(miner_floor < miner_top, "serving a heavier model must pay the miner strictly more");
}

/// A body synced without its possession proof (IBD path, nothing in `pom_tier_store`) is paid
/// by the next block exactly as the same block validated live with its proof: the tier comes
/// from the committed header.
#[tokio::test]
async fn ibd_body_without_proof_is_paid_by_its_header_tier() {
    use keryx_consensus_core::config::params::ForkActivation;
    use keryx_consensus_core::pom::PomProof;

    fn proof_with_tier(tier: u8) -> PomProof {
        PomProof {
            tier,
            trace_root: [0; 32],
            pow_value: [0; 32],
            final_state: 0,
            initial_trace_path: vec![],
            final_trace_path: vec![],
            openings: vec![],
            steps_v2: None,
            v3: None,
            v4: None,
            task: None,
        }
    }

    // Miner payout of the block merging A, A inserted through the IBD path (no proof) or live.
    async fn payout(tier: u8, ibd: bool) -> u64 {
        let mut params = MAINNET_PARAMS;
        params.pom_activation = ForkActivation::always();
        params.pom_v3_activation = ForkActivation::always();
        let config = ConfigBuilder::new(params).skip_proof_of_work().build();
        let mut ctx = TestContext::new(TestConsensus::new(&config));
        let miner_spk = ctx.miner_data.script_public_key.clone();

        ctx.simulated_time += ctx.consensus.params().target_time_per_block();
        let mut a = ctx.build_block_template(0, ctx.simulated_time).block;
        a.header.pom_tier = tier;
        let a = a.to_immutable();
        let a_hash = a.hash();
        if ibd {
            ctx.consensus.validate_and_insert_block_ibd(a).virtual_state_task.await.unwrap();
            assert!(!ctx.consensus.pom_tier_store().has(a_hash).unwrap());
        } else {
            ctx.consensus.validate_and_insert_block(a.with_pom_proof(proof_with_tier(tier))).virtual_state_task.await.unwrap();
            assert!(ctx.consensus.pom_tier_store().has(a_hash).unwrap());
        }

        ctx.simulated_time += ctx.consensus.params().target_time_per_block();
        let template_b = ctx.build_block_template(0, ctx.simulated_time);
        template_b.block.transactions[0].outputs.iter().filter(|o| o.script_public_key == miner_spk).map(|o| o.value).sum()
    }

    for tier in [0u8, 3] {
        let live = payout(tier, false).await;
        assert!(live > 0);
        assert_eq!(payout(tier, true).await, live, "tier {tier}: IBD-synced body must be paid like the live-validated one");
    }
}

/// A header committing to a pruning point older than every ledger snapshot the node holds is
/// not checked; one committing to a newer sample the node lacks is an error; a held sample is
/// checked.
#[tokio::test]
async fn service_state_check_skips_pruning_points_below_the_snapshot_floor() {
    use crate::model::stores::headers::HeaderStoreReader;
    use keryx_consensus_core::config::params::ForkActivation;
    use keryx_consensus_core::errors::block::RuleError;

    let config = ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| {
            p.pom_level_activation = ForkActivation::always();
            p.service_ledger_activation = ForkActivation::always();
        })
        .build();
    let tc = TestConsensus::new(&config);
    let handles = tc.init();
    let mut parent = config.genesis.hash;
    for n in 1..=30u64 {
        let hash: Hash = n.into();
        tc.add_utxo_valid_block_with_parents(hash, vec![parent], vec![]).await.unwrap();
        parent = hash;
    }
    let vp = tc.virtual_processor().clone();
    let held: Hash = 20u64.into();
    {
        let mut hashes = vp.service_ledger_hashes.write();
        hashes.clear();
        hashes.insert(held, Hash::from_u64_word(7));
    }
    assert_eq!(vp.service_ledger_floor_daa(), vp.headers_store.get_daa_score(held).unwrap());

    let header_committing_to = |pp: u64| {
        let mut header = (*vp.headers_store.get_header(30u64.into()).unwrap()).clone();
        header.pruning_point = pp.into();
        header
    };
    assert!(vp.expected_service_state_hash(&header_committing_to(10)).unwrap().is_none());
    assert!(vp.expected_service_state_hash(&header_committing_to(20)).unwrap().is_some());
    assert!(matches!(
        vp.expected_service_state_hash(&header_committing_to(25)),
        Err(RuleError::MissingServiceLedgerSnapshot(pp)) if pp == Hash::from(25u64)
    ));
    // A pruning point that is not a known header is an error, never a panic.
    assert!(matches!(
        vp.expected_service_state_hash(&header_committing_to(999)),
        Err(RuleError::UnknownHeaderPruningPoint(pp)) if pp == Hash::from(999u64)
    ));
    drop(vp);
    tc.shutdown(handles);
}

/// A transaction spending a burned escrow outpoint is rejected in the UTXO context, before any
/// entry lookup — the spend-level enforcement of a finality-deep service miss.
#[tokio::test]
async fn burned_escrow_outpoint_spend_is_rejected() {
    use crate::processes::transaction_validator::{errors::TxRuleError, tx_validation_in_utxo_context::TxValidationFlags};
    use keryx_consensus_core::subnets::SUBNETWORK_ID_NATIVE;
    use keryx_consensus_core::tx::{TransactionInput, TransactionOutpoint};
    use keryx_consensus_core::utxo::utxo_collection::UtxoCollection;

    let config = opoi_config();
    let tc = TestConsensus::new(&config);
    let handles = tc.init();
    let vp = tc.virtual_processor().clone();

    let outpoint = TransactionOutpoint::new(7u64.into(), 1);
    vp.service_burned.write().insert(outpoint, 0);
    let tx = Transaction::new(
        TX_VERSION,
        vec![TransactionInput::new(outpoint, vec![], 0, 0)],
        vec![],
        0,
        SUBNETWORK_ID_NATIVE,
        0,
        vec![],
    );
    // A burn binds POVs strictly past `event daa + finality`: the sink reaching that score flushes
    // it only after its own blocks are validated, so the block AT that score is one the network
    // accepted. A node holding the row while replaying below it (fresh sync / restart catch-up)
    // must reach the same verdict.
    let finality = vp.finality_depth;
    let at_edge = vp.validate_transaction_in_utxo_context(&tx, &UtxoCollection::default(), finality, finality, TxValidationFlags::Full, Default::default());
    assert!(matches!(at_edge, Err(TxRuleError::MissingTxOutpoints)), "burn must not bind at the flush edge");

    let res = vp.validate_transaction_in_utxo_context(&tx, &UtxoCollection::default(), finality + 1, finality + 1, TxValidationFlags::Full, Default::default());
    assert!(matches!(res, Err(TxRuleError::SpendOfBurnedEscrow(_))));

    // An untouched outpoint still fails only on the missing entry, proving the set is selective.
    let other = TransactionOutpoint::new(8u64.into(), 1);
    let tx2 = Transaction::new(
        TX_VERSION,
        vec![TransactionInput::new(other, vec![], 0, 0)],
        vec![],
        0,
        SUBNETWORK_ID_NATIVE,
        0,
        vec![],
    );
    let res2 = vp.validate_transaction_in_utxo_context(&tx2, &UtxoCollection::default(), 1, 1, TxValidationFlags::Full, Default::default());
    assert!(matches!(res2, Err(TxRuleError::MissingTxOutpoints)));

    tc.shutdown(handles);
}

/// Service-bond eligibility walk E2E: the audit cohort for a tier, seen from a committed chain
/// block, is the distinct escrow keys of proven blocks of that tier merged inside the DAA window,
/// and a shorter window truncates the set.
#[tokio::test]
async fn service_cohort_from_recent_tier_producers() {
    use keryx_consensus_core::collateral::{escrow_miner_key, miner_key};
    use keryx_consensus_core::config::params::ForkActivation;
    use keryx_consensus_core::pom::PomProof;

    fn proof_with_tier(tier: u8) -> PomProof {
        PomProof {
            tier,
            trace_root: [0; 32],
            pow_value: [0; 32],
            final_state: 0,
            initial_trace_path: vec![],
            final_trace_path: vec![],
            openings: vec![],
            steps_v2: None,
            v3: None,
            v4: None,
            task: None,
        }
    }

    let mut params = MAINNET_PARAMS;
    params.pom_activation = ForkActivation::always();
    // Active v3 gate: the service ledger folds every committed chain block through the real
    // `resolve_virtual` path (empty request stream — the lifecycle itself is unit-tested).
    params.pom_v3_activation = ForkActivation::always();
    let config = ConfigBuilder::new(params).skip_proof_of_work().build();
    let tc = TestConsensus::new(&config);
    let handles = tc.init();
    let genesis = config.genesis.hash;

    // m1 announces an escrow pubkey — his service identity (eligibility key, vault key); m2 does
    // not: his 20 % burns at emission, and without a bond he is not service-eligible at all.
    let mut m1 = new_miner_data();
    let mut extra = m1.extra_data.to_vec();
    extra.extend_from_slice(format!("/escrow:{}", "11".repeat(32)).as_bytes());
    m1.extra_data = extra;
    let m2 = new_miner_data();
    let id1 = miner_key(&m1.script_public_key);
    let e1 = escrow_miner_key(&[0x11u8; 32]);

    // Single-parent chain b1..b5; each block's tier is proven at its own body commit and paid
    // (hence walked) once merged by the next chain block. b5 is the seed, so the walk sees b1..b4:
    // tier 0 ← {m1 (b1, b4), m2 (b3, ignored — no escrow)}, tier 1 ← {m2 (b2, ignored)}. b3 also
    // carries an AiResponse to an unknown request, folded into the ledger as a no-op.
    let stray_response = make_ai_response_tx([0x42u8; 32], [0u8; 32]);
    let plan = [(1u64, &m1, 0u8), (2, &m2, 1), (3, &m2, 0), (4, &m1, 0), (5, &m1, 1)];
    let mut parent = genesis;
    for (n, miner, tier) in plan {
        let hash: Hash = n.into();
        let txs = if n == 3 { vec![stray_response.clone()] } else { vec![] };
        // The cohort fold reads the proven tier from the committed `header.pom_tier` (bound to
        // proof.tier by live validation), so set it on each block.
        let mut mutable = tc.build_utxo_valid_block_with_parents(hash, vec![parent], miner.clone(), txs);
        mutable.header.pom_tier = tier;
        let block = mutable.to_immutable().with_pom_proof(proof_with_tier(tier));
        tc.validate_and_insert_block(block).virtual_state_task.await.unwrap();
        parent = hash;
    }

    let vp = tc.virtual_processor().clone();
    let seed: Hash = 5u64.into();

    assert_eq!(vp.service_eligible_miners(seed, 0), vec![(id1, e1)]);
    assert!(vp.service_eligible_miners(seed, 1).is_empty(), "a miner without an escrow bond is never eligible");
    assert!(vp.service_eligible_miners(seed, 4).is_empty());


    {
        let (own_pp, sc) = vp.retained_pruning_point_and_chain();
        assert_eq!(vp.service_weighted_miners_in(&*sc, seed, 0, 100, own_pp), vec![(id1, e1, 2)], "b1 and b4");
    }

    // A 1-DAA window covers b5 alone, whose only merged blue is b4 (m1, tier 0).
    assert_eq!(vp.service_eligible_miners_windowed(seed, 0, 1), vec![(id1, e1)]);
    assert!(vp.service_eligible_miners_windowed(seed, 1, 1).is_empty());

    // A non-chain seed yields no eligible set at all.
    assert!(vp.service_eligible_miners(Hash::from_bytes([0xEE; 32]), 0).is_empty());

    // Escrow vault: m1's blues b1 and b4 were merged by committed chain blocks (b2, b5), each
    // leaving one CSV escrow claim keyed by his escrow pubkey; m2 announced none, so his cut
    // burned unclaimed and no vault exists under any key of his.
    let claims = vp.service_vault_claims(&id1);
    assert_eq!(claims.len(), 2);
    assert!(claims.iter().all(|c| c.value > 0));

    tc.shutdown(handles);
}

/// Parameters with every request rule of H19 active, the chain starting at `daa_score`.
fn h19_params_at(daa_score: u64) -> keryx_consensus_core::config::params::Params {
    let mut params = MAINNET_PARAMS;
    params.genesis.daa_score = daa_score;
    params.model_cap_enforcement_activation = ForkActivation::always();
    params.pom_v3_activation = ForkActivation::always();
    params.reward_routing_activation = ForkActivation::always();
    params.private_inference_activation = ForkActivation::always();
    params.h18_activation = ForkActivation::always();
    params.h19_activation = ForkActivation::always();
    params.blockrate.coinbase_maturity = 1;
    params
}

/// The KRX rate published on chain prices the requests of the next hours, per chain branch; only
/// the publications of its address count.
#[tokio::test]
async fn a_published_krx_rate_prices_the_requests() {
    use super::utxo_validation::RequestPrice;
    use crate::model::stores::krx_rates::KrxRatesStoreReader;
    use keryx_addresses::{Address, Prefix, Version};
    use keryx_consensus_core::api::args::TransactionValidationArgs;
    use keryx_consensus_core::config::params::KRX_RATE_INITIAL;
    use keryx_consensus_core::krx_rate::{RATE_HOUR_DAA, encode_publication};
    use keryx_consensus_core::subnets::SUBNETWORK_ID_KRX_RATE;
    use keryx_consensus_core::tx::{MutableTransaction, TransactionInput, TransactionOutpoint, TransactionOutput};

    const HOUR: u64 = 199;
    const RATE: u64 = KRX_RATE_INITIAL / 2;
    let pair = |secret: u8| secp256k1::Keypair::from_seckey_slice(secp256k1::SECP256K1, &[secret; 32]).unwrap();
    let spk = |secret: u8| keryx_txscript::pay_to_address_script(&Address::new(Prefix::Mainnet, Version::PubKey, &pair(secret).x_only_public_key().0.serialize()));
    let mut params = h19_params_at(HOUR * RATE_HOUR_DAA + 5);
    params.krx_rate_key = Hash::from_bytes(pair(1).x_only_public_key().0.serialize());
    let config = ConfigBuilder::new(params).skip_proof_of_work().build();
    let tc = TestConsensus::new(&config);
    let handles = tc.init();
    let vp = tc.virtual_processor().clone();

    let mine = async |hash: u64, parent: Hash, secret: u8, txs: Vec<Transaction>| {
        let miner = MinerData::new(spk(secret), keryx_inference::gen_opoi_extra_data(0));
        let block = tc.build_utxo_valid_block_with_parents(hash.into(), vec![parent], miner, txs);
        assert_eq!(tc.validate_and_insert_block(block.to_immutable()).virtual_state_task.await.unwrap(), BlockStatus::StatusUTXOValid);
        Hash::from(hash)
    };
    let mut tip = config.genesis.hash;
    for n in 1..=8u64 {
        tip = mine(n, tip, 1 + (n % 2) as u8, vec![]).await;
    }
    let utxos = tc.get_virtual_utxos(None, 1_000, false);
    let publish = |secret: u8, rate: u64| {
        let (outpoint, entry): &(TransactionOutpoint, _) = utxos.iter().find(|(_, e)| e.script_public_key == spk(secret)).expect("mined coins");
        let outputs = vec![TransactionOutput::new(entry.amount - 1_000_000, spk(secret))];
        let tx = Transaction::new(TX_VERSION, vec![TransactionInput::new(*outpoint, vec![], 0, 1)], outputs, 0, SUBNETWORK_ID_KRX_RATE, 0, encode_publication(rate).to_vec());
        let mtx = MutableTransaction::with_entries(tx, vec![entry.clone()]);
        mtx.tx.set_storage_mass(tc.calculate_transaction_contextual_masses(&MutableTransaction::with_entries(std::sync::Arc::new(mtx.tx.clone()), vec![entry.clone()])).unwrap().storage_mass);
        keryx_consensus_core::sign::sign(mtx, pair(secret)).tx
    };
    let admitted = |tx: &Transaction| tc.validate_mempool_transaction(&mut MutableTransaction::from_tx(tx.clone()), &TransactionValidationArgs::new(None));
    let (ours, theirs) = (publish(1, RATE), publish(2, 9 * KRX_RATE_INITIAL));
    admitted(&ours).expect("the address publishes");
    assert!(admitted(&theirs).unwrap_err().to_string().contains("without effect"));
    assert!(admitted(&publish(1, 0)).unwrap_err().to_string().contains("without effect"), "out of bounds");

    // A block carrying both is valid; the rate counts once a chain block accepts it.
    let fork = tip;
    let carrier = mine(10, fork, 1, vec![theirs, ours]).await;
    assert!(vp.krx_rates_store.get(carrier).unwrap().hours().is_empty());
    let accepting = mine(11, carrier, 1, vec![]).await;
    assert_eq!(vp.krx_rates_store.get(accepting).unwrap().hours(), [(HOUR, RATE)]);
    let later = mine(12, accepting, 1, vec![]).await;
    assert_eq!(vp.krx_rates_store.get(later).unwrap().hours(), [(HOUR, RATE)]);
    let price = |hour: u64, parent: Hash| vp.ai_request_price(hour * RATE_HOUR_DAA, parent);
    let at = |rate: u64| RequestPrice::AtRate(rate);
    assert_eq!([0, 1, 2, 500].map(|h| price(HOUR + h, later)), [at(KRX_RATE_INITIAL), at(KRX_RATE_INITIAL), at(RATE), at(RATE)]);

    // Another branch of the same chain never saw it, even once it is the heavier one.
    let mut side = fork;
    for n in 20..=24u64 {
        let miner = MinerData::new(spk(2), keryx_inference::gen_opoi_extra_data(0));
        let block = tc.build_utxo_valid_block_with_parents(n.into(), vec![side], miner, vec![]);
        tc.validate_and_insert_block(block.to_immutable()).virtual_state_task.await.unwrap();
        side = n.into();
    }
    assert_eq!(tc.get_sink(), side);
    assert_eq!(price(HOUR + 2, side), at(KRX_RATE_INITIAL));
    assert_eq!(price(HOUR + 2, later), at(RATE));
    tc.shutdown(handles);
}

/// The snapshot of a pruning sample brings the KRX rates to a node that never saw the publications,
/// and a snapshot without them is refused.
#[tokio::test]
async fn the_krx_rates_come_with_the_snapshot() {
    use crate::model::stores::krx_rates::KrxRatesStoreReader;
    use keryx_consensus_core::collateral::ServiceLedgerSnapshot;
    use keryx_consensus_core::config::params::KRX_RATE_INITIAL;
    use keryx_consensus_core::krx_rate::{KrxRates, RATE_HOUR_DAA};

    use keryx_database::prelude::ConnBuilder;

    const HOUR: u64 = 400;
    let mut params = h19_params_at(HOUR * RATE_HOUR_DAA - 25);
    params.blockrate.finality_depth = 10;
    let config = ConfigBuilder::new(params).skip_proof_of_work().build();
    let (db_lifetime, db) = keryx_database::create_temp_db!(ConnBuilder::default().with_files_limit(10));
    let (dummy_sender, _receiver) = async_channel::unbounded();
    let tc = TestConsensus::with_db(db.clone(), &config, dummy_sender);
    std::mem::forget(db_lifetime);
    let handles = tc.init();
    let vp = tc.virtual_processor().clone();
    let block = |n: u64| Hash::from(9_000_000 + n);
    let mut parent = config.genesis.hash;
    let mut published = KrxRates::default();
    (1..=30).rev().for_each(|back| { published.record((HOUR - back) * RATE_HOUR_DAA, KRX_RATE_INITIAL + back * 1_000); });
    for n in 1..=45u64 {
        assert_eq!(tc.add_utxo_valid_block_with_parents(block(n), vec![parent], vec![]).await.unwrap(), BlockStatus::StatusUTXOValid);
        if n == 2 {
            vp.krx_rates_store.set(block(n), published.clone()).unwrap();
        }
        parent = block(n);
    }
    let samples: Vec<Hash> = (3..=45u64).map(block).filter(|h| vp.is_pruning_sample_block(*h)).collect();
    assert!(samples.len() >= 3);
    for sample in samples {
        let bytes = vp.service_ledger_snapshot_store.get(sample).unwrap().expect("a sample carries its snapshot");
        let snapshot = ServiceLedgerSnapshot::from_bytes(&bytes).unwrap();
        assert_eq!(snapshot.krx_rates.as_ref(), Some(&published));
        let daa = config.genesis.daa_score + 60;
        let price = vp.ai_request_price(daa, sample);

        // A node without the history: the rates of the sample are missing until the import.
        let mut batch = rocksdb::WriteBatch::default();
        vp.krx_rates_store.delete_batch(&mut batch, sample).unwrap();
        db.write(batch).unwrap();
        assert!(vp.krx_rates_store.get(sample).is_err());
        let mut without = snapshot.clone();
        without.krx_rates = None;
        assert!(vp.install_service_ledger_snapshot(sample, without.to_bytes(), without).is_err());
        assert!(vp.krx_rates_store.get(sample).is_err());
        vp.install_service_ledger_snapshot(sample, bytes, snapshot).unwrap();
        assert_eq!(vp.krx_rates_store.get(sample).unwrap(), published);
        assert_eq!(vp.ai_request_price(daa, sample), price);
    }
    tc.shutdown(handles);
}

/// A request admitted at one price leaves the templates once the price rises past it.
#[tokio::test]
async fn a_template_drops_a_request_the_price_outran() {
    use crate::model::stores::krx_rates::KrxRatesStoreReader;
    use keryx_consensus_core::api::args::TransactionValidationArgs;
    use keryx_consensus_core::config::params::{GEMMA_4_26B_A4B_SMALL_MODEL_ID, KRX_RATE_INITIAL, inference_price_h19};
    use keryx_consensus_core::krx_rate::{KrxRates, RATE_HOUR_DAA};
    use keryx_consensus_core::subnets::SUBNETWORK_ID_AI_REQUEST;
    use keryx_consensus_core::tx::{MutableTransaction, TransactionInput, TransactionOutput};

    const HOUR: u64 = 300;
    let config = ConfigBuilder::new(h19_params_at(HOUR * RATE_HOUR_DAA)).skip_proof_of_work().build();
    let tc = TestConsensus::new(&config);
    let handles = tc.init();
    let spk = ScriptPublicKey::new(0, ScriptVec::from_slice(&[0x51]));
    let miner = MinerData::new(spk.clone(), keryx_inference::gen_opoi_extra_data(0));
    let mut tip = config.genesis.hash;
    for n in 1..=6u64 {
        let block = tc.build_utxo_valid_block_with_parents(n.into(), vec![tip], miner.clone(), vec![]);
        tc.validate_and_insert_block(block.to_immutable()).virtual_state_task.await.unwrap();
        tip = n.into();
    }
    let (outpoint, entry) = tc.get_virtual_utxos(None, 1_000, false).into_iter().find(|(_, e)| e.script_public_key == spk).unwrap();
    let prompt = [b'p'; 1_000];
    let (reward, fee) = inference_price_h19(&GEMMA_4_26B_A4B_SMALL_MODEL_ID, prompt.len(), 1_000, 256, KRX_RATE_INITIAL).unwrap();
    let keys = [keryx_inference::escrow_pubkey_of(&[7; 32]).unwrap()];
    let payload = keryx_inference::seal_request_h19(GEMMA_4_26B_A4B_SMALL_MODEL_ID, 256, reward, fee, &prompt, 1_000, &keys).unwrap().0;
    let vault = ScriptPublicKey::new(0, ScriptVec::from_slice(&keryx_inference::INFERENCE_VAULT_SCRIPT[..]));
    let outputs = vec![TransactionOutput::new(entry.amount - reward - fee, spk.clone()), TransactionOutput::new(reward, vault)];
    let tx = Transaction::new(TX_VERSION, vec![TransactionInput::new(outpoint, vec![], 0, 0)], outputs, 0, SUBNETWORK_ID_AI_REQUEST, 0, payload.serialize());
    let mut mtx = MutableTransaction::from_tx(tx);
    tc.validate_mempool_transaction(&mut mtx, &TransactionValidationArgs::new(None)).unwrap();

    let store = tc.virtual_processor().krx_rates_store.clone();
    assert!(store.get(tip).unwrap().hours().is_empty());
    // The same tip with the rates of the two days before: unchanged, then a KRX worth one part in 3.8M less.
    for (rate, kept) in [(KRX_RATE_INITIAL, true), (KRX_RATE_INITIAL - 1, false)] {
        let mut rates = KrxRates::default();
        (1..=48).rev().for_each(|back| { rates.record((HOUR - back) * RATE_HOUR_DAA, rate); });
        store.set(tip, rates).unwrap();
        let selector = RejectAwareSelector { txs: Some(vec![mtx.tx.as_ref().clone()]), rejected: 0 };
        let block = tc.build_block_template(miner.clone(), Box::new(selector), TemplateBuildMode::Infallible).unwrap().block;
        assert_eq!(block.transactions.iter().any(|t| t.id() == mtx.tx.id()), kept, "rate {rate}");
        assert_eq!(tc.validate_mempool_transaction(&mut MutableTransaction::from_tx(mtx.tx.as_ref().clone()), &TransactionValidationArgs::new(None)).is_ok(), kept);
    }
    tc.shutdown(handles);
}

/// A keyless request is drawn, awaits its key, refuses the ones it does not commit to, and is armed
/// for the drawn miners by the right one, which opens the prompt.
#[tokio::test]
async fn the_key_of_a_request_is_released_to_the_drawn_miners() {
    use keryx_consensus_core::api::args::TransactionValidationArgs;
    use keryx_consensus_core::collateral::{KeyReleaseUse, named_miners, private_cohort_seed};
    use keryx_consensus_core::config::params::{KRX_RATE_INITIAL, POM_TIERS_H19, inference_price_h19};
    use keryx_consensus_core::pom::PomProof;
    use keryx_consensus_core::subnets::{SUBNETWORK_ID_AI_REQUEST, SUBNETWORK_ID_AI_REQUEST_PART};
    use keryx_consensus_core::tx::{MutableTransaction, TransactionInput, TransactionOutput};
    use keryx_inference::key_release::ReleaseContext;
    use keryx_inference::{AiKeyRelease, open_request_keyless, open_request_named, seal_request_keyless, seal_request_named};

    const TIER: u8 = 5;
    const MINERS: u8 = 5;
    let mut params = h19_params_at(0);
    params.pom_activation = ForkActivation::always();
    params.verifiable_inference_activation = ForkActivation::always();
    params.key_release_activation = ForkActivation::always();
    let config = ConfigBuilder::new(params).skip_proof_of_work().build();
    let tc = TestConsensus::new(&config);
    let handles = tc.init();

    let spk = |i: u8| ScriptPublicKey::new(0, ScriptVec::from_slice(&[0x50 + i]));
    let miner = |i: u8| {
        let key = keryx_inference::escrow_pubkey_of(&[i; 32]).unwrap();
        let mut data = MinerData::new(spk(i), keryx_inference::gen_opoi_extra_data(0));
        data.extra_data.extend_from_slice(format!("/escrow:{}", key.iter().map(|b| format!("{b:02x}")).collect::<String>()).as_bytes());
        data
    };
    let proof = || PomProof {
        tier: TIER,
        trace_root: [0; 32],
        pow_value: [0; 32],
        final_state: 0,
        initial_trace_path: vec![],
        final_trace_path: vec![],
        openings: vec![],
        steps_v2: None,
        v3: None,
        v4: None,
        task: None,
    };
    let mut tip = config.genesis.hash;
    let mut n = 0u64;
    let mut mine = async |txs: Vec<Transaction>| {
        n += 1;
        let mut block = tc.build_utxo_valid_block_with_parents(n.into(), vec![tip], miner(1 + (n % MINERS as u64) as u8), vec![]);
        block.transactions.extend(txs);
        block.header.hash_merkle_root = keryx_consensus_core::merkle::calc_hash_merkle_root(block.transactions.iter());
        block.header.pom_tier = TIER;
        let status = tc.validate_and_insert_block(block.to_immutable().with_pom_proof(proof())).virtual_state_task.await.unwrap();
        assert_eq!(status, BlockStatus::StatusUTXOValid);
        tip = n.into();
    };
    for _ in 0..10 {
        mine(vec![]).await;
    }

    let (outpoint, entry) = tc.get_virtual_utxos(None, 1_000, false).into_iter().find(|(_, e)| e.script_public_key == spk(1)).unwrap();
    let model = POM_TIERS_H19[TIER as usize].model_id;
    let prompt = [b'p'; 1_000];
    let (reward, fee) = inference_price_h19(&model, prompt.len(), 1_000, 256, KRX_RATE_INITIAL).unwrap();
    let (payload, _, secret) = seal_request_keyless(model, 256, reward, fee, &prompt, 1_000, &private_cohort_seed(&outpoint)).unwrap();
    let vault = ScriptPublicKey::new(0, ScriptVec::from_slice(&keryx_inference::INFERENCE_VAULT_SCRIPT[..]));
    let outputs = vec![TransactionOutput::new(entry.amount - reward - fee, spk(1)), TransactionOutput::new(reward, vault)];
    let tx = Transaction::new(TX_VERSION, vec![TransactionInput::new(outpoint, vec![], 0, 0)], outputs, 0, SUBNETWORK_ID_AI_REQUEST, 0, payload.serialize());
    let mut mtx = MutableTransaction::from_tx(tx);
    tc.validate_mempool_transaction(&mut mtx, &TransactionValidationArgs::new(None)).unwrap();
    let request = mtx.tx.as_ref().clone();
    let request_hash = request.id().as_bytes();
    mine(vec![request]).await;

    let mut waited = 0;
    while tc.get_awaited_key(&request_hash).is_none() {
        mine(vec![]).await;
        waited += 1;
        assert!(waited < 30, "never drawn");
    }
    let awaited = tc.get_awaited_key(&request_hash).unwrap();
    let escrows: Vec<[u8; 32]> = awaited.escrows.iter().map(|e| e.as_bytes()).collect();
    assert_eq!((awaited.round, escrows.len()), (1, 3));

    let release_tx = |secret: &keryx_inference::PrivateRequestSecret, round: u8, escrows: &[[u8; 32]]| {
        let context = ReleaseContext { request_txid: request_hash, round };
        let release = AiKeyRelease { context, release: secret.release_key(&context, escrows).unwrap() };
        (Transaction::new(0, vec![], vec![], 0, SUBNETWORK_ID_AI_REQUEST_PART, 0, release.serialize()), release)
    };
    let everyone: Vec<[u8; 32]> = (1..=MINERS).map(|i| keryx_inference::escrow_pubkey_of(&[i; 32]).unwrap()).collect();
    let (_, _, stranger) = seal_request_keyless(model, 256, reward, fee, &prompt, 1_000, &private_cohort_seed(&outpoint)).unwrap();
    for (bad, usage, why) in [
        (release_tx(&stranger, 1, &escrows).0, Some(KeyReleaseUse::Awaited), "another key"),
        (release_tx(&secret, 1, &everyone).0, None, "the whole cohort"),
        (release_tx(&secret, 1, &escrows[..2]).0, None, "one drawn miner left out"),
        (release_tx(&secret, 2, &escrows).0, None, "another round"),
    ] {
        assert_eq!(tc.key_release_use(&bad.payload), usage, "{why}");
        if usage.is_some() {
            let mut mtx = MutableTransaction::from_tx(bad.clone());
            assert!(tc.validate_mempool_transaction(&mut mtx, &TransactionValidationArgs::new(None)).is_err(), "{why}");
        }
        mine(vec![bad]).await;
        assert_eq!(tc.get_awaited_key(&request_hash).as_ref(), Some(&awaited), "{why}");
    }
    assert!(escrows.iter().all(|e| tc.awaited_response_deadline(&request_hash, e).is_none()));

    let (good, release) = release_tx(&secret, 1, &escrows);
    assert_eq!(tc.key_release_use(&good.payload), Some(KeyReleaseUse::Awaited));
    tc.validate_mempool_transaction(&mut MutableTransaction::from_tx(good.clone()), &TransactionValidationArgs::new(None)).unwrap();
    mine(vec![good.clone()]).await;
    mine(vec![]).await;
    assert_eq!(tc.get_awaited_key(&request_hash), None);
    assert_eq!(tc.key_release_use(&good.payload), None, "taken once");
    let info = tc.request_key(&request_hash).unwrap();
    assert_eq!((info.awaited, info.released_round, info.release), (None, 1, good.payload.clone()));
    for i in 1..=MINERS {
        let key = keryx_inference::escrow_pubkey_of(&[i; 32]).unwrap();
        let drawn = escrows.contains(&key);
        assert_eq!(tc.awaited_response_deadline(&request_hash, &key).is_some(), drawn);
        let opened = open_request_keyless(&payload, &[], &release.release, &release.context, &[i; 32]);
        assert_eq!(opened.map(|o| o.prompt.clone()).ok(), drawn.then(|| prompt.to_vec()));
    }

    // A request that names its miners is armed for them by the next block, without a release.
    let (outpoint, entry) = tc
        .get_virtual_utxos(None, 1_000, false)
        .into_iter()
        .find(|(o, e)| e.script_public_key == spk(1) && *o != outpoint && e.amount > reward + fee)
        .unwrap();
    let seed = private_cohort_seed(&outpoint);
    let pool: Vec<_> = tc
        .get_service_providers(None)
        .providers
        .iter()
        .filter(|p| p.tier == TIER)
        .map(|p| (p.identity, Hash::from_bytes(p.escrow_pubkey), p.blocks))
        .collect();
    let named: Vec<[u8; 32]> = named_miners(&seed, &pool).iter().map(|(_, escrow)| escrow.as_bytes()).collect();
    assert_eq!(named.len(), 3);
    let (payload, _) = seal_request_named(model, 256, reward, fee, &prompt, 1_000, &seed, &named).unwrap();
    let vault = ScriptPublicKey::new(0, ScriptVec::from_slice(&keryx_inference::INFERENCE_VAULT_SCRIPT[..]));
    let outputs = vec![TransactionOutput::new(entry.amount - reward - fee, spk(1)), TransactionOutput::new(reward, vault)];
    let tx = Transaction::new(TX_VERSION, vec![TransactionInput::new(outpoint, vec![], 0, 0)], outputs, 0, SUBNETWORK_ID_AI_REQUEST, 0, payload.serialize());
    let mut mtx = MutableTransaction::from_tx(tx);
    tc.validate_mempool_transaction(&mut mtx, &TransactionValidationArgs::new(None)).unwrap();
    let request_hash = mtx.tx.id().as_bytes();
    mine(vec![mtx.tx.as_ref().clone()]).await;
    mine(vec![]).await;
    mine(vec![]).await;
    assert_eq!(tc.get_awaited_key(&request_hash), None);
    for i in 1..=MINERS {
        let key = keryx_inference::escrow_pubkey_of(&[i; 32]).unwrap();
        assert_eq!(tc.awaited_response_deadline(&request_hash, &key).is_some(), named.contains(&key));
        assert_eq!(open_request_named(&payload, &[i; 32]).is_ok(), named.contains(&key));
    }
    tc.shutdown(handles);
}

/// Across the Ignition gate a request priced by one rule is refused under the other, by the mempool
/// and by the templates, and the whole price reaches the reward vault after it.
#[tokio::test]
async fn the_ignition_gate_switches_the_request_price() {
    use keryx_consensus_core::api::args::TransactionValidationArgs;
    use keryx_consensus_core::config::params::{GEMMA_4_26B_A4B_SMALL_MODEL_ID, KRX_RATE_INITIAL, inference_price_h19, inference_price_ignition};
    use keryx_consensus_core::subnets::SUBNETWORK_ID_AI_REQUEST;
    use keryx_consensus_core::tx::{MutableTransaction, TransactionInput, TransactionOutput};

    const GATE: u64 = 10;
    let mut params = h19_params_at(0);
    params.ignition_activation = ForkActivation::new(GATE);
    let config = ConfigBuilder::new(params).skip_proof_of_work().build();
    let tc = TestConsensus::new(&config);
    let handles = tc.init();
    let spk = ScriptPublicKey::new(0, ScriptVec::from_slice(&[0x51]));
    let miner = MinerData::new(spk.clone(), keryx_inference::gen_opoi_extra_data(0));
    let prompt = [b'p'; 1_000];
    let keys = [keryx_inference::escrow_pubkey_of(&[7; 32]).unwrap()];
    let model = &GEMMA_4_26B_A4B_SMALL_MODEL_ID;
    let old = inference_price_h19(model, prompt.len(), 1_000, 256, KRX_RATE_INITIAL).unwrap();
    let new = inference_price_ignition(model, prompt.len(), 1_000, 256, KRX_RATE_INITIAL, keryx_consensus_core::config::params::Lineup::H19).unwrap();
    assert_eq!(new.0, old.0 + old.1);

    let mut tip = config.genesis.hash;
    let mut requests = Vec::new();
    let mut seen = [0; 2];
    for n in 1..=14u64 {
        let block = tc.build_utxo_valid_block_with_parents(n.into(), vec![tip], miner.clone(), vec![]);
        tc.validate_and_insert_block(block.to_immutable()).virtual_state_task.await.unwrap();
        tip = n.into();
        if n == 6 {
            let (outpoint, entry) = tc.get_virtual_utxos(None, 1_000, false).into_iter().find(|(_, e)| e.script_public_key == spk).unwrap();
            for (reward, fee) in [old, new] {
                let payload = keryx_inference::seal_request_h19(*model, 256, reward, fee, &prompt, 1_000, &keys).unwrap().0;
                let vault = ScriptPublicKey::new(0, ScriptVec::from_slice(&keryx_inference::INFERENCE_VAULT_SCRIPT[..]));
                let outputs = vec![TransactionOutput::new(entry.amount - reward - fee, spk.clone()), TransactionOutput::new(reward, vault)];
                let input = TransactionInput::new(outpoint, vec![], 0, 0);
                requests.push(Transaction::new(TX_VERSION, vec![input], outputs, 0, SUBNETWORK_ID_AI_REQUEST, 0, payload.serialize()));
            }
        }
        let active = tc.get_virtual_daa_score() >= GATE;
        for (i, tx) in requests.iter_mut().enumerate() {
            let expected = active == (i == 1);
            let mut mtx = MutableTransaction::from_tx(tx.clone());
            let admitted = tc.validate_mempool_transaction(&mut mtx, &TransactionValidationArgs::new(None));
            assert_eq!(admitted.is_ok(), expected, "block {n}, request {i}: {admitted:?}");
            if expected {
                *tx = mtx.tx.as_ref().clone();
            }
            let selector = RejectAwareSelector { txs: Some(vec![tx.clone()]), rejected: 0 };
            let block = tc.build_block_template(miner.clone(), Box::new(selector), TemplateBuildMode::Infallible).unwrap().block;
            assert_eq!(block.transactions.iter().any(|t| t.id() == tx.id()), expected, "block {n}, request {i}");
        }
        if !requests.is_empty() {
            seen[active as usize] += 1;
        }
    }
    assert!(seen.iter().all(|blocks| *blocks > 1), "{seen:?}");
    tc.shutdown(handles);
}

/// From H19 an underpaid request is neither valid in a chain block nor accepted from a merged one.
#[tokio::test]
async fn an_underpaid_request_is_not_accepted_from_a_merged_block() {
    use crate::model::stores::acceptance_data::AcceptanceDataStoreReader;
    use keryx_consensus_core::api::args::TransactionValidationArgs;
    use keryx_consensus_core::config::params::{GEMMA_4_26B_A4B_SMALL_MODEL_ID, KRX_RATE_INITIAL, inference_price_h19};
    use keryx_consensus_core::merkle::calc_hash_merkle_root;
    use keryx_consensus_core::subnets::SUBNETWORK_ID_AI_REQUEST;
    use keryx_consensus_core::tx::{MutableTransaction, TransactionInput, TransactionOutpoint, TransactionOutput};

    const MAX_TOKENS: u32 = 256;
    let prompt = vec![b'p'; 1_000];
    let (reward, fee) = inference_price_h19(&GEMMA_4_26B_A4B_SMALL_MODEL_ID, prompt.len(), 1_000, MAX_TOKENS, KRX_RATE_INITIAL).unwrap();
    let keys = [keryx_inference::escrow_pubkey_of(&[7; 32]).unwrap()];

    let mut seen = Vec::new();
    for merged in [false, true] {
        for paid in [true, false] {
            let config = ConfigBuilder::new(h19_params_at(0)).skip_proof_of_work().build();
            let tc = TestConsensus::new(&config);
            let handles = tc.init();

            // OP_TRUE: the mined coins are spent without a signature.
            let spk = ScriptPublicKey::new(0, ScriptVec::from_slice(&[0x51]));
            let miner = MinerData::new(spk.clone(), keryx_inference::gen_opoi_extra_data(0));
            let mut tip = config.genesis.hash;
            for n in 1..=6u64 {
                let block = tc.build_utxo_valid_block_with_parents(n.into(), vec![tip], miner.clone(), vec![]);
                assert_eq!(tc.validate_and_insert_block(block.to_immutable()).virtual_state_task.await.unwrap(), BlockStatus::StatusUTXOValid);
                tip = n.into();
            }
            let coinbase = tc.get_block(4u64.into()).unwrap().transactions[0].clone();
            let index = coinbase.outputs.iter().position(|o| o.script_public_key == spk).expect("a spendable miner output");
            let coins = coinbase.outputs[index].value;
            let request = |reward: u64, fee: u64| {
                let payload = keryx_inference::seal_request_h19(GEMMA_4_26B_A4B_SMALL_MODEL_ID, MAX_TOKENS, reward, fee, &prompt, 1_000, &keys).unwrap().0;
                let input = TransactionInput::new(TransactionOutpoint::new(coinbase.id(), index as u32), vec![], 0, 0);
                let vault = ScriptPublicKey::new(0, ScriptVec::from_slice(&keryx_inference::INFERENCE_VAULT_SCRIPT[..]));
                let outputs = vec![TransactionOutput::new(coins - reward - fee, spk.clone()), TransactionOutput::new(reward, vault)];
                Transaction::new(TX_VERSION, vec![input], outputs, 0, SUBNETWORK_ID_AI_REQUEST, 0, payload.serialize())
            };
            let mut honest = MutableTransaction::from_tx(request(reward, fee));
            tc.validate_mempool_transaction(&mut honest, &TransactionValidationArgs::new(None)).expect("a paid request is admitted");
            let tx = if paid {
                honest.tx
            } else {
                let mut cheap = MutableTransaction::from_tx(request(reward / 100, fee / 100));
                let refusal = tc.validate_mempool_transaction(&mut cheap, &TransactionValidationArgs::new(None)).unwrap_err().to_string();
                assert!(refusal.contains("inference_reward"), "{refusal}");
                let cheap = MutableTransaction::with_entries(cheap.tx, honest.entries.iter().map(|e| e.clone().unwrap()).collect());
                cheap.tx.set_storage_mass(tc.calculate_transaction_contextual_masses(&cheap).unwrap().storage_mass);
                cheap.tx
            };
            let id = tx.id();

            // The block commits to the state before its own transactions: the request is added to a valid block.
            let mut block = tc.build_utxo_valid_block_with_parents(10u64.into(), vec![tip], miner.clone(), vec![]);
            block.transactions.push(tx.as_ref().clone());
            block.header.hash_merkle_root = calc_hash_merkle_root(block.transactions.iter());

            let accepting: Hash = if merged {
                // A longer branch is selected first, then a block merges the one with the request.
                for (n, parent) in [(21u64, tip), (22, 21u64.into())] {
                    let b = tc.build_utxo_valid_block_with_parents(n.into(), vec![parent], miner.clone(), vec![]);
                    tc.validate_and_insert_block(b.to_immutable()).virtual_state_task.await.unwrap();
                }
                tc.validate_and_insert_block(block.to_immutable()).virtual_state_task.await.unwrap();
                assert_eq!(tc.get_block_status(10u64.into()), Some(BlockStatus::StatusUTXOPendingVerification), "off the chain");
                let b = tc.build_utxo_valid_block_with_parents(30u64.into(), vec![22u64.into(), 10u64.into()], miner.clone(), vec![]);
                tc.validate_and_insert_block(b.to_immutable()).virtual_state_task.await.unwrap();
                30u64.into()
            } else {
                tc.validate_and_insert_block(block.to_immutable()).virtual_state_task.await.unwrap();
                let b = tc.build_utxo_valid_block_with_parents(30u64.into(), vec![tc.get_sink()], miner.clone(), vec![]);
                tc.validate_and_insert_block(b.to_immutable()).virtual_state_task.await.unwrap();
                30u64.into()
            };
            assert_eq!(tc.get_block_status(accepting), Some(BlockStatus::StatusUTXOValid));
            let acceptance = tc.virtual_processor().acceptance_data_store.get(accepting).unwrap();
            let accepted = acceptance.iter().any(|m| m.accepted_transactions.iter().any(|t| t.transaction_id == id));
            eprintln!("REQUEST merged={merged} paid={paid}: block {:?}, accepted {accepted}", tc.get_block_status(10u64.into()).unwrap());
            seen.push((merged, paid, accepted));
            tc.shutdown(handles);
        }
    }
    assert_eq!(seen, [(false, true, true), (false, false, false), (true, true, true), (true, false, false)]);
}

/// A block merged across the H19 gate keeps the tier of its own lineup.
#[tokio::test]
async fn a_block_merged_across_the_h19_gate_keeps_its_old_tier() {
    use crate::model::stores::daa::DaaStoreReader;
    use crate::model::stores::ghostdag::GhostdagStoreReader;
    use keryx_consensus_core::collateral::{escrow_miner_key, miner_key};
    use keryx_consensus_core::config::params::{ForkActivation, TIER_REWARD_BPS_H18, TIER_REWARD_BPS_H19};
    use keryx_consensus_core::pom::PomProof;

    let mut params = MAINNET_PARAMS;
    params.pom_activation = ForkActivation::always();
    params.pom_v3_activation = ForkActivation::always();
    params.h18_activation = ForkActivation::always();
    params.h19_activation = ForkActivation::new(2);
    let config = ConfigBuilder::new(params).skip_proof_of_work().build();
    let tc = TestConsensus::new(&config);
    let handles = tc.init();

    let miner = |secret: u8| {
        let key = keryx_inference::escrow_pubkey_of(&[secret; 32]).unwrap();
        let mut data = new_miner_data();
        data.extra_data.extend_from_slice(format!("/escrow:{}", key.iter().map(|b| format!("{b:02x}")).collect::<String>()).as_bytes());
        let ids = (miner_key(&data.script_public_key), escrow_miner_key(&key));
        (data, ids)
    };
    let (old, _) = miner(1);
    let (new, new_ids) = miner(2);
    let mut parent = config.genesis.hash;
    for (n, data, tier) in [(1u64, &old, 5u8), (2, &old, 5), (3, &new, 5), (4, &new, 0), (5, &new, 0)] {
        let mut mutable = tc.build_utxo_valid_block_with_parents(n.into(), vec![parent], data.clone(), vec![]);
        assert_eq!(mutable.header.daa_score, n - 1);
        mutable.header.pom_tier = tier;
        let proof = PomProof {
            tier,
            trace_root: [0; 32],
            pow_value: [0; 32],
            final_state: 0,
            initial_trace_path: vec![],
            final_trace_path: vec![],
            openings: vec![],
            steps_v2: None,
            v3: None,
            v4: None,
            task: None,
        };
        tc.validate_and_insert_block(mutable.to_immutable().with_pom_proof(proof)).virtual_state_task.await.unwrap();
        parent = n.into();
    }

    let vp = tc.virtual_processor().clone();
    assert!(vp.service_producers_of_chain_block(3u64.into()).is_empty(), "block 2 is from before the gate");
    assert_eq!(vp.service_producers_of_chain_block(4u64.into()), vec![(new_ids.0, 5, new_ids.1)]);
    assert_eq!(vp.service_eligible_miners(5u64.into(), 5), vec![new_ids]);

    // Both miners are in probation: each earns the floor of its own schedule.
    for (merging, blue, bps) in [(3u64, 2u64, TIER_REWARD_BPS_H18[0]), (4, 3, TIER_REWARD_BPS_H19[0])] {
        let ghostdag = vp.ghostdag_store.get_data(merging.into()).unwrap();
        let non_daa = vp.daa_excluded_store.get_mergeset_non_daa(merging.into()).unwrap();
        let map = vp.tier_bps_by_block(&ghostdag, &non_daa, merging - 1, None);
        assert_eq!(map.get(&Hash::from(blue)), Some(&bps), "block {blue} merged by {merging}");
    }

    tc.shutdown(handles);
}

/// The reserve goes through the Ignition gate without a reset, and a coinbase of the previous rule is
/// refused after it by a verifying node and by a trusting one.
#[tokio::test]
async fn the_ignition_gate_switches_the_reserve_rule() {
    use crate::model::stores::tier_reserve::TierReserveStoreReader;
    use keryx_consensus_core::config::params::{RATIO_REWARD_BPS_V3, TIER_REWARD_BPS_H19};
    use keryx_consensus_core::merkle::calc_hash_merkle_root;

    const GATE: u64 = 5;
    for verifying in [false, true] {
        let mut params = h19_params_at(0);
        params.pom_activation = ForkActivation::always();
        params.ratio_reward_activation = ForkActivation::always();
        params.ignition_activation = ForkActivation::new(GATE);
        if verifying {
            params.ratio_verification_activation = ForkActivation::always();
            params.exact_verification_activation = ForkActivation::always();
        }
        let config = ConfigBuilder::new(params).skip_proof_of_work().build();
        let tc = TestConsensus::new(&config);
        let handles = tc.init();
        let vp = tc.virtual_processor().clone();
        assert_eq!(vp.trust_coinbase_at(GATE), !verifying);

        let miner = new_miner_data();
        let mut parent = config.genesis.hash;
        let mut reserve = 0u64;
        for n in 1..=9u64 {
            let block = tc.build_utxo_valid_block_with_parents(n.into(), vec![parent], miner.clone(), vec![]);
            let daa = block.header.daa_score;
            if daa >= GATE {
                // The same block with the coinbase of the previous rule.
                let mut forged = block.clone();
                let cut = vp.coinbase_manager.base_miner_cut(daa - 1);
                let earned = cut * TIER_REWARD_BPS_H19[0] / 10_000;
                let withheld = earned - earned * RATIO_REWARD_BPS_V3[0] / 10_000;
                forged.transactions[0].outputs.push(keryx_consensus_core::tx::TransactionOutput::new(withheld, crate::processes::coinbase::burn_script_public_key()));
                forged.transactions[0].finalize();
                forged.header.hash_merkle_root = calc_hash_merkle_root(forged.transactions.iter());
                forged.header.hash = (100 + n).into();
                let status = tc.validate_and_insert_block(forged.to_immutable()).virtual_state_task.await.unwrap();
                assert_eq!(status, BlockStatus::StatusDisqualifiedFromChain, "daa {daa}, verifying {verifying}");
            }
            let status = tc.validate_and_insert_block(block.to_immutable()).virtual_state_task.await.unwrap();
            assert_eq!(status, BlockStatus::StatusUTXOValid, "daa {daa}, verifying {verifying}");
            let after = vp.tier_reserve_store.get(n.into()).unwrap().reserve;
            if n > 1 {
                let cut = vp.coinbase_manager.base_miner_cut(daa - 1);
                let earned = cut * TIER_REWARD_BPS_H19[0] / 10_000;
                let withheld = earned - earned * RATIO_REWARD_BPS_V3[0] / 10_000;
                let kept = if daa >= GATE { withheld } else { 0 };
                assert_eq!(after - reserve, cut - earned + kept, "daa {daa}, verifying {verifying}");
            }
            reserve = after;
            parent = n.into();
        }

        // Reorgs across the gate, away and back, give every branch the same reserve per DAA score.
        let mut tips = [Hash::from(9), Hash::from(3)];
        for (branch, base, len) in [(1usize, 200u64, 8u64), (0, 300, 5)] {
            for n in base..base + len {
                let block = tc.build_utxo_valid_block_with_parents(n.into(), vec![tips[branch]], miner.clone(), vec![]);
                tc.validate_and_insert_block(block.to_immutable()).virtual_state_task.await.unwrap();
                tips[branch] = n.into();
            }
            assert_eq!(tc.get_sink(), tips[branch], "verifying {verifying}");
            assert_eq!(tc.block_status(tips[branch]), BlockStatus::StatusUTXOValid);
        }
        for daa in 3..9u64 {
            let side = vp.tier_reserve_store.get((200 + daa - 3).into()).unwrap();
            assert_eq!(side, vp.tier_reserve_store.get((daa + 1).into()).unwrap(), "daa {daa}, verifying {verifying}");
        }
        tc.shutdown(handles);
    }
}

/// Grids published by their address change the rewards at the end of their notice, block for block the
/// same on a verifying and on a trusting node, and only on the chain that accepted them.
#[tokio::test]
async fn published_grids_change_the_rewards_after_their_notice() {
    use crate::model::stores::headers::HeaderStoreReader;
    use crate::model::stores::reward_grids::RewardGridsStoreReader;
    use crate::model::stores::tier_reserve::TierReserveStoreReader;
    use keryx_addresses::{Address, Prefix, Version};
    use keryx_consensus_core::api::args::TransactionValidationArgs;
    use keryx_consensus_core::errors::block::RuleError;
    use keryx_consensus_core::merkle::calc_hash_merkle_root;
    use keryx_consensus_core::reward_grid::{HOLDER_GRID_INITIAL, Publication, RewardGridParams, RewardGrids, TIER_GRID_INITIAL};
    use keryx_consensus_core::subnets::SUBNETWORK_ID_REWARD_GRID;
    use keryx_consensus_core::tx::{MutableTransaction, TransactionInput, TransactionOutpoint, TransactionOutput};

    const GATE: u64 = 8;
    const TIER_NOTICE: u64 = 4;
    const HOLDER_NOTICE: u64 = 7;
    let pair = |secret: u8| secp256k1::Keypair::from_seckey_slice(secp256k1::SECP256K1, &[secret; 32]).unwrap();
    let spk = |secret: u8| keryx_txscript::pay_to_address_script(&Address::new(Prefix::Mainnet, Version::PubKey, &pair(secret).x_only_public_key().0.serialize()));
    let (mut tiers, mut holder) = (TIER_GRID_INITIAL, HOLDER_GRID_INITIAL);
    tiers.0[0] = 5_000;
    holder.bps[0] = 800;

    for verifying in [false, true] {
        let mut params = h19_params_at(0);
        params.pom_activation = ForkActivation::always();
        params.ratio_reward_activation = ForkActivation::always();
        params.ignition_activation = ForkActivation::new(GATE);
        params.reward_grid = RewardGridParams {
            key: Hash::from_bytes(pair(1).x_only_public_key().0.serialize()),
            tier_notice: TIER_NOTICE,
            holder_notice: HOLDER_NOTICE,
            model_notice: 0,
            model_lock: 0,
        };
        if verifying {
            params.ratio_verification_activation = ForkActivation::always();
            params.exact_verification_activation = ForkActivation::always();
        }
        let config = ConfigBuilder::new(params).skip_proof_of_work().build();
        let tc = TestConsensus::new(&config);
        let handles = tc.init();
        let vp = tc.virtual_processor().clone();
        assert_eq!(vp.trust_coinbase_at(GATE), !verifying);

        let build = |hash: u64, parent: Hash, secret: u8, txs: Vec<Transaction>| {
            tc.build_utxo_valid_block_with_parents(hash.into(), vec![parent], MinerData::new(spk(secret), keryx_inference::gen_opoi_extra_data(0)), txs)
        };
        let mine = async |hash: u64, parent: Hash, secret: u8, txs: Vec<Transaction>| {
            let block = build(hash, parent, secret, txs);
            assert_eq!(tc.validate_and_insert_block(block.to_immutable()).virtual_state_task.await.unwrap(), BlockStatus::StatusUTXOValid, "block {hash}");
            Hash::from(hash)
        };
        let publish = |utxos: &[(TransactionOutpoint, keryx_consensus_core::tx::UtxoEntry)], nth: usize, secret: u8, payload: Vec<u8>| {
            let (outpoint, entry) = utxos.iter().filter(|(_, e)| e.script_public_key == spk(secret)).nth(nth).expect("mined coins");
            let outputs = vec![TransactionOutput::new(entry.amount - 1_000_000, spk(secret))];
            let tx = Transaction::new(TX_VERSION, vec![TransactionInput::new(*outpoint, vec![], 0, 1)], outputs, 0, SUBNETWORK_ID_REWARD_GRID, 0, payload);
            let mtx = MutableTransaction::with_entries(tx, vec![entry.clone()]);
            mtx.tx.set_storage_mass(tc.calculate_transaction_contextual_masses(&MutableTransaction::with_entries(std::sync::Arc::new(mtx.tx.clone()), vec![entry.clone()])).unwrap().storage_mass);
            keryx_consensus_core::sign::sign(mtx, pair(secret)).tx
        };
        let admitted = |tx: &Transaction| tc.validate_mempool_transaction(&mut MutableTransaction::from_tx(tx.clone()), &TransactionValidationArgs::new(None));
        let (new_tiers, new_holder) = (Publication::Tiers(tiers).encode().unwrap(), Publication::Holder(holder).encode().unwrap());

        let mut tip = config.genesis.hash;
        for n in 1..=6u64 {
            tip = mine(n, tip, 1 + (n % 2) as u8, vec![]).await;
        }
        // Before the gate, neither the mempool nor a block takes one.
        let early = publish(&tc.get_virtual_utxos(None, 1_000, false), 0, 1, new_tiers.clone());
        assert!(admitted(&early).unwrap_err().to_string().contains("before the Ignition activation"));
        let mut refused = build(90, tip, 1, vec![]);
        refused.transactions.push(early);
        refused.header.hash_merkle_root = calc_hash_merkle_root(refused.transactions.iter());
        assert!(matches!(tc.validate_and_insert_block(refused.to_immutable()).virtual_state_task.await, Err(RuleError::RewardGridBeforeActivation(_))));
        for n in 7..=10u64 {
            tip = mine(n, tip, 1 + (n % 2) as u8, vec![]).await;
        }
        assert!(vp.headers_store.get_daa_score(tip).unwrap() >= GATE);

        let utxos = tc.get_virtual_utxos(None, 1_000, false);
        let theirs = publish(&utxos, 0, 2, new_tiers.clone());
        assert!(admitted(&theirs).unwrap_err().to_string().contains("without effect"));
        let mut malformed = new_tiers.clone();
        malformed[2..6].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(admitted(&publish(&utxos, 0, 1, malformed)).unwrap_err().to_string().contains("without effect"));
        let ours = [publish(&utxos, 0, 1, new_tiers), publish(&utxos, 1, 1, new_holder)];
        ours.iter().for_each(|tx| admitted(tx).expect("the address publishes"));

        // A block carrying them all is valid; those of the address count once a chain block accepts them.
        let fork = tip;
        let carrier = mine(20, fork, 1, [vec![theirs], ours.to_vec()].concat()).await;
        assert_eq!(vp.reward_grids_store.get(carrier).unwrap(), RewardGrids::default());
        let accepting = mine(21, carrier, 1, vec![]).await;
        let accepted = vp.headers_store.get_daa_score(accepting).unwrap();
        let state = vp.reward_grids_store.get(accepting).unwrap();
        assert_eq!(state.next_tiers(accepted), Some((accepted + TIER_NOTICE, tiers)));
        assert_eq!(state.next_holder(accepted), Some((accepted + HOLDER_NOTICE, holder)));

        let mut tip = accepting;
        let mut reserve = vp.tier_reserve_store.get(accepting).unwrap().reserve;
        for n in 22..=34u64 {
            let block = build(n, tip, 1, vec![]);
            let daa = block.header.daa_score;
            let tier_bps = if daa >= accepted + TIER_NOTICE { 5_000 } else { TIER_GRID_INITIAL.0[0] };
            let holder_bps = if daa >= accepted + HOLDER_NOTICE { 800 } else { HOLDER_GRID_INITIAL.bps[0] };
            let paid = vp.coinbase_manager.base_miner_cut(daa - 1) * tier_bps / 10_000 * holder_bps / 10_000;
            assert_eq!(block.transactions[0].outputs.iter().filter(|o| o.script_public_key == spk(1)).map(|o| o.value).sum::<u64>(), paid, "daa {daa}");

            // The verifying node refuses a coinbase that pays one sompi more than the grid.
            let mut forged = block.clone();
            forged.transactions[0].outputs.iter_mut().find(|o| o.script_public_key == spk(1)).unwrap().value += 1;
            forged.transactions[0].finalize();
            forged.header.hash_merkle_root = calc_hash_merkle_root(forged.transactions.iter());
            forged.header.hash = (1_000 + n).into();
            if verifying {
                let status = tc.validate_and_insert_block(forged.to_immutable()).virtual_state_task.await.unwrap();
                assert_eq!(status, BlockStatus::StatusDisqualifiedFromChain, "daa {daa}");
            }
            assert_eq!(tc.validate_and_insert_block(block.to_immutable()).virtual_state_task.await.unwrap(), BlockStatus::StatusUTXOValid, "daa {daa}, verifying {verifying}");
            let after = vp.tier_reserve_store.get(n.into()).unwrap().reserve;
            assert_eq!(after - reserve, vp.coinbase_manager.base_miner_cut(daa - 1) - paid, "daa {daa}, verifying {verifying}");
            reserve = after;
            tip = n.into();
        }
        assert_eq!(vp.reward_grids_store.get(tip).unwrap(), state);

        // A heavier branch that never saw them keeps the initial grids.
        let mut side = fork;
        for n in 200..=220u64 {
            tc.validate_and_insert_block(build(n, side, 2, vec![]).to_immutable()).virtual_state_task.await.unwrap();
            side = n.into();
        }
        assert_eq!(tc.get_sink(), side, "verifying {verifying}");
        assert_eq!(tc.block_status(side), BlockStatus::StatusUTXOValid);
        assert_eq!(vp.reward_grids_store.get(side).unwrap(), RewardGrids::default());
        tc.shutdown(handles);
    }
}

/// A model published on chain replaces the one of its tier after the notice, for the blocks, the
/// requests and the restarted node; only the publications of the address count.
#[tokio::test]
async fn a_published_model_changes_the_lineup() {
    use crate::model::stores::{headers::HeaderStoreReader, reward_grids::RewardGridsStoreReader};
    use keryx_addresses::{Address, Prefix, Version};
    use keryx_consensus_core::api::args::TransactionValidationArgs;
    use keryx_consensus_core::config::params::{Lineup, POM_TIERS_H19};
    use keryx_consensus_core::model_schedule::h19_model;
    use keryx_consensus_core::reward_grid::RewardGridParams;
    use keryx_consensus_core::subnets::SUBNETWORK_ID_REWARD_GRID;
    use keryx_consensus_core::tx::{MutableTransaction, TransactionInput, TransactionOutpoint, TransactionOutput};

    const TIER: u8 = 2;
    const NOTICE: u64 = 6;
    let pair = |secret: u8| secp256k1::Keypair::from_seckey_slice(secp256k1::SECP256K1, &[secret; 32]).unwrap();
    let spk = |secret: u8| keryx_txscript::pay_to_address_script(&Address::new(Prefix::Mainnet, Version::PubKey, &pair(secret).x_only_public_key().0.serialize()));
    let mut params = h19_params_at(0);
    params.ignition_activation = ForkActivation::always();
    params.reward_grid = RewardGridParams {
        key: Hash::from_bytes(pair(1).x_only_public_key().0.serialize()),
        tier_notice: 1,
        holder_notice: 1,
        model_notice: NOTICE,
        model_lock: 2,
    };
    let config = ConfigBuilder::new(params).skip_proof_of_work().build();
    let tc = TestConsensus::new(&config);
    let handles = tc.init();
    let vp = tc.virtual_processor().clone();
    let mine = async |hash: u64, parent: Hash, secret: u8, txs: Vec<Transaction>| {
        let block = tc.build_utxo_valid_block_with_parents(hash.into(), vec![parent], MinerData::new(spk(secret), keryx_inference::gen_opoi_extra_data(0)), txs);
        assert_eq!(tc.validate_and_insert_block(block.to_immutable()).virtual_state_task.await.unwrap(), BlockStatus::StatusUTXOValid, "block {hash}");
        Hash::from(hash)
    };
    let publish = |utxos: &[(TransactionOutpoint, keryx_consensus_core::tx::UtxoEntry)], secret: u8, payload: Vec<u8>| {
        let (outpoint, entry) = utxos.iter().find(|(_, e)| e.script_public_key == spk(secret)).expect("mined coins");
        let outputs = vec![TransactionOutput::new(entry.amount - 10_000_000, spk(secret))];
        let tx = Transaction::new(TX_VERSION, vec![TransactionInput::new(*outpoint, vec![], 0, 1)], outputs, 0, SUBNETWORK_ID_REWARD_GRID, 0, payload);
        let mtx = MutableTransaction::with_entries(tx, vec![entry.clone()]);
        mtx.tx.set_storage_mass(tc.calculate_transaction_contextual_masses(&MutableTransaction::with_entries(std::sync::Arc::new(mtx.tx.clone()), vec![entry.clone()])).unwrap().storage_mass);
        keryx_consensus_core::sign::sign(mtx, pair(secret)).tx
    };
    let admitted = |tx: &Transaction| tc.validate_mempool_transaction(&mut MutableTransaction::from_tx(tx.clone()), &TransactionValidationArgs::new(None));
    let mut model = h19_model(TIER).unwrap();
    model.model_id = [0xa7; 32];
    let payload = model.encode().unwrap();

    let mut tip = config.genesis.hash;
    for n in 1..=8u64 {
        tip = mine(n, tip, 1 + (n % 2) as u8, vec![]).await;
    }
    let utxos = tc.get_virtual_utxos(None, 1_000, false);
    let theirs = publish(&utxos, 2, payload.clone());
    assert!(admitted(&theirs).unwrap_err().to_string().contains("without effect"));
    let mut taken = model.clone();
    taken.model_id = POM_TIERS_H19[3].model_id;
    assert!(admitted(&publish(&utxos, 1, taken.encode().unwrap())).unwrap_err().to_string().contains("without effect"));
    let ours = publish(&utxos, 1, payload.clone());
    admitted(&ours).expect("the address publishes");

    let fork = tip;
    let carrier = mine(20, fork, 1, vec![theirs, ours]).await;
    assert_eq!(vp.live_models.get(), None);
    let accepting = mine(21, carrier, 1, vec![]).await;
    let accepted = vp.headers_store.get_daa_score(accepting).unwrap();
    let schedule = vp.live_models.get().expect("accepted");
    assert_eq!(schedule.entries().iter().map(|(from, m)| (*from, m.encode().unwrap())).collect::<Vec<_>>(), vec![(accepted + NOTICE, payload)]);
    assert_eq!(vp.reward_grids_store.get(accepting).unwrap().models, schedule.hash());
    assert_eq!(vp.lineup_at(accepted + NOTICE - 1), Lineup::H19);
    assert_eq!(vp.lineup_at(accepted + NOTICE).tiers()[TIER as usize].model_id, [0xa7; 32]);
    assert_eq!(tc.published_models(), Some(schedule));
    let mut tip = accepting;
    for n in 22..=32u64 {
        tip = mine(n, tip, 1, vec![]).await;
    }
    assert!(vp.headers_store.get_daa_score(tip).unwrap() > accepted + NOTICE);
    assert_eq!(vp.live_models.get(), Some(schedule));

    // A restarted node reads it back; a heavier branch that never saw it drops it.
    vp.live_models.set(None);
    vp.load_models_at_sink();
    assert_eq!(vp.live_models.get(), Some(schedule));
    let mut side = fork;
    for n in 200..=220u64 {
        let block = tc.build_utxo_valid_block_with_parents(n.into(), vec![side], MinerData::new(spk(2), keryx_inference::gen_opoi_extra_data(0)), vec![]);
        tc.validate_and_insert_block(block.to_immutable()).virtual_state_task.await.unwrap();
        side = n.into();
    }
    assert_eq!(tc.get_sink(), side);
    assert_eq!(vp.live_models.get(), None);
    tc.shutdown(handles);
    keryx_consensus_core::pom::set_published_models(None);
}

/// The snapshot of a pruning sample brings the reward grids to a node that never saw the
/// publications, and a snapshot without them is refused.
#[tokio::test]
async fn the_reward_grids_come_with_the_snapshot() {
    use crate::model::stores::reward_grids::RewardGridsStoreReader;
    use keryx_consensus_core::collateral::ServiceLedgerSnapshot;
    use keryx_consensus_core::reward_grid::{HOLDER_GRID_INITIAL, Publication, RewardGridParams, RewardGrids, TIER_GRID_INITIAL};
    use keryx_database::prelude::ConnBuilder;

    let mut params = h19_params_at(1_000);
    params.ignition_activation = ForkActivation::always();
    params.blockrate.finality_depth = 10;
    let config = ConfigBuilder::new(params).skip_proof_of_work().build();
    let (db_lifetime, db) = keryx_database::create_temp_db!(ConnBuilder::default().with_files_limit(10));
    let (dummy_sender, _receiver) = async_channel::unbounded();
    let tc = TestConsensus::with_db(db.clone(), &config, dummy_sender);
    std::mem::forget(db_lifetime);
    let handles = tc.init();
    let vp = tc.virtual_processor().clone();
    let block = |n: u64| Hash::from(9_000_000 + n);
    let notices = RewardGridParams { key: Default::default(), tier_notice: 1, holder_notice: 1_000_000, model_notice: 0, model_lock: 0 };
    let mut published = RewardGrids::default();
    let mut tiers = TIER_GRID_INITIAL;
    tiers.0[5] = 17_500;
    published.record(900, &notices, Publication::Tiers(tiers));
    published.record(900, &notices, Publication::Holder(HOLDER_GRID_INITIAL));
    let mut parent = config.genesis.hash;
    for n in 1..=45u64 {
        assert_eq!(tc.add_utxo_valid_block_with_parents(block(n), vec![parent], vec![]).await.unwrap(), BlockStatus::StatusUTXOValid);
        if n == 2 {
            vp.reward_grids_store.set(block(n), published).unwrap();
        }
        parent = block(n);
    }
    let samples: Vec<Hash> = (3..=45u64).map(block).filter(|h| vp.is_pruning_sample_block(*h)).collect();
    assert!(samples.len() >= 3);
    for sample in samples {
        let bytes = vp.service_ledger_snapshot_store.get(sample).unwrap().expect("a sample carries its snapshot");
        let snapshot = ServiceLedgerSnapshot::from_bytes(&bytes).unwrap();
        let mut grids = snapshot.reward_grids.unwrap();
        assert!(grids.minted.take().is_some());
        assert_eq!(grids, published);
        let mut batch = rocksdb::WriteBatch::default();
        vp.reward_grids_store.delete_batch(&mut batch, sample).unwrap();
        db.write(batch).unwrap();
        let mut without = snapshot.clone();
        without.reward_grids = None;
        assert!(vp.install_service_ledger_snapshot(sample, without.to_bytes(), without).is_err());
        assert!(vp.reward_grids_store.get(sample).is_err());
        let carried = snapshot.reward_grids;
        vp.install_service_ledger_snapshot(sample, bytes, snapshot).unwrap();
        assert_eq!(vp.reward_grids_store.get(sample).ok(), carried);
    }
    tc.shutdown(handles);
}

/// Gold-standard prefix-sum production index E2E: maintained in lockstep through the real
/// `commit_virtual_state` path, its windowed value at the sink (Case A of
/// `windowed_production_for_block`) accumulates one base miner cut per in-window selected-chain block
/// attributed to that block's producer, drops producers that age out of the last `ratio_reward_window`
/// blocks, and chains cumulatively for a producer that appears more than once inside the window.
#[tokio::test]
async fn windowed_production_prefix_accumulates_per_producer_and_slides() {
    use crate::model::stores::headers::HeaderStoreReader;
    use crate::model::stores::selected_chain::SelectedChainStoreReader;
    use crate::model::stores::windowed_production_prefix::WindowedProductionPrefixStoreReader;

    // Tiny window so a short chain exercises both the slide (aged-out producers drop to zero) and
    // cumulative chaining. Index maintenance is ungated (runs from genesis), so no ratio activation
    // is needed to populate the production index.
    let mut params = MAINNET_PARAMS;
    params.ratio_reward_window = 3;
    let w = params.ratio_reward_window;
    let config = ConfigBuilder::new(params).skip_proof_of_work().build();
    let mut ctx = TestContext::new(TestConsensus::new(&config));

    // 7-block single chain (chain indices 1..=7). The same producer mines blocks 6 and 7 (0-indexed
    // i=5,6 ⇒ chain indices 6,7), both inside the last-3 window ⇒ its windowed production must be two
    // base cuts (cumulative chaining within one SPK).
    let repeat = new_miner_data();
    let mut producers: Vec<ScriptPublicKey> = Vec::new();
    for i in 0..7 {
        let md = if i == 5 || i == 6 { repeat.clone() } else { new_miner_data() };
        producers.push(md.script_public_key.clone());
        ctx.miner_data = md;
        ctx.build_block_template_row(0..1).validate_and_insert_row().await;
    }

    let vp = ctx.consensus.virtual_processor().clone();
    let sink = ctx.consensus.get_sink();
    let tip_idx = vp.selected_chain_store.read().get_tip().unwrap().0;
    let one_cut = {
        let sink_daa = ctx.consensus.headers_store().get_daa_score(sink).unwrap();
        vp.coinbase_manager.base_miner_cut(sink_daa)
    };
    assert!(one_cut > 0, "an in-window producer must have a non-zero base cut");

    // Windowed production at the sink, asserting the Case-A block query and the direct prefix query agree.
    let windowed = |spk: &ScriptPublicKey| {
        let via_block = vp.windowed_production_for_block(spk, sink, w);
        let direct = vp.windowed_production_prefix_store.windowed(spk, tip_idx, w).unwrap();
        assert_eq!(via_block, direct, "Case-A block query must match the direct windowed query");
        via_block
    };

    // Window = last 3 selected-chain blocks (chain indices 5,6,7 ⇒ producers i=4,5,6). Producers i=0..3
    // aged out ⇒ dropped to zero; i=4 contributes one cut; the repeat (i=5,6) chains to two cuts.
    for (i, p) in producers.iter().enumerate().take(4) {
        assert_eq!(windowed(p), 0, "producer {i} aged out of the window ⇒ entry dropped");
    }
    assert_eq!(windowed(&producers[4]), one_cut, "a single in-window block contributes exactly one base cut");
    assert_eq!(
        windowed(&repeat.script_public_key),
        2 * one_cut,
        "a producer of two in-window blocks must show two base cuts (cumulative chaining)"
    );
}

/// H3 era of the production index: per-blue accounting + daa-sized window. On a single chain each
/// chain block's sole mergeset blue is its selected parent, so index `i` credits the producer of
/// block `i−1` — payment-mirror semantics: a producer is credited when its block is MERGED, so the
/// sink's own producer is not yet in the window. The window bottom is found by daa (fixed
/// real-time duration) instead of a chain-block count.
///
/// `pom_level_activation` is `new(1)` (not `always()`): the same activation drives the global
/// header-hashing switch (`init_pom_level_activation`), and genesis (daa 0) must keep its pinned
/// legacy hash. Every non-genesis block of this consensus hashes with the (zero) `pom_final_state`
/// committed — internally consistent, and `skip_proof_of_work` bypasses the PoM checks.
#[tokio::test]
async fn windowed_production_prefix_h3_per_blue_daa_window() {
    use crate::model::stores::headers::HeaderStoreReader;
    use keryx_consensus_core::config::params::ForkActivation;

    let mut params = MAINNET_PARAMS;
    params.pom_level_activation = ForkActivation::new(1);
    params.ratio_reward_window_daa = 3;
    // Legacy window deliberately different so a wrong era pick is caught by the assertions below.
    params.ratio_reward_window = 5;
    let legacy_w = params.ratio_reward_window;
    let config = ConfigBuilder::new(params).skip_proof_of_work().build();
    let mut ctx = TestContext::new(TestConsensus::new(&config));

    // 7-block single chain (chain indices 1..=7, daa_score == chain index). The same producer
    // mines blocks at indices 6 and 7 (0-indexed i=5,6).
    let repeat = new_miner_data();
    let mut producers: Vec<ScriptPublicKey> = Vec::new();
    for i in 0..7 {
        let md = if i == 5 || i == 6 { repeat.clone() } else { new_miner_data() };
        producers.push(md.script_public_key.clone());
        ctx.miner_data = md;
        ctx.build_block_template_row(0..1).validate_and_insert_row().await;
    }

    let vp = ctx.consensus.virtual_processor().clone();
    let sink = ctx.consensus.get_sink();
    let sink_daa = ctx.consensus.headers_store().get_daa_score(sink).unwrap();
    // Single chain: daa_score = chain index − 1 (genesis daa 0, block 1 daa 0, block i daa i−1).
    assert_eq!(sink_daa, 6, "single chain ⇒ daa_score = chain index − 1");
    let one_cut = vp.coinbase_manager.base_miner_cut(sink_daa);

    let windowed = |spk: &ScriptPublicKey| vp.windowed_production_for_block(spk, sink, legacy_w);

    // daa window = (6−3, 6] in daa units ⇒ chain indices 5,6,7 (daa 4,5,6), crediting the MERGED
    // blues = the producers of blocks 4,5,6 (0-indexed producers[3], producers[4], producers[5]).
    for (i, p) in producers.iter().enumerate().take(3) {
        assert_eq!(windowed(p), 0, "producer {i} merged below the daa window ⇒ zero");
    }
    assert_eq!(windowed(&producers[3]), one_cut, "block 4's producer is credited at merge index 5");
    assert_eq!(windowed(&producers[4]), one_cut, "block 5's producer is credited at merge index 6");
    // The repeat producer mined blocks 6 and 7, but only block 6 has been MERGED (at index 7);
    // block 7 is the sink itself — its production is credited when a child merges it, exactly like
    // its coinbase payment. Payment-mirror semantics: one cut, not two.
    assert_eq!(windowed(&repeat.script_public_key), one_cut, "the sink's own production is not yet merged ⇒ one cut");
}

/// Fastsync production-window trust (Option A): `trust_coinbase()` must relax ratio-reward coinbase
/// verification for exactly the `ratio_reward_window` selected-chain blocks following a pruning-point
/// UTXO import (the only window during which a fast-synced node's freshly-cleared windowed-production
/// prefix index cannot yet match a from-genesis node's), then self-expire. A node that has never
/// imported a snapshot must never see this relaxation.
///
/// The import is simulated at genesis (mirrors the `set_initial_utxo_set` / integration-test pattern
/// for `import_pruning_point_utxo_set`: an empty multiset trivially matches genesis's own UTXO
/// commitment). `import_pruning_point_utxo_set` recomputes virtual with the imported pruning point as
/// its sole parent, so this must happen *before* any blocks are built on top of genesis — doing it
/// after would silently discard that chain progress from virtual's perspective. Real fast sync never
/// hits that ordering hazard because the imported pruning point is always itself the current chain
/// tip; constructing a *non-genesis* pruning point with a correctly matching multiset needs the full
/// integration-test machinery (see `ratio_reward_balance_index_reconstruction_matches_incremental` /
/// `testing/integration/src/consensus_integration_tests.rs`), which is out of scope for this
/// unit-level test of `trust_coinbase()`'s windowing arithmetic.
#[tokio::test]
async fn fastsync_catchup_window_trusts_then_expires() {
    use crate::model::stores::selected_chain::SelectedChainStoreReader;
    use keryx_consensus_core::api::ConsensusApi;
    use keryx_muhash::MuHash;

    // Tiny window (mirrors `windowed_production_prefix_accumulates_per_producer_and_slides`) so the test
    // exercises the full catch-up-then-expiry cycle in a handful of blocks instead of needing the
    // real mainnet/testnet `ratio_reward_window` (864_000 / 1_000).
    let mut params = MAINNET_PARAMS;
    params.ratio_reward_window = 3;
    let window = params.ratio_reward_window;
    let config = ConfigBuilder::new(params).skip_proof_of_work().build();
    let mut ctx = TestContext::new(TestConsensus::new(&config));
    let vp = ctx.consensus.virtual_processor().clone();

    // Never imported a snapshot ⇒ no catch-up gap to begin with, regardless of chain progress.
    assert_eq!(vp.production_index_seed_store.read().get_optional(), None, "fresh node must have no seed recorded");
    assert!(!vp.trust_coinbase(), "a from-genesis node must never get the fastsync relaxation");

    // Simulate a pruning-point UTXO import (fast sync) at genesis, before any blocks are built (see
    // doc comment above for why ordering matters here). The seeded index it records is the *current*
    // selected-chain tip at the moment of the call — genesis, i.e. index 0.
    let genesis_hash = ctx.consensus.params().genesis.hash;
    ctx.consensus.import_pruning_point_utxo_set(genesis_hash, MuHash::new()).unwrap();

    let seeded_at = vp.production_index_seed_store.read().get_optional().expect("import must record a seed");
    assert_eq!(seeded_at, 0, "import happened at genesis ⇒ seeded index must be 0");
    assert!(vp.trust_coinbase(), "must be trusted immediately after import (0 blocks into the catch-up window)");

    // Still inside the window: ratio_reward_window - 1 more blocks keeps us under the threshold.
    for i in 0..(window - 1) {
        ctx.build_block_template_row(0..1).validate_and_insert_row().await;
        let tip_idx = vp.selected_chain_store.read().get_tip().unwrap().0;
        assert_eq!(tip_idx, i + 1, "single-chain row must advance the selected-chain tip by exactly one block");
        assert!(vp.trust_coinbase(), "must stay trusted while still inside the post-import catch-up window");
    }

    // One more block crosses the window boundary ⇒ the relaxation must self-expire.
    ctx.build_block_template_row(0..1).validate_and_insert_row().await;
    let tip_idx = vp.selected_chain_store.read().get_tip().unwrap().0;
    assert!(tip_idx - seeded_at >= window, "test setup sanity: must have crossed the window");
    assert!(!vp.trust_coinbase(), "must self-expire once a full ratio_reward_window of blocks has passed since import");
}

/// H13 gate: before its activation every node trusts the chain, whatever its own trust windows.
#[tokio::test]
async fn exact_verification_gate_trusts_every_node_before_activation() {
    use keryx_consensus_core::config::params::ForkActivation;

    let mut params = MAINNET_PARAMS;
    params.exact_verification_activation = ForkActivation::new(100);
    let config = ConfigBuilder::new(params).skip_proof_of_work().build();
    let tc = TestConsensus::new(&config);
    let handles = tc.init();
    let vp = tc.virtual_processor().clone();

    assert!(!vp.trust_coinbase(), "a from-genesis node has no trust window of its own");
    assert!(vp.trust_coinbase_at(99), "before the gate the chain is trusted");
    assert!(!vp.trust_coinbase_at(100), "from the gate the node verifies");

    tc.shutdown(handles);
}

/// Ratio-reward (Stage 2b) reconstruction-equality: the balance index maintained incrementally from
/// genesis (lockstep with the virtual UTXO set in `commit_virtual_state`) must equal, key-for-key,
/// the index a fast-synced node rebuilds at `import_pruning_point_utxo_set` by grouping the imported
/// UTXO snapshot per payout SPK. If the two diverge, a fast-synced node would compute a different
/// holder bracket than a from-genesis node for the same block → divergent expected coinbase → a
/// consensus split. This pins the property that makes flipping `ratio_reward_activation` safe.
#[tokio::test]
async fn ratio_reward_balance_index_reconstruction_matches_incremental() {
    use crate::model::stores::address_amount::AddressAmountStoreReader;
    use keryx_consensus_core::tx::ScriptPublicKey;
    use std::collections::HashMap;

    // Index maintenance is ungated (runs from genesis), so no ratio activation is needed.
    let config = ConfigBuilder::new(MAINNET_PARAMS).skip_proof_of_work().build();
    let mut ctx = TestContext::new(TestConsensus::new(&config));

    // A handful of width-1 blocks, each built by a distinct random producer SPK, so several payout
    // addresses accrue coinbase (plus the escrow and R&D outputs of every block → multiple SPK kinds).
    for _ in 0..8 {
        ctx.miner_data = new_miner_data();
        ctx.build_block_template_row(0..1).validate_and_insert_row().await;
    }

    let vp = ctx.consensus.virtual_processor().clone();

    // Reconstruction seed: exact mirror of `import_pruning_point_utxo_set` — group the current
    // virtual UTXO snapshot per SPK with `saturating_add`.
    let mut reconstructed: HashMap<ScriptPublicKey, u64> = HashMap::new();
    {
        let virtual_read = vp.virtual_stores.read();
        for item in virtual_read.utxo_set.iterator() {
            let (_, entry) = item.unwrap();
            let acc = reconstructed.entry(entry.script_public_key.clone()).or_default();
            *acc = acc.saturating_add(entry.amount);
        }
    }
    assert!(!reconstructed.is_empty(), "the chain must have produced spendable UTXOs to make this test meaningful");

    // Forward direction (focused message): every UTXO-derived balance is present and equal in the
    // incrementally maintained index.
    for (spk, amount) in &reconstructed {
        assert_eq!(
            vp.address_balance_store.get(spk).unwrap(),
            *amount,
            "incremental balance index disagrees with the UTXO-set reconstruction for an address",
        );
    }

    // Reverse direction: the incremental index holds no extra/stale entry absent from the
    // reconstruction. Full key-set + value equality is exactly the byte-for-byte property a
    // fast-synced node relies on.
    let incremental = vp.address_balance_store.collect();
    assert_eq!(incremental, reconstructed, "balance index and UTXO-set reconstruction must match exactly");
}

/// Adversarial harness for the coin-age write path: drives `sweep_maturation_queue` +
/// `apply_age_diff` directly — in the exact order and batching of `commit_virtual_state` —
/// through score advances, tip re-anchors (score drops) and interleaved spends/re-adds, and
/// after EVERY commit asserts the self-check invariant: the stored buckets must equal the
/// reclassification of the shadow UTXO set at the committed score. Any sequence that breaks
/// equality is a deterministic reproduction of the production coin-age drift (the network-wide
/// `coin-age self-check DIVERGENCE` events: b_mat/b_imm split off while the sum stays exact).
#[tokio::test]
async fn coin_age_maturation_choreography_adversarial() {
    use crate::model::stores::age_buckets::AgeBuckets;
    use keryx_consensus_core::tx::{TransactionOutpoint, UtxoEntry};
    use keryx_consensus_core::utxo::utxo_diff::UtxoDiff;
    use keryx_database::{create_temp_db, prelude::ConnBuilder};
    use rocksdb::WriteBatch;
    use std::collections::HashMap;

    const W: u64 = 864_000; // asserted against params below so a fork change fails loudly
    const B: u64 = 10 * W; // base score: far enough that `score - W` never saturates
    const DUE1: u64 = B + W; // maturity score of a coin anchored at B

    // One commit of a scenario: (virtual score, coins added as (id, spk byte, amount, effective_daa),
    // coin ids spent). Re-add = same id in adds after a spend; re-anchor = same id in adds AND spends.
    type CommitSpec = (u64, Vec<(u64, u8, u64, u64)>, Vec<u64>);

    fn spk_n(byte: u8) -> ScriptPublicKey {
        ScriptPublicKey::new(0, ScriptVec::from_slice(&[byte; 34]))
    }
    fn op(id: u64) -> TransactionOutpoint {
        TransactionOutpoint::new(Hash::from_u64_word(id), 0)
    }

    fn run(name: &str, commits: &[CommitSpec]) {
        let config = ConfigBuilder::new(MAINNET_PARAMS).skip_proof_of_work().build();
        let (_life, db) = create_temp_db!(ConnBuilder::default().with_files_limit(10));
        let (sender, _receiver) = async_channel::unbounded();
        let tc = TestConsensus::with_db(db.clone(), &config, sender);
        let vp = tc.virtual_processor().clone();
        assert_eq!(vp.coin_age_maturity_w, W, "test constants assume the mainnet maturity window");

        let mut shadow: HashMap<TransactionOutpoint, UtxoEntry> = HashMap::new();
        for (i, (score, adds, spends)) in commits.iter().enumerate() {
            let mut diff = UtxoDiff { add: Default::default(), remove: Default::default() };
            for id in spends {
                let e = shadow.remove(&op(*id)).expect("scenario spends a coin absent from the shadow set");
                diff.remove.insert(op(*id), e);
            }
            for (id, spk_byte, amount, eda) in adds {
                assert!(*eda <= *score, "scenario adds a coin anchored in the future");
                let e = UtxoEntry {
                    amount: *amount,
                    script_public_key: spk_n(*spk_byte),
                    block_daa_score: *eda,
                    is_coinbase: true,
                    effective_daa: *eda,
                    covenant_id: None,
                };
                diff.add.insert(op(*id), e.clone());
                shadow.insert(op(*id), e);
            }

            // Mirror of commit_virtual_state: sweep FIRST, then the diff, one batch, one write.
            let mut batch = WriteBatch::default();
            let needs_rebuild = vp.sweep_maturation_queue(&mut batch, *score, &diff);
            assert!(!needs_rebuild, "{name}: commit {i} dropped beyond the retention horizon — keep scenario drops shallow");
            vp.apply_age_diff(&mut batch, &diff, *score);
            db.write(batch).unwrap();

            // Self-check invariant at the committed score (the sweep pinned the watermark there).
            let bound = score.saturating_sub(W);
            let mut expected: HashMap<ScriptPublicKey, AgeBuckets> = HashMap::new();
            for e in shadow.values() {
                let b = expected.entry(e.script_public_key.clone()).or_default();
                if e.effective_daa <= bound {
                    b.b_mat += e.amount;
                } else {
                    b.b_imm += e.amount;
                    b.a_imm += e.amount as u128 * e.effective_daa as u128;
                }
            }
            expected.retain(|_, b| !b.is_empty());
            let stored = vp.age_buckets_store.collect();
            if stored != expected {
                // Deterministic repro: dump the exact commit sequence that led here so the
                // failing path can be minimized by hand.
                eprintln!("=== {name}: FAILING SEQUENCE (commits 0..={i}) ===");
                for (j, (s, a, r)) in commits.iter().enumerate().take(i + 1) {
                    eprintln!("  commit {j}: score={s} adds={a:?} spends={r:?}");
                }
                assert_eq!(
                    stored, expected,
                    "{name}: coin-age buckets diverged from the UTXO reclassification after commit {i} (score {score})"
                );
            }
        }
    }

    // S1 — baseline: deposit, ride to maturity, promote exactly at the due boundary.
    run(
        "s1_baseline_promotion",
        &[(B, vec![(1, 0xA1, 1_000, B)], vec![]), (DUE1 - 1, vec![], vec![]), (DUE1, vec![], vec![]), (DUE1 + 500, vec![], vec![])],
    );

    // S2 — pure tip oscillation: promote, re-anchor below the due (demote), re-advance (re-promote).
    run(
        "s2_demote_repromote",
        &[
            (B, vec![(1, 0xA1, 1_000, B)], vec![]),
            (DUE1 + 100, vec![], vec![]),
            (DUE1 - 50, vec![], vec![]),
            (DUE1 + 200, vec![], vec![]),
        ],
    );

    // S3 — score drop with the matured coin spent in the SAME commit (demote + immature remove).
    run(
        "s3_drop_with_inflight_spend",
        &[(B, vec![(1, 0xA1, 1_000, B)], vec![]), (DUE1 + 100, vec![], vec![]), (DUE1 - 50, vec![], vec![1])],
    );

    // S4 — spent after maturing, then a reorg restores the coin below its due (the skip-rule case),
    // then maturity again.
    run(
        "s4_spent_after_maturing_reorg_restore",
        &[
            (B, vec![(1, 0xA1, 1_000, B)], vec![]),
            (DUE1 + 100, vec![], vec![]),
            (DUE1 + 200, vec![], vec![1]),
            (DUE1 - 50, vec![(1, 0xA1, 1_000, B)], vec![]),
            (DUE1 + 300, vec![], vec![]),
        ],
    );

    // S5 — re-anchor during a drop: same outpoint removed (old anchor) AND re-added (new anchor)
    // in the demotion commit, then maturity at the NEW due.
    run(
        "s5_reanchor_same_outpoint_in_drop",
        &[
            (B, vec![(1, 0xA1, 1_000, B)], vec![]),
            (DUE1 + 100, vec![], vec![]),
            (DUE1 - 50, vec![(1, 0xA1, 1_000, DUE1 - 60)], vec![1]),
            (DUE1 - 60 + W + 10, vec![], vec![]),
        ],
    );

    // S6 — due and spent in the same commit: the sweep must promote first, the diff then removes
    // on the mature side (the ordering contract stated on `sweep_maturation_queue`).
    run("s6_due_and_spend_same_commit", &[(B, vec![(1, 0xA1, 1_000, B)], vec![]), (DUE1, vec![], vec![1])]);

    // S7 — several SPKs with staggered dues, a drop across a subset of them with an in-flight
    // spend, a fresh deposit while re-advancing.
    run(
        "s7_multi_spk_interleaved_oscillation",
        &[
            (
                B + 90,
                vec![(1, 0xA1, 500, B), (2, 0xA1, 600, B + 40), (3, 0xB2, 700, B + 20), (4, 0xB2, 800, B + 70), (5, 0xC3, 900, B + 90)],
                vec![],
            ),
            (B + W + 50, vec![], vec![]),
            (B + W + 30, vec![], vec![2]),
            (B + W + 60, vec![(6, 0xA1, 700, B + W + 55)], vec![]),
            (B + W + 100, vec![], vec![]),
        ],
    );

    // S8 — oscillation hammer: a due-dense cluster (20 coins, 10 DAA apart, 2 SPKs), then a dozen
    // advance/drop cycles walking through the cluster, each drop carrying a spend and a deposit —
    // the closest static approximation of a busy pool under routine tip re-anchors.
    let mut s8: Vec<CommitSpec> = Vec::new();
    let mut cluster: Vec<(u64, u8, u64, u64)> = Vec::new();
    for i in 0..20u64 {
        cluster.push((100 + i, if i % 2 == 0 { 0xE1 } else { 0xE2 }, 500 + i, B + 10 * i));
    }
    s8.push((B + 200, cluster, vec![]));
    let mut alive: Vec<u64> = (100..120).collect();
    for (next_id, k) in (200u64..).zip(0..12u64) {
        let hi = B + W + 15 * k + 20;
        let lo = B + W + 15 * k + 5;
        s8.push((hi, vec![], vec![]));
        let victim = alive.remove((k as usize * 7) % alive.len());
        s8.push((lo, vec![(next_id, 0xE1, 333 + k, lo - 3)], vec![victim]));
        alive.push(next_id);
    }
    s8.push((B + W + 400, vec![], vec![]));
    run("s8_oscillation_hammer", &s8);

    // S9 — deterministic fuzz walk: thousands of commits mixing score oscillations, fresh and
    // INHERITED anchors (effective_daa far in the past, including exactly at the `score − W`
    // boundary — the consolidation-keeps-age path the static scenarios above cannot reach),
    // spends of barely-mature coins during drops, and same-outpoint re-anchors. The sequence is
    // fully determined by SEED — a failure prints the commit index, so the exact minimal replay
    // can be reconstructed by truncating the generated script.
    for seed in 1u64..=8 {
    let mut rng = 0x5EED_C014_A6E0_0000 + seed;
    let mut next = move || {
        // SplitMix64: deterministic, dependency-free.
        rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut s9: Vec<CommitSpec> = Vec::new();
    let mut score = B + W; // start beyond one full window so inherited anchors can be mature
    let mut floor = score; // never drop below the highest rebuild-free depth we allow
    let mut alive: Vec<u64> = Vec::new();
    let mut next_id = 1_000u64;
    for _ in 0..1_500 {
        // Score walk: mostly forward, ~1/4 shallow re-anchors (bounded well under retention).
        if next() % 4 == 0 && score > floor + 2 {
            let max_drop = (score - floor).min(400);
            score -= 1 + next() % max_drop;
        } else {
            score += 1 + next() % 300;
            if score > floor + 5_000 {
                floor = score - 5_000;
            }
        }
        let mut adds: Vec<(u64, u8, u64, u64)> = Vec::new();
        let mut spends: Vec<u64> = Vec::new();
        // 0..=2 spends of random alive coins.
        for _ in 0..next() % 3 {
            if !alive.is_empty() {
                let idx = (next() % alive.len() as u64) as usize;
                spends.push(alive.swap_remove(idx));
            }
        }
        // ~1/10 commits re-anchor an alive coin: same outpoint spent AND re-added, new anchor.
        // Selected BEFORE the fresh deposits below, so a coin added this very commit can never be
        // picked (the runner folds spends before adds).
        if next() % 10 == 0 && !alive.is_empty() {
            let idx = (next() % alive.len() as u64) as usize;
            let id = alive[idx];
            spends.push(id);
            let eda = score.saturating_sub(next() % (W + 100));
            adds.push((id, 0xD0 + (next() % 12) as u8, 100 + next() % 900, eda.min(score)));
        }
        // 0..=2 deposits over a 12-SPK pool, anchors mixing fresh / inherited / boundary-exact.
        for _ in 0..next() % 3 {
            let spk_byte = 0xD0 + (next() % 12) as u8;
            let eda = match next() % 4 {
                0 => score - next() % 50,                        // fresh (immature)
                1 => score.saturating_sub(W + next() % 300),     // inherited, already mature
                2 => score.saturating_sub(W) + next() % 11,      // exactly around the split bound
                _ => score.saturating_sub(next() % (W + 200)),   // anywhere in (and past) the window
            };
            adds.push((next_id, spk_byte, 100 + next() % 900, eda.min(score)));
            alive.push(next_id);
            next_id += 1;
        }
        s9.push((score, adds, spends));
    }
    run(&format!("s9_fuzz_walk_seed_{seed}"), &s9);
    }

    // S10 — the POOLARIS / izzback hypothesis: a tx re-accepted by a different chain block during
    // a shallow reorg yields the SAME outpoint in diff.add AND diff.remove with the SAME inherited
    // effective_daa (block_daa_score differs, so the pair survives diff algebra). apply_age_diff's
    // add loop inserts the maturation-queue entry, then its remove loop deletes the SAME key in the
    // same batch — the coin survives in the UTXO set, the buckets stay net-consistent (silent), but
    // the queue entry is gone: when the due passes, the promotion never fires. Expected failure at
    // the LAST commit (b_imm keeps the coin the reclassification calls mature) until the loop order
    // is fixed (removes before adds).
    run(
        "s10_readd_same_anchor_kills_queue_entry",
        &[
            (B, vec![(1, 0xA1, 1_000, B)], vec![]),
            // Shallow re-anchor: same outpoint spent AND re-added with the SAME effective_daa
            // (the runner rebuilds the entry from the add tuple — block_daa_score differing in
            // production is what lets this pair reach apply_age_diff; the queue key only depends
            // on (effective_daa + W, outpoint), which is what collides).
            (B + 50, vec![(1, 0xA1, 1_000, B)], vec![1]),
            (DUE1 - 10, vec![], vec![]),
            (DUE1 + 100, vec![], vec![]),
        ],
    );
}

// ── Reward-window floor under a pruned selected-chain index ───────────────────

/// A consensus whose selected-chain index no longer reaches the header pruning points of the
/// blocks under (re)validation: the DAG is 8 blocks wide (daa outruns the chain index, the shape
/// of every freshly initialized store), and the index is pruned below chain index 5 with the
/// pruning point moved there — what a node that pruned ahead of a restart catch-up holds.
async fn pruned_floor_fixture() -> (TestConsensus, std::sync::Arc<keryx_database::prelude::DB>, Vec<JoinHandle<()>>) {
    use crate::model::stores::pruning::PruningStore;
    use crate::model::stores::selected_chain::{SelectedChainStore, SelectedChainStoreReader};
    use keryx_consensus_core::config::params::ForkActivation;
    use keryx_database::prelude::{ConnBuilder, DirectDbWriter};

    let config = ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| {
            p.pom_level_activation = ForkActivation::always();
            p.service_ledger_activation = ForkActivation::always();
            p.ratio_reward_window_daa = 200;
        })
        .build();
    let (db_lifetime, db) = keryx_database::create_temp_db!(ConnBuilder::default().with_files_limit(10));
    let (dummy_sender, _receiver) = async_channel::unbounded();
    let tc = TestConsensus::with_db(db.clone(), &config, dummy_sender);
    // Leak the tempdir guard: its drop asserts zero DB refs, which the should_panic
    // test can never guarantee mid-unwind.
    std::mem::forget(db_lifetime);
    let handles = tc.init();

    let mut prev_row = vec![config.genesis.hash];
    let mut next: u64 = 1;
    for _level in 0..40 {
        let mut row = Vec::with_capacity(8);
        for _ in 0..8 {
            let hash: Hash = next.into();
            next += 1;
            tc.add_utxo_valid_block_with_parents(hash, prev_row.clone(), vec![]).await.unwrap();
            row.push(hash);
        }
        prev_row = row;
    }

    let vp = tc.virtual_processor().clone();
    let pp_hash = {
        let mut sc = vp.selected_chain_store.write();
        let pp_hash = sc.get_by_index(5).unwrap();
        sc.prune_below_point(DirectDbWriter::new(&db), pp_hash).unwrap();
        pp_hash
    };
    vp.pruning_point_store.write().set(pp_hash, 5).unwrap();

    {
        let sc = vp.selected_chain_store.read();
        assert!(sc.get_by_index(0).is_err(), "the index the unclamped search would probe must be gone");
        assert!(sc.get_by_hash(config.genesis.hash).is_err(), "the header pruning point must be unresolvable");
        let (tip_idx, _) = sc.get_tip().unwrap();
        assert!(tip_idx < 200, "the chain index must sit inside the daa window for the floor to matter");
    }
    (tc, db, handles)
}

#[tokio::test]
async fn reward_window_floor_survives_a_pruned_header_pruning_point() {
    use crate::model::stores::headers::HeaderStoreReader;
    use crate::model::stores::selected_chain::SelectedChainStoreReader;
    use crate::pipeline::virtual_processor::utxo_validation::ProductionWindowCtx;

    let (tc, _db, _handles) = pruned_floor_fixture().await;
    let vp = tc.virtual_processor().clone();

    let sc = vp.selected_chain_store.read();
    let (tip_idx, tip) = sc.get_tip().unwrap();
    let tip_header = vp.headers_store.get_header(tip).unwrap();
    let daa_bound = tip_header.daa_score - 200;

    // The reference bottom, walked linearly over the retained index.
    let mut expected = 5;
    for i in 5..=tip_idx {
        if vp.headers_store.get_daa_score(sc.get_by_index(i).unwrap()).unwrap() <= daa_bound {
            expected = i;
        } else {
            break;
        }
    }
    drop(sc);

    match vp.production_window_ctx(tip, 0) {
        ProductionWindowCtx::OnChain { m_idx, bottom } => {
            assert_eq!(m_idx, tip_idx);
            assert_eq!(bottom, expected);
        }
        _ => panic!("the committed tip must resolve as an on-chain window"),
    }
}

#[tokio::test]
#[should_panic(expected = "pruned horizon")]
async fn reward_window_below_the_pruned_horizon_fails_loud() {
    use crate::model::stores::selected_chain::SelectedChainStoreReader;

    let (tc, _db, _handles) = pruned_floor_fixture().await;
    let vp = tc.virtual_processor().clone();

    // An early chain block: its whole daa window sits below the pruned horizon, so no local
    // computation can match what the network computed for it.
    let early = vp.selected_chain_store.read().get_by_index(6).unwrap();
    let _ = vp.production_window_ctx(early, 0);
}

/// A pruning sample on a node whose selected-chain index is pruned below the daa window still
/// builds its production snapshot from the retained floor; a sample whose whole window sits
/// below retention yields no snapshot instead of probing pruned indices.
#[tokio::test]
async fn production_snapshot_survives_a_pruned_chain_index_floor() {
    use crate::model::stores::headers::HeaderStoreReader;
    use crate::model::stores::pruning::PruningStoreReader;
    use crate::model::stores::selected_chain::SelectedChainStoreReader;

    let (tc, _db, _handles) = pruned_floor_fixture().await;
    let vp = tc.virtual_processor().clone();
    let own_pp = vp.pruning_point_store.read().pruning_point().unwrap();

    let sc = vp.selected_chain_store.read();
    let (tip_idx, tip) = sc.get_tip().unwrap();
    let tip_daa = vp.headers_store.get_daa_score(tip).unwrap();
    let daa_bound = tip_daa - 200;
    let mut expected = 5;
    for i in 5..=tip_idx {
        if vp.headers_store.get_daa_score(sc.get_by_index(i).unwrap()).unwrap() <= daa_bound {
            expected = i;
        } else {
            break;
        }
    }

    let snap = vp.build_production_snapshot(&*sc, tip, tip_idx, tip_daa, own_pp).expect("the tip sample must build its snapshot");
    assert_eq!(snap.sample_index, tip_idx);
    assert_eq!(snap.bottom_index, expected);

    let early = sc.get_by_index(6).unwrap();
    let early_daa = vp.headers_store.get_daa_score(early).unwrap();
    assert!(vp.build_production_snapshot(&*sc, early, 6, early_daa, own_pp).is_none());
}

#[tokio::test]
async fn cohort_window_survives_a_pruned_header_pruning_point() {
    let (tc, _db, _handles) = pruned_floor_fixture().await;
    let vp = tc.virtual_processor().clone();
    let tip = {
        use crate::model::stores::selected_chain::SelectedChainStoreReader;
        vp.selected_chain_store.read().get_tip().unwrap().1
    };
    // No tier blocks were mined, so the set is empty — the point is that the window search
    // must not probe below retention on the way there.
    assert!(vp.service_eligible_miners_windowed(tip, 0, 100).is_empty());
}

/// A cohort window that reaches below the pruned horizon arms empty instead of panicking:
/// the fold crosses this band on every fresh IBD / restart catch-up, and the events such an
/// audit could yield are already carried by the service-state transfer.
#[tokio::test]
async fn cohort_window_below_the_pruned_horizon_arms_empty() {
    use crate::model::stores::selected_chain::SelectedChainStoreReader;

    let (tc, _db, _handles) = pruned_floor_fixture().await;
    let vp = tc.virtual_processor().clone();
    let early = vp.selected_chain_store.read().get_by_index(6).unwrap();
    assert!(vp.service_eligible_miners_windowed(early, 0, 100).is_empty());
}

#[tokio::test]
async fn reward_mint_window_is_the_same_off_the_committed_chain() {
    use crate::model::stores::headers::HeaderStoreReader;
    use crate::model::stores::selected_chain::SelectedChainStoreReader;
    use keryx_consensus_core::config::params::ForkActivation;
    use keryx_consensus_core::tx::ScriptPublicKey;

    let config = ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| {
            p.reward_routing_activation = ForkActivation::new(0);
            p.finality_depth = 5;
        })
        .build();
    let mut ctx = TestContext::new(TestConsensus::new(&config));
    let mut chain = Vec::new();
    for _ in 0..20 {
        ctx.build_block_template_row(0..1).validate_and_insert_row().await;
        chain.push(*ctx.current_tips.iter().next().unwrap());
    }
    let fork = chain[9];
    let on_chain = chain[10];

    // A side block on `fork`: it never joins the committed selected chain, which stays on `chain`.
    ctx.simulated_time += ctx.consensus.params().target_time_per_block();
    let side = ctx.build_block_with_parents(vec![fork], 7, ctx.simulated_time);
    let side_hash = side.header.hash;
    ctx.validate_and_insert_block(side.to_immutable()).await;

    let vp = ctx.consensus.virtual_processor().clone();
    assert!(vp.selected_chain_store.read().get_by_hash(side_hash).is_err());
    let side_daa = vp.headers_store.get_daa_score(side_hash).unwrap();
    assert_eq!(side_daa, vp.headers_store.get_daa_score(on_chain).unwrap());
    let f = vp.finality_depth;
    assert!(side_daa > vp.headers_store.get_daa_score(fork).unwrap() && side_daa > f);

    // A finalized win whose event daa sits in the window `(fork.daa - f, side.daa - f]`.
    let spk = ScriptPublicKey::from_vec(0, vec![0x20; 34]);
    vp.service_reward_recent.write().entry(side_daa - f).or_default().push(([9u8; 32], 123_456, Some(spk.clone())));

    let off_chain = vp.service_reward_mints_for(side_hash, None);
    assert_eq!(off_chain, (vec![(spk.clone(), 123_456)], None));
    assert_eq!(vp.service_reward_mints_for(on_chain, None), off_chain);

    // The wins over the limit of a block are minted by the next ones, each once.
    use keryx_consensus_core::{collateral::MAX_REWARD_MINTS_PER_BLOCK, reward_grid::RewardGrids};
    let n = MAX_REWARD_MINTS_PER_BLOCK as u64 * 2 + 10;
    let wins = (1..n).map(|i| {
        let mut request = [0u8; 32];
        request[..8].copy_from_slice(&i.to_be_bytes());
        (request, i, Some(spk.clone()))
    });
    vp.service_reward_recent.write().get_mut(&(side_daa - f)).unwrap().extend(wins);
    assert_eq!(vp.service_reward_mints_for(on_chain, None).0.len(), MAX_REWARD_MINTS_PER_BLOCK);
    let (mut grids, mut paid) = (RewardGrids::default(), Vec::new());
    for block in &chain[10..16] {
        let (mints, minted) = vp.service_reward_mints_for(*block, Some(&grids));
        assert!(mints.len() <= MAX_REWARD_MINTS_PER_BLOCK && minted > grids.minted);
        grids.minted = minted;
        paid.extend(mints.into_iter().map(|(_, amount)| amount));
    }
    assert_eq!(paid, (1..n).chain([123_456]).collect::<Vec<_>>());
}

#[tokio::test]
async fn inference_rewards_are_read_by_request() {
    use crate::model::stores::service_reward::RewardKey;
    use keryx_consensus_core::{api::ConsensusApi, collateral::RewardEntry, tx::ScriptPublicKey};

    let config = ConfigBuilder::new(MAINNET_PARAMS).skip_proof_of_work().build();
    let ctx = TestContext::new(TestConsensus::new(&config));
    let entry = |winner: u8, spk| RewardEntry { winner: Hash::from_bytes([winner; 32]), amount: 1_000_000, daa: 42, spk };
    let paid = entry(1, Some(ScriptPublicKey::from_vec(0, vec![0x20; 34])));
    let burned = entry(2, None);
    let store = ctx.consensus.virtual_processor().service_reward_store.clone();
    store.set(RewardKey([8; 32]), paid.clone()).unwrap();
    store.set(RewardKey([9; 32]), burned.clone()).unwrap();

    let rewards = ctx.consensus.inference_rewards(&[[9; 32], [7; 32], [8; 32]]);
    assert_eq!(rewards, vec![([9; 32], burned), ([8; 32], paid)]);
    assert!(ctx.consensus.inference_rewards(&[]).is_empty());
}

/// Inside the post-import catch-up window the node trusts the coinbase: a window floor below
/// retention clamps at the pruning point instead of panicking (the debug dump path), while the
/// template path anchors its window at the node's own pruning point, which the selected-chain
/// index always retains — so the clamp is never consulted there.
#[tokio::test]
async fn trusted_node_clamps_the_window_floor_and_the_template_never_needs_it() {
    use crate::model::stores::headers::HeaderStoreReader;
    use crate::model::stores::production_seed::ProductionIndexSeedStore;
    use crate::model::stores::pruning::PruningStoreReader;
    use crate::model::stores::selected_chain::SelectedChainStoreReader;
    use crate::pipeline::virtual_processor::utxo_validation::ProductionWindowCtx;
    use rocksdb::WriteBatch;

    let (tc, db, _handles) = pruned_floor_fixture().await;
    let vp = tc.virtual_processor().clone();
    assert!(!vp.trust_coinbase(), "the fixture must start outside every trust window");

    // Seed the production index at the tip: fewer than a window of chain blocks since import.
    let (tip_idx, tip) = vp.selected_chain_store.read().get_tip().unwrap();
    let mut batch = WriteBatch::default();
    vp.production_index_seed_store.write().set_batch(&mut batch, tip_idx).unwrap();
    db.write(batch).unwrap();
    assert!(vp.trust_coinbase());

    // The window below the pruned horizon now clamps at the pruning point instead of panicking.
    let pp = vp.pruning_point_store.read().pruning_point().unwrap();
    let pp_idx = vp.selected_chain_store.read().get_by_hash(pp).unwrap();
    let early = vp.selected_chain_store.read().get_by_index(6).unwrap();
    match vp.production_window_ctx(early, 0) {
        ProductionWindowCtx::OnChain { bottom, .. } => assert_eq!(bottom, pp_idx),
        _ => panic!("a committed chain block must resolve as an on-chain window"),
    }

    // The template's window is anchored at the node's own pruning point, always retained: the
    // fallible floor resolves for any daa bound, so the clamp above is never reached there.
    let sc = vp.selected_chain_store.read();
    let tip_daa = vp.headers_store.get_daa_score(tip).unwrap();
    assert_eq!(vp.window_floor_in_retention(&*sc, pp, pp, tip_daa.saturating_sub(vp.ratio_reward_window_daa)), Some(pp_idx));
    assert_eq!(vp.window_floor_in_retention(&*sc, pp, pp, 0), Some(pp_idx));
}

/// Every chain block opening a finality epoch gets its service-ledger snapshot persisted, and
/// nothing else does.
#[tokio::test]
async fn ledger_snapshots_are_persisted_at_pruning_samples() {
    use keryx_consensus_core::collateral::ServiceLedgerSnapshot;
    use keryx_consensus_core::config::params::ForkActivation;

    let mut params = MAINNET_PARAMS;
    params.pom_v3_activation = ForkActivation::always();
    params.blockrate.finality_depth = 10;
    let config = ConfigBuilder::new(params).skip_proof_of_work().build();
    let tc = TestConsensus::new(&config);
    let handles = tc.init();

    let mut parent = config.genesis.hash;
    for n in 1..=45u64 {
        let hash: Hash = n.into();
        tc.add_utxo_valid_block_with_parents(hash, vec![parent], vec![]).await.unwrap();
        parent = hash;
    }

    let vp = tc.virtual_processor().clone();
    let expected: Vec<Hash> = (1..=45u64).map(Hash::from).filter(|h| vp.is_pruning_sample_block(*h)).collect();
    assert_eq!(expected, vec![Hash::from(10u64), Hash::from(20u64), Hash::from(30u64), Hash::from(40u64)]);
    for h in expected.iter() {
        let bytes = vp.service_ledger_snapshot_store.get(*h).unwrap().expect("a sample must carry its snapshot");
        assert_eq!(ServiceLedgerSnapshot::from_bytes(&bytes).unwrap().to_bytes(), bytes);
    }
    let mut stored: Vec<Hash> = vp.service_ledger_snapshot_store.entries().into_iter().map(|(h, _)| h).collect();
    stored.sort();
    assert_eq!(stored, expected);
    assert_eq!(vp.service_ledger_hash_at(config.genesis.hash), Some(ServiceLedgerSnapshot::default().hash()));
    assert_eq!(vp.service_ledger_hash_at(Hash::from(11u64)), None);

    tc.shutdown(handles);
}

/// A cold refold restores the newest sample at or below the persisted event frontier, never one
/// above it: the queued events between the frontier and a newer sample only exist in the fold.
#[tokio::test]
async fn cold_refold_picks_the_sample_at_or_below_the_persisted_frontier() {
    use crate::model::stores::headers::HeaderStoreReader;
    use crate::model::stores::selected_chain::SelectedChainStoreReader;
    use keryx_consensus_core::config::params::ForkActivation;

    let mut params = MAINNET_PARAMS;
    params.pom_v3_activation = ForkActivation::always();
    params.blockrate.finality_depth = 10;
    let config = ConfigBuilder::new(params).skip_proof_of_work().build();
    let tc = TestConsensus::new(&config);
    let handles = tc.init();

    let mut parent = config.genesis.hash;
    for n in 1..=45u64 {
        let hash: Hash = n.into();
        tc.add_utxo_valid_block_with_parents(hash, vec![parent], vec![]).await.unwrap();
        parent = hash;
    }

    let vp = tc.virtual_processor().clone();
    let daa = |n: u64| vp.headers_store.get_daa_score(Hash::from(n)).unwrap();
    let sc = vp.selected_chain_store.read();
    let (tip_idx, _) = sc.get_tip().unwrap();
    let idx = |n: u64| sc.get_by_hash(Hash::from(n)).unwrap();

    assert_eq!(vp.refold_sample(&*sc, tip_idx, None), Some((idx(40), Hash::from(40u64))));
    assert_eq!(vp.refold_sample(&*sc, tip_idx, Some(daa(35))), Some((idx(30), Hash::from(30u64))), "a sample above the frontier is skipped");
    assert_eq!(vp.refold_sample(&*sc, tip_idx, Some(daa(40))), Some((idx(40), Hash::from(40u64))), "a sample at the frontier qualifies");
    assert_eq!(vp.refold_sample(&*sc, tip_idx, Some(daa(9))), None);
    assert_eq!(vp.refold_sample(&*sc, idx(25), None), Some((idx(20), Hash::from(20u64))));
    drop(sc);

    tc.shutdown(handles);
}

/// Every pruning sample also persists its production-index snapshot, and restoring it onto a
/// wiped index reproduces the exact windowed values (and clears the catch-up marker).
#[tokio::test]
async fn production_snapshots_are_persisted_and_restore_exactly() {
    use keryx_consensus_core::collateral::ProductionIndexSnapshot;
    use keryx_consensus_core::config::params::ForkActivation;
    use crate::model::stores::selected_chain::SelectedChainStoreReader;

    let mut params = MAINNET_PARAMS;
    params.pom_v3_activation = ForkActivation::always();
    params.blockrate.finality_depth = 10;
    let config = ConfigBuilder::new(params).skip_proof_of_work().build();
    let tc = TestConsensus::new(&config);
    let handles = tc.init();

    let mut parent = config.genesis.hash;
    for n in 1..=45u64 {
        let hash: Hash = n.into();
        tc.add_utxo_valid_block_with_parents(hash, vec![parent], vec![]).await.unwrap();
        parent = hash;
    }

    let vp = tc.virtual_processor().clone();
    let expected: Vec<Hash> = (1..=45u64).map(Hash::from).filter(|h| vp.is_pruning_sample_block(*h)).collect();
    for h in expected.iter() {
        let bytes = vp.production_index_snapshot_store.get(*h).unwrap().expect("a sample must carry its snapshot");
        let snap = ProductionIndexSnapshot::from_bytes(&bytes).unwrap();
        assert_eq!(snap.to_bytes(), bytes);
        assert_eq!(vp.production_index_hash_at(*h), Some(ProductionIndexSnapshot::hash_of_bytes(&bytes)));
    }
    assert_eq!(vp.production_index_hash_at(config.genesis.hash), Some(ProductionIndexSnapshot::default().hash()));
    assert_eq!(vp.production_index_hash_at(Hash::from(11u64)), None);

    // Restore-exactness: wipe-and-import the snapshot of the last sample, then every windowed
    // value the consensus could read at that sample must be byte-identical to the live index.
    let sample = *expected.last().unwrap();
    let sample_idx = vp.selected_chain_store.read().get_by_hash(sample).unwrap();
    let bytes = vp.production_index_snapshot_store.get(sample).unwrap().unwrap();
    let snap = ProductionIndexSnapshot::from_bytes(&bytes).unwrap();
    let w = sample_idx - snap.bottom_index;
    use crate::model::stores::windowed_production_prefix::WindowedProductionPrefixStoreReader;
    let probes: Vec<_> = snap
        .entries
        .iter()
        .map(|(spk, _)| (spk.clone(), vp.windowed_production_prefix_store.windowed(spk, sample_idx, w).unwrap()))
        .collect();
    assert!(!probes.is_empty(), "the fixture must produce at least one indexed SPK");
    vp.install_production_index_snapshot(sample, bytes, snap).unwrap();
    for (spk, before) in probes {
        assert_eq!(vp.windowed_production_prefix_store.windowed(&spk, sample_idx, w).unwrap(), before);
    }
    assert!(vp.production_index_seed_store.read().get_optional().is_none(), "the catch-up marker must be cleared");

    tc.shutdown(handles);
}

/// Below the pruning point, a cohort walk past the ledger gate reads the producers carried by the
/// imported snapshot instead of arming empty.
#[tokio::test]
async fn cohort_below_the_pruned_horizon_reads_the_imported_producers() {
    use crate::model::stores::headers::HeaderStoreReader;
    use crate::model::stores::pruning::PruningStoreReader;
    use crate::model::stores::selected_chain::SelectedChainStoreReader;

    let (tc, _db, _handles) = pruned_floor_fixture().await;
    let vp = tc.virtual_processor().clone();
    let early = vp.selected_chain_store.read().get_by_index(6).unwrap();
    let pp = vp.pruning_point_store.read().pruning_point().unwrap();
    let pp_daa = vp.headers_store.get_daa_score(pp).unwrap();
    let id = Hash::from_bytes([0xAAu8; 32]);
    let escrow = Hash::from_bytes([0xBBu8; 32]);

    assert!(vp.service_eligible_miners_windowed(early, 0, 100).is_empty());
    *vp.service_imported_producers.write() = vec![(pp_daa, id, 0, escrow), (pp_daa, id, 1, escrow)];
    assert_eq!(vp.service_eligible_miners_windowed(early, 0, 100), vec![(id, escrow)]);
    assert_eq!(vp.service_eligible_miners_windowed(early, 1, 100), vec![(id, escrow)]);
    assert!(vp.service_eligible_miners_windowed(early, 2, 100).is_empty());
}

/// A sample snapshot whose eligibility window crosses the pruning point takes the part at and
/// below it from the imported producers and walks only the retained chain above.
#[tokio::test]
async fn recent_producers_below_the_pruning_point_come_from_the_imported_snapshot() {
    use crate::model::stores::headers::HeaderStoreReader;
    use crate::model::stores::pruning::PruningStoreReader;
    use crate::model::stores::selected_chain::SelectedChainStoreReader;
    use keryx_consensus_core::collateral::SERVICE_ELIGIBILITY_WINDOW_DAA;

    let (tc, _db, _handles) = pruned_floor_fixture().await;
    let vp = tc.virtual_processor().clone();
    let sc = vp.selected_chain_store.read();
    let pp = vp.pruning_point_store.read().pruning_point().unwrap();
    let pp_idx = sc.get_by_hash(pp).unwrap();
    let pp_daa = vp.headers_store.get_daa_score(pp).unwrap();
    let idx = pp_idx + 3;
    let daa = vp.headers_store.get_daa_score(sc.get_by_index(idx).unwrap()).unwrap();
    let bound = daa.saturating_sub(SERVICE_ELIGIBILITY_WINDOW_DAA);
    let id = Hash::from_bytes([0xAAu8; 32]);
    let escrow = Hash::from_bytes([0xBBu8; 32]);

    assert!(vp.recent_producers_below(&*sc, idx, daa, pp).is_empty());
    *vp.service_imported_producers.write() =
        vec![(bound, id, 0, escrow), (bound + 1, id, 1, escrow), (pp_daa, id, 2, escrow), (pp_daa + 1, id, 3, escrow)];
    assert_eq!(vp.recent_producers_below(&*sc, idx, daa, pp), vec![(bound + 1, id, 1, escrow), (pp_daa, id, 2, escrow)]);
}

/// A node that imports the production snapshot at its pruning point with no history below it
/// (chain store holding only the pruning point at index 0) rebases to the network numbering,
/// resolves window bottoms below the pruning point from the imported daa table, verifies the
/// first blocks after the pruning point without trust, and rebuilds the next sample's snapshot
/// byte-identical to the node that never pruned.
#[tokio::test]
async fn fresh_node_import_rebases_and_verifies_exactly() {
    use crate::model::stores::headers::HeaderStoreReader;
    use crate::model::stores::production_seed::ProductionIndexSeedStore;
    use crate::model::stores::pruning::PruningStore;
    use crate::model::stores::selected_chain::{SelectedChainStore, SelectedChainStoreReader};
    use crate::pipeline::virtual_processor::utxo_validation::ProductionWindowCtx;
    use keryx_consensus_core::collateral::ProductionIndexSnapshot;
    use keryx_consensus_core::config::params::ForkActivation;
    use keryx_consensus_core::ChainPath;
    use keryx_database::prelude::ConnBuilder;
    use rocksdb::WriteBatch;

    const WINDOW: u64 = 20;
    let config = ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| {
            p.pom_level_activation = ForkActivation::always();
            p.pom_v3_activation = ForkActivation::always();
            p.blockrate.finality_depth = 10;
            p.ratio_reward_window_daa = WINDOW;
        })
        .build();
    let (db_lifetime, db) = keryx_database::create_temp_db!(ConnBuilder::default().with_files_limit(10));
    let (dummy_sender, _receiver) = async_channel::unbounded();
    let tc = TestConsensus::with_db(db.clone(), &config, dummy_sender);
    std::mem::forget(db_lifetime);
    let handles = tc.init();

    // Block hashes in a range no other test uses.
    const BASE: u64 = 7_000_000;
    let block = |n: u64| Hash::from(BASE + n);
    let mut parent = config.genesis.hash;
    for n in 1..=60u64 {
        tc.add_utxo_valid_block_with_parents(block(n), vec![parent], vec![]).await.unwrap();
        parent = block(n);
    }
    let vp = tc.virtual_processor().clone();

    // Two consecutive samples deep enough that both windows start above genesis.
    let samples: Vec<Hash> = (1..=60u64).map(block).filter(|h| vp.is_pruning_sample_block(*h)).collect();
    let pos = samples
        .iter()
        .position(|h| vp.selected_chain_store.read().get_by_hash(*h).unwrap() >= 2 * WINDOW)
        .expect("a sample two windows in");
    let (sample, next_sample) = (samples[pos], samples[pos + 1]);
    let sample_idx = vp.selected_chain_store.read().get_by_hash(sample).unwrap();
    let next_idx = vp.selected_chain_store.read().get_by_hash(next_sample).unwrap();
    let (tip_idx, _) = vp.selected_chain_store.read().get_tip().unwrap();
    assert!(tip_idx > next_idx, "the chain must extend past the next sample");

    // Reference values from the node that built everything from genesis.
    let bytes = vp.production_index_snapshot_store.get(sample).unwrap().expect("the sample carries its snapshot");
    let snapshot = ProductionIndexSnapshot::from_bytes(&bytes).unwrap();
    assert!(snapshot.has_window_table(), "snapshots must carry the window daa table");
    assert_eq!(snapshot.sample_index, sample_idx);
    assert_eq!(snapshot.window_daa.len() as u64, sample_idx - snapshot.bottom_index + 1);
    let next_bytes = vp.production_index_snapshot_store.get(next_sample).unwrap().unwrap();
    let spks: Vec<_> = snapshot.entries.iter().map(|(spk, _)| spk.clone()).collect();
    assert!(!spks.is_empty());
    let probes: Vec<Hash> = ((sample_idx + 1)..=next_idx).map(|i| vp.selected_chain_store.read().get_by_index(i).unwrap()).collect();
    let mut reference = Vec::new();
    for m_sp in probes.iter() {
        let ctx = vp.production_window_ctx(*m_sp, 0);
        let ProductionWindowCtx::OnChain { m_idx, bottom } = ctx else { panic!("committed chain block") };
        let values: Vec<u64> = spks.iter().map(|spk| vp.windowed_production_with_ctx(spk, &ctx)).collect();
        reference.push((m_idx, bottom, values));
    }
    // The first probe's window bottom lies below the sample: the imported table must serve it.
    assert!(reference[0].1 < sample_idx);

    // Simulate the fast-sync import: the chain store holds only the pruning point at index 0,
    // the prefix index and window table are empty, the catch-up marker is set.
    {
        let mut batch = WriteBatch::default();
        vp.selected_chain_store.write().init_with_pruning_point(&mut batch, sample).unwrap();
        vp.windowed_production_prefix_store.clear(&mut batch);
        vp.production_window_store.clear(&mut batch);
        vp.production_index_seed_store.write().set_batch(&mut batch, 0).unwrap();
        db.write(batch).unwrap();
    }
    vp.pruning_point_store.write().set(sample, 1).unwrap();
    assert!(vp.in_production_catchup_window());
    assert_eq!(vp.selected_chain_store.read().get_tip().unwrap(), (0, sample));

    vp.install_production_index_snapshot(sample, bytes.clone(), snapshot.clone()).unwrap();
    assert_eq!(vp.selected_chain_store.read().get_tip().unwrap(), (sample_idx, sample));
    assert_eq!(vp.selected_chain_store.read().get_by_hash(sample).unwrap(), sample_idx);
    assert!(!vp.in_production_catchup_window(), "an exact import lifts the catch-up trust");
    assert_eq!(vp.production_window_store.daa_at(snapshot.bottom_index), Some(snapshot.window_daa[0]));
    assert_eq!(vp.production_window_store.daa_at(sample_idx), Some(*snapshot.window_daa.last().unwrap()));

    // Replay the chain above the pruning point the way virtual resolution does.
    {
        let path = ChainPath { added: ((sample_idx + 1)..=tip_idx).map(block).collect(), removed: vec![] };
        let mut batch = WriteBatch::default();
        let mut sc = vp.selected_chain_store.write();
        vp.advance_production_prefix(&mut batch, &path, &*sc);
        sc.apply_changes(&mut batch, &path).unwrap();
        drop(sc);
        db.write(batch).unwrap();
    }
    // Chain index == block number on this linear chain.
    assert_eq!(vp.selected_chain_store.read().get_by_hash(next_sample).unwrap(), next_idx);

    // Windows reaching below the pruning point resolve without trust, with the same bottoms and
    // the same values as the never-pruned node.
    for (m_sp, (m_idx, bottom, values)) in probes.iter().zip(reference.iter()) {
        let ctx = vp.production_window_ctx(*m_sp, 0);
        let ProductionWindowCtx::OnChain { m_idx: got_idx, bottom: got_bottom } = ctx else { panic!("committed chain block") };
        assert_eq!((got_idx, got_bottom), (*m_idx, *bottom));
        let got: Vec<u64> = spks.iter().map(|spk| vp.windowed_production_with_ctx(spk, &ctx)).collect();
        assert_eq!(&got, values);
    }

    // The next sample's snapshot is byte-identical, table included.
    let sc = vp.selected_chain_store.read();
    let next_daa = vp.headers_store.get_daa_score(next_sample).unwrap();
    let rebuilt = vp.build_production_snapshot(&*sc, next_sample, next_idx, next_daa, sample).expect("the window is covered");
    assert_eq!(rebuilt.to_bytes(), next_bytes);
    drop(sc);

    // A legacy snapshot (no table) is refused: the flow keeps such a node in catch-up trust.
    let legacy = ProductionIndexSnapshot { window_daa: vec![], ..snapshot.clone() };
    assert!(vp.install_production_index_snapshot(sample, legacy.to_bytes(), legacy).is_err());

    tc.shutdown(handles);
}

/// After a fast-sync import, a cohort window crossing below the pruning point reads the imported
/// producers there and never a chain hash the import did not bring.
#[tokio::test]
async fn fresh_node_cohort_below_the_imported_pruning_point() {
    use crate::model::stores::headers::HeaderStoreReader;
    use crate::model::stores::production_seed::ProductionIndexSeedStore;
    use crate::model::stores::pruning::PruningStore;
    use crate::model::stores::selected_chain::{SelectedChainStore, SelectedChainStoreReader};
    use keryx_consensus_core::collateral::ProductionIndexSnapshot;
    use keryx_consensus_core::config::params::ForkActivation;
    use keryx_consensus_core::ChainPath;
    use keryx_database::prelude::ConnBuilder;
    use rocksdb::WriteBatch;

    const WINDOW: u64 = 20;
    let config = ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| {
            p.pom_level_activation = ForkActivation::always();
            p.pom_v3_activation = ForkActivation::always();
            p.service_ledger_activation = ForkActivation::always();
            p.blockrate.finality_depth = 10;
            p.ratio_reward_window_daa = WINDOW;
        })
        .build();
    let (db_lifetime, db) = keryx_database::create_temp_db!(ConnBuilder::default().with_files_limit(10));
    let (dummy_sender, _receiver) = async_channel::unbounded();
    let tc = TestConsensus::with_db(db.clone(), &config, dummy_sender);
    std::mem::forget(db_lifetime);
    let handles = tc.init();

    const BASE: u64 = 7_100_000;
    let block = |n: u64| Hash::from(BASE + n);
    let mut parent = config.genesis.hash;
    for n in 1..=60u64 {
        tc.add_utxo_valid_block_with_parents(block(n), vec![parent], vec![]).await.unwrap();
        parent = block(n);
    }
    let vp = tc.virtual_processor().clone();

    let samples: Vec<Hash> = (1..=60u64).map(block).filter(|h| vp.is_pruning_sample_block(*h)).collect();
    let pos = samples
        .iter()
        .position(|h| vp.selected_chain_store.read().get_by_hash(*h).unwrap() >= 2 * WINDOW)
        .expect("a sample two windows in");
    let sample = samples[pos];
    let sample_idx = vp.selected_chain_store.read().get_by_hash(sample).unwrap();
    let sample_daa = vp.headers_store.get_daa_score(sample).unwrap();
    let (tip_idx, _) = vp.selected_chain_store.read().get_tip().unwrap();
    let seed = vp.selected_chain_store.read().get_by_index(sample_idx + 1).unwrap();
    let window = 5;
    let reference = vp.service_eligible_miners_windowed(seed, 0, window);

    let bytes = vp.production_index_snapshot_store.get(sample).unwrap().expect("the sample carries its snapshot");
    let snapshot = ProductionIndexSnapshot::from_bytes(&bytes).unwrap();
    assert!(snapshot.bottom_index < sample_idx);
    {
        let mut batch = WriteBatch::default();
        vp.selected_chain_store.write().init_with_pruning_point(&mut batch, sample).unwrap();
        vp.windowed_production_prefix_store.clear(&mut batch);
        vp.production_window_store.clear(&mut batch);
        vp.production_index_seed_store.write().set_batch(&mut batch, 0).unwrap();
        db.write(batch).unwrap();
    }
    vp.pruning_point_store.write().set(sample, 1).unwrap();
    vp.install_production_index_snapshot(sample, bytes, snapshot).unwrap();
    {
        let path = ChainPath { added: ((sample_idx + 1)..=tip_idx).map(block).collect(), removed: vec![] };
        let mut batch = WriteBatch::default();
        let mut sc = vp.selected_chain_store.write();
        vp.advance_production_prefix(&mut batch, &path, &*sc);
        sc.apply_changes(&mut batch, &path).unwrap();
        drop(sc);
        db.write(batch).unwrap();
    }
    assert!(vp.selected_chain_store.read().get_by_index(sample_idx - 1).is_err(), "no chain hash below the imported pruning point");

    assert_eq!(vp.service_eligible_miners_windowed(seed, 0, window), reference);
    let id = Hash::from_bytes([0xAAu8; 32]);
    let escrow = Hash::from_bytes([0xBBu8; 32]);
    *vp.service_imported_producers.write() = vec![(sample_daa, id, 0, escrow)];
    assert_eq!(vp.service_eligible_miners_windowed(seed, 0, window), vec![(id, escrow)]);

    tc.shutdown(handles);
}

/// A selector handing out its transactions once and failing once any is rejected.
struct RejectAwareSelector {
    txs: Option<Vec<Transaction>>,
    rejected: usize,
}

impl TemplateTransactionSelector for RejectAwareSelector {
    fn select_transactions(&mut self) -> Vec<Transaction> {
        self.txs.take().unwrap_or_default()
    }

    fn reject_selection(&mut self, _tx_id: keryx_consensus_core::tx::TransactionId) {
        self.rejected += 1;
    }

    fn is_successful(&self) -> bool {
        self.rejected == 0
    }
}

#[tokio::test]
async fn a_template_refuses_a_transaction_its_era_rules_refuse() {
    use keryx_consensus_core::{config::params::ForkActivation, errors::block::RuleError, subnets::SUBNETWORK_ID_AI_OPENING};
    let config = ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| {
            p.verifiable_inference_activation = ForkActivation::new(0);
            p.trace_seed_bind_activation = ForkActivation::new(0);
        })
        .build();
    let ctx = TestContext::new(TestConsensus::new(&config));
    let opening = Transaction::new(0, vec![], vec![], 0, SUBNETWORK_ID_AI_OPENING, 0, vec![0u8; 200]);
    let selector = RejectAwareSelector { txs: Some(vec![opening.clone()]), rejected: 0 };
    match ctx.consensus.build_block_template(ctx.miner_data.clone(), Box::new(selector), TemplateBuildMode::Standard) {
        Err(RuleError::InvalidTransactionsInNewBlock(invalid)) => assert!(invalid.contains_key(&opening.id())),
        other => panic!("the template took a transaction the block rules refuse: {:?}", other.map(|t| t.block.transactions.len())),
    }
}

/// Builds a short chain mined by one identity, then the next template, which pays that identity.
/// Returns the context, the template and the identity's payout script.
async fn suspension_fixture(gate: bool) -> (TestContext, BlockTemplate, keryx_consensus_core::tx::ScriptPublicKey) {
    use keryx_consensus_core::config::params::ForkActivation;
    suspension_fixture_at(if gate { ForkActivation::always() } else { ForkActivation::never() }).await
}

async fn suspension_fixture_at(
    gate: keryx_consensus_core::config::params::ForkActivation,
) -> (TestContext, BlockTemplate, keryx_consensus_core::tx::ScriptPublicKey) {
    use keryx_consensus_core::config::params::ForkActivation;

    let config = ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| {
            p.pom_activation = ForkActivation::always();
            p.pom_v3_activation = ForkActivation::always();
            p.exact_verification_activation = ForkActivation::always();
            p.ratio_verification_activation = ForkActivation::always();
            p.suspension_pov_activation = gate;
        })
        .build();
    let mut ctx = TestContext::new(TestConsensus::new(&config));
    for _ in 0..5 {
        ctx.build_block_template_row(0..1).validate_and_insert_row().await.assert_valid_utxo_tip();
    }
    ctx.simulated_time += ctx.consensus.params().target_time_per_block();
    let template = ctx.build_block_template(0, ctx.simulated_time);
    let miner_spk = ctx.miner_data.script_public_key.clone();
    (ctx, template, miner_spk)
}

fn pays(template: &BlockTemplate, spk: &keryx_consensus_core::tx::ScriptPublicKey) -> bool {
    template.block.transactions[0].outputs.iter().any(|o| &o.script_public_key == spk && o.value > 0)
}

/// A suspension starting at the template's own DAA is recorded after the template is built.
async fn suspension_recorded_after_the_template(gate: bool) -> BlockStatus {
    use keryx_consensus_core::config::params::ForkActivation;
    suspension_recorded_after_the_template_at(if gate { ForkActivation::always() } else { ForkActivation::never() }).await.0
}

/// Returns the verdict and the template's DAA.
async fn suspension_recorded_after_the_template_at(gate: keryx_consensus_core::config::params::ForkActivation) -> (BlockStatus, u64) {
    use crate::model::stores::headers::HeaderStoreReader;
    use keryx_consensus_core::collateral::{SERVICE_SUSPENSION_DAA, miner_key};

    let (mut ctx, template, miner_spk) = suspension_fixture_at(gate).await;
    assert!(pays(&template, &miner_spk));
    let hash = template.block.header.hash;
    let daa = template.block.header.daa_score;
    let vp = ctx.consensus.virtual_processor().clone();
    let parent = template.block.header.direct_parents()[0];
    assert!(vp.headers_store.get_daa_score(parent).unwrap() < daa);
    vp.service_suspended.write().insert(miner_key(&miner_spk), vec![daa + SERVICE_SUSPENSION_DAA]);
    ctx.validate_and_insert_block(template.block.to_immutable()).await;
    (ctx.consensus.block_status(hash), daa)
}

/// A suspension recorded after the template leaves its verdict unchanged.
#[tokio::test]
async fn suspension_recorded_after_the_template_does_not_change_its_verdict() {
    assert_eq!(suspension_recorded_after_the_template(true).await, BlockStatus::StatusUTXOValid);
}

/// Pre-gate suspension rule.
#[tokio::test]
async fn suspension_before_the_gate_keeps_the_block_daa_rule() {
    assert_eq!(suspension_recorded_after_the_template(false).await, BlockStatus::StatusDisqualifiedFromChain);
}

/// Past the gate, a suspension in force at the selected parent burns the merged blue's cut, in
/// the template and in validation alike.
#[tokio::test]
async fn suspension_in_force_at_the_selected_parent_burns_the_cut() {
    use crate::model::stores::headers::HeaderStoreReader;
    use keryx_consensus_core::collateral::{SERVICE_SUSPENSION_DAA, miner_key};

    let (mut ctx, template, miner_spk) = suspension_fixture(true).await;
    let parent = template.block.header.direct_parents()[0];
    let vp = ctx.consensus.virtual_processor().clone();
    let parent_daa = vp.headers_store.get_daa_score(parent).unwrap();
    vp.service_suspended.write().insert(miner_key(&miner_spk), vec![parent_daa + SERVICE_SUSPENSION_DAA]);

    ctx.simulated_time += ctx.consensus.params().target_time_per_block();
    let burning = ctx.build_block_template(1, ctx.simulated_time);
    assert_eq!(burning.block.header.direct_parents(), template.block.header.direct_parents());
    assert!(!pays(&burning, &miner_spk), "the suspended identity is still paid");
    let hash = burning.block.header.hash;
    ctx.validate_and_insert_block(burning.block.to_immutable()).await;
    assert_eq!(ctx.consensus.block_status(hash), BlockStatus::StatusUTXOValid);
}

/// A suspension of the per-tier strike rule burns the cut of the blocks of its tier only.
#[tokio::test]
async fn a_tier_suspension_burns_the_cut_of_its_tier_only() {
    use crate::model::stores::headers::HeaderStoreReader;
    use keryx_consensus_core::collateral::{SERVICE_SUSPENSION_DAA, miner_key, strike_key};

    let (mut ctx, template, miner_spk) = suspension_fixture(true).await;
    let parent = template.block.header.direct_parents()[0];
    let vp = ctx.consensus.virtual_processor().clone();
    let parent_daa = vp.headers_store.get_daa_score(parent).unwrap();
    let tier = vp.headers_store.get_header(parent).unwrap().pom_tier;
    let id = miner_key(&miner_spk);
    let until = vec![parent_daa + SERVICE_SUSPENSION_DAA];

    vp.service_suspended.write().insert(strike_key(&id, tier + 1), until.clone());
    ctx.simulated_time += ctx.consensus.params().target_time_per_block();
    let paid = ctx.build_block_template(1, ctx.simulated_time);
    assert!(pays(&paid, &miner_spk), "a suspension on another tier leaves the block paid");

    vp.service_suspended.write().insert(strike_key(&id, tier), until);
    ctx.simulated_time += ctx.consensus.params().target_time_per_block();
    let burning = ctx.build_block_template(1, ctx.simulated_time);
    assert!(!pays(&burning, &miner_spk), "the identity suspended on this tier is still paid");
    let hash = burning.block.header.hash;
    ctx.validate_and_insert_block(burning.block.to_immutable()).await;
    assert_eq!(ctx.consensus.block_status(hash), BlockStatus::StatusUTXOValid);
}

/// A second suspension does not erase the first one past the gate; before it only the latest counts.
#[tokio::test]
async fn second_suspension_keeps_the_first_window_past_the_gate() {
    use keryx_consensus_core::collateral::SERVICE_SUSPENSION_DAA;

    let (ctx, _template, _spk) = suspension_fixture(true).await;
    let vp = ctx.consensus.virtual_processor().clone();
    let id = Hash::from_bytes([7; 32]);
    let first = 1_000_000;
    let second = first + SERVICE_SUSPENSION_DAA / 2;
    vp.service_suspended.write().insert(id, vec![first, second]);
    let only_first = first - SERVICE_SUSPENSION_DAA + 1;
    assert!(only_first < second - SERVICE_SUSPENSION_DAA);
    assert!(vp.is_producer_suspended(&id, only_first, true));
    assert!(!vp.is_producer_suspended(&id, only_first, false));
    assert!(vp.is_producer_suspended(&id, second - 1, true));
    assert!(!vp.is_producer_suspended(&id, second, true));
}

/// A suspension covers the length its network sets, up to its deadline.
#[tokio::test]
async fn a_suspension_lasts_what_its_network_sets() {
    use keryx_consensus_core::config::params::{SIMNET_PARAMS, TESTNET_PARAMS};

    let id = Hash::from_bytes([7; 32]);
    for length in [TESTNET_PARAMS.service_suspension_daa, SIMNET_PARAMS.service_suspension_daa] {
        let config = ConfigBuilder::new(SIMNET_PARAMS).edit_consensus_params(|p| p.service_suspension_daa = length).build();
        let tc = TestConsensus::new(&config);
        let vp = tc.virtual_processor().clone();
        let until = 2_000_000;
        vp.service_suspended.write().insert(id, vec![until]);
        let covered = [until - length - 1, until - length, until - 1, until].map(|daa| vp.is_producer_suspended(&id, daa, true));
        assert_eq!(covered, [false, true, true, false], "{length}");
    }
}

/// A node catching up in one batch across a suspension's start reaches the verdicts of the node
/// that mined the chain block by block.
#[tokio::test]
async fn batch_catch_up_across_a_suspension_start_matches_the_live_chain() {
    use crate::model::stores::headers::HeaderStoreReader;
    use keryx_consensus_core::api::ConsensusApi;
    use keryx_consensus_core::collateral::miner_key;
    use keryx_consensus_core::config::params::ForkActivation;

    let config = ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| {
            p.pom_v3_activation = ForkActivation::always();
            p.exact_verification_activation = ForkActivation::always();
            p.ratio_verification_activation = ForkActivation::always();
            p.pom_activation = ForkActivation::always();
            p.suspension_pov_activation = ForkActivation::always();
            p.finality_depth = 20;
        })
        .build();
    let mut live = TestContext::new(TestConsensus::new(&config));
    let miner_spk = live.miner_data.script_public_key.clone();
    let identity = miner_key(&miner_spk);
    let (before, after) = (8usize, 40usize);

    let mut blocks = Vec::new();
    let mut suspension_daa = 0;
    for i in 0..before + after {
        live.simulated_time += live.consensus.params().target_time_per_block();
        let template = live.build_block_template(i as u64, live.simulated_time);
        blocks.push(template.block.clone().to_immutable());
        live.validate_and_insert_block(template.block.to_immutable()).await;
        if i + 1 == before {
            suspension_daa = live.consensus.virtual_processor().queue_test_suspension(identity);
        }
    }

    let vp = live.consensus.virtual_processor().clone();
    let start = suspension_daa + vp.finality_depth;
    let (mut paid_past_start, mut burned) = (0, 0);
    for block in blocks.iter().skip(before) {
        let parent_daa = vp.headers_store.get_daa_score(block.header.direct_parents()[0]).unwrap();
        let paid = block.transactions[0].outputs.iter().any(|o| o.script_public_key == miner_spk && o.value > 0);
        assert_eq!(paid, parent_daa < start, "block at daa {}", block.header.daa_score);
        if paid && block.header.daa_score >= start {
            paid_past_start += 1;
        }
        if !paid {
            burned += 1;
        }
    }
    assert!(paid_past_start > 0 && burned > 0, "the chain must cross the suspension start");

    let catch_up = TestContext::new(TestConsensus::new(&config));
    for block in blocks.iter().take(before) {
        let status = catch_up.consensus.validate_and_insert_block(block.clone()).virtual_state_task.await.unwrap();
        assert!(status.has_block_body());
    }
    let cvp = catch_up.consensus.virtual_processor().clone();
    assert_eq!(cvp.queue_test_suspension(identity), suspension_daa);
    let pending: Vec<_> = blocks.iter().skip(before).map(|b| catch_up.consensus.validate_and_insert_block(b.clone()).virtual_state_task).collect();
    for task in pending {
        task.await.unwrap();
    }

    for block in blocks.iter() {
        assert_eq!(catch_up.consensus.block_status(block.header.hash), BlockStatus::StatusUTXOValid, "daa {}", block.header.daa_score);
    }
    assert_eq!(catch_up.consensus.get_sink(), live.consensus.get_sink());
    assert!(cvp.is_producer_suspended(&identity, start, true));
}

/// Verdicts of two nodes on sibling branches around a suspension start.
async fn late_sibling_across_a_suspension_start(gate: bool, finality: u64, pom: bool) -> (BlockStatus, bool, bool) {
    use crate::model::stores::headers::HeaderStoreReader;
    use keryx_consensus_core::api::ConsensusApi;
    use keryx_consensus_core::collateral::miner_key;
    use keryx_consensus_core::config::params::ForkActivation;

    let config = ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| {
            p.pom_v3_activation = ForkActivation::always();
            p.exact_verification_activation = ForkActivation::always();
            p.ratio_verification_activation = ForkActivation::always();
            p.suspension_pov_activation = if gate { ForkActivation::always() } else { ForkActivation::never() };
            if pom {
                p.pom_activation = ForkActivation::always();
            }
            p.finality_depth = finality;
        })
        .build();
    let mut a = TestContext::new(TestConsensus::new(&config));
    let mut b = TestContext::new(TestConsensus::new(&config));
    let miner_spk = a.miner_data.script_public_key.clone();
    let identity = miner_key(&miner_spk);
    let avp = a.consensus.virtual_processor().clone();
    let bvp = b.consensus.virtual_processor().clone();
    let tip_daa = |vp: &std::sync::Arc<super::VirtualStateProcessor>, ctx: &TestContext| vp.headers_store.get_daa_score(ctx.consensus.get_sink()).unwrap();

    let mut start = u64::MAX;
    let mut nonce = 0;
    while start == u64::MAX || tip_daa(&avp, &a) + 1 < start {
        a.simulated_time += a.consensus.params().target_time_per_block();
        let block = a.build_block_template(nonce, a.simulated_time).block.to_immutable();
        nonce += 1;
        a.validate_and_insert_block(block.clone()).await;
        b.simulated_time = a.simulated_time;
        b.validate_and_insert_block(block).await;
        if nonce == 8 {
            let daa = avp.queue_test_suspension(identity);
            assert_eq!(bvp.queue_test_suspension(identity), daa);
            start = daa + avp.finality_depth;
        }
    }
    assert_eq!(a.consensus.get_sink(), b.consensus.get_sink());
    assert_eq!(tip_daa(&avp, &a) + 1, start);

    a.simulated_time += a.consensus.params().target_time_per_block();
    let p = a.build_block_template(1_000, a.simulated_time).block.to_immutable();
    let p_hash = p.header.hash;
    a.validate_and_insert_block(p).await;
    assert!(avp.is_producer_suspended(&identity, start, true), "A records the suspension at the start");
    assert!(!bvp.service_suspended.read().contains_key(&identity), "B has not recorded it yet");

    let mut branch = Vec::new();
    for k in 0..3 {
        b.simulated_time += b.consensus.params().target_time_per_block();
        let q = b.build_block_template(2_000 + k, b.simulated_time).block.to_immutable();
        b.validate_and_insert_block(q.clone()).await;
        branch.push(q);
    }
    let q = &branch[0];
    assert!(q.transactions[0].outputs.iter().any(|o| o.script_public_key == miner_spk && o.value > 0), "Q pays the identity");
    assert!(q.header.daa_score >= start);

    for block in branch.iter() {
        let status = a.consensus.validate_and_insert_block(block.clone()).virtual_state_task.await.unwrap();
        assert!(status.has_block_body());
    }
    let sink = a.consensus.get_sink();
    (a.consensus.block_status(q.header.hash), sink == branch[2].header.hash, sink == p_hash)
}

#[tokio::test]
async fn late_sibling_across_a_suspension_start_is_judged_like_its_producer_did() {
    assert_eq!(late_sibling_across_a_suspension_start(true, 80, true).await, (BlockStatus::StatusUTXOValid, true, false));
}

#[tokio::test]
async fn sibling_branches_before_the_gate() {
    assert_eq!(late_sibling_across_a_suspension_start(false, 80, true).await, (BlockStatus::StatusDisqualifiedFromChain, false, true));
}

/// A node reopened on its database bounds its first resolution by the same ledger frontier as
/// before the restart.
#[tokio::test]
async fn restart_keeps_the_ledger_batch_frontier() {
    use crate::model::stores::headers::HeaderStoreReader;
    use keryx_consensus_core::api::ConsensusApi;
    use keryx_consensus_core::config::params::ForkActivation;
    use keryx_database::prelude::ConnBuilder;

    let config = ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| {
            p.pom_activation = ForkActivation::always();
            p.pom_v3_activation = ForkActivation::always();
            p.exact_verification_activation = ForkActivation::always();
            p.ratio_verification_activation = ForkActivation::always();
            p.finality_depth = 80;
        })
        .build();
    let (db_lifetime, db) = keryx_database::create_temp_db!(ConnBuilder::default().with_files_limit(10));
    std::mem::forget(db_lifetime);

    let (sender, _receiver) = async_channel::unbounded();
    let mut ctx = TestContext::new(TestConsensus::with_db(db.clone(), &config, sender));
    let mut extra = ctx.miner_data.extra_data.to_vec();
    extra.extend_from_slice(format!("/escrow:{}", "11".repeat(32)).as_bytes());
    ctx.miner_data.extra_data = extra;
    for i in 0..76 {
        ctx.build_block_template_row(i..i + 1).validate_and_insert_row().await.assert_valid_utxo_tip();
    }
    let sink = ctx.consensus.get_sink();
    let vp = ctx.consensus.virtual_processor().clone();
    let sink_daa = vp.headers_store.get_daa_score(sink).unwrap();
    let before = vp.virtual_batch_daa_cutoff(sink_daa).unwrap();
    assert!(before < sink_daa + vp.finality_depth / 8, "the queue must bound the frontier before the restart");
    drop(vp);
    drop(ctx);

    let mut reopen = config.clone();
    reopen.process_genesis = false;
    let (sender, _receiver) = async_channel::unbounded();
    let ctx = TestContext::new(TestConsensus::with_db(db.clone(), &reopen, sender));
    assert_eq!(ctx.consensus.get_sink(), sink);
    let after = ctx.consensus.virtual_processor().virtual_batch_daa_cutoff(sink_daa).unwrap();
    assert_eq!(after, before, "the reopened node lost the ledger frontier");
}

/// A ledger reset to the pruning point refolds to the chain tip on the next advance.
#[tokio::test]
async fn ledger_reset_to_the_pruning_point_refolds_to_the_tip() {
    use crate::model::stores::pruning::PruningStoreReader;
    use keryx_consensus_core::ChainPath;
    use keryx_consensus_core::config::params::ForkActivation;

    let config = ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| {
            p.pom_v3_activation = ForkActivation::always();
        })
        .build();
    let mut ctx = TestContext::new(TestConsensus::new(&config));
    for i in 0..5 {
        ctx.build_block_template_row(i..i + 1).validate_and_insert_row().await;
    }
    let vp = ctx.consensus.virtual_processor().clone();
    assert!(vp.service_ledger_folded_tip());
    let pp = vp.pruning_point_store.read().pruning_point().unwrap();
    vp.reset_service_ledger_to_pruning_point(pp);
    assert!(!vp.service_ledger_folded_tip());
    vp.advance_service_ledger(&ChainPath::default(), pp);
    assert!(vp.service_ledger_folded_tip());
}

/// A refold from a sample snapshot leaves out the claims whose burn is already persisted.
#[tokio::test]
async fn refold_from_a_sample_leaves_out_the_persisted_burns() {
    use crate::model::stores::ai_slash::OutpointKey;
    use crate::model::stores::headers::HeaderStoreReader;
    use crate::model::stores::pruning::PruningStoreReader;
    use crate::model::stores::selected_chain::SelectedChainStoreReader;
    use keryx_consensus_core::ChainPath;
    use keryx_consensus_core::collateral::{ServiceLedger, ServiceLedgerSnapshot, StrikeEntry, miner_key, strike_key};
    use keryx_consensus_core::config::params::ForkActivation;

    let config = ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| {
            p.pom_activation = ForkActivation::always();
            p.pom_v3_activation = ForkActivation::always();
            p.exact_verification_activation = ForkActivation::always();
            p.ratio_verification_activation = ForkActivation::always();
            p.finality_depth = 40;
        })
        .build();
    let mut ctx = TestContext::new(TestConsensus::new(&config));
    let mut extra = ctx.miner_data.extra_data.to_vec();
    extra.extend_from_slice(format!("/escrow:{}", "11".repeat(32)).as_bytes());
    ctx.miner_data.extra_data = extra;
    for i in 0..70 {
        ctx.build_block_template_row(i..i + 1).validate_and_insert_row().await.assert_valid_utxo_tip();
    }
    let vp = ctx.consensus.virtual_processor().clone();
    let pp = vp.pruning_point_store.read().pruning_point().unwrap();
    let miner = miner_key(&ctx.miner_data.script_public_key);
    let vault = || vp.service_vault_claims(&miner).iter().map(|c| c.outpoint).collect::<Vec<_>>();
    let (sample, tip) = {
        let sc = vp.selected_chain_store.read();
        let (tip_idx, _) = sc.get_tip().unwrap();
        (vp.refold_sample(&*sc, tip_idx, None).expect("a sample above genesis").1, tip_idx)
    };
    assert!(tip > 40);
    let sample_daa = vp.headers_store.get_daa_score(sample).unwrap();
    let snapshot = ServiceLedgerSnapshot::from_bytes(&vp.service_ledger_snapshot_store.get(sample).unwrap().unwrap()).unwrap();
    let mut at_sample = ServiceLedger::default();
    at_sample.restore_snapshot(&snapshot);
    let held = at_sample.vault_claims(&miner);
    let full = vault();
    assert!(held.len() >= 8 && held.iter().all(|c| full.contains(&c.outpoint)));

    let refold = || {
        vp.load_service_burned();
        vp.reset_service_ledger_to_pruning_point(pp);
        vp.advance_service_ledger(&ChainPath::default(), pp);
    };
    let persist = |claims: &[keryx_consensus_core::collateral::EscrowClaim], daa: u64| {
        for c in claims {
            vp.service_burn_store.set(OutpointKey::new(c.outpoint.transaction_id, c.outpoint.index), daa).unwrap();
        }
    };
    let without = |n: usize| {
        let gone: Vec<_> = held.iter().rev().take(n).map(|c| c.outpoint).collect();
        full.iter().copied().filter(|o| !gone.contains(o)).collect::<Vec<_>>()
    };
    let newest: Vec<_> = held.iter().rev().copied().collect();
    let cursor = sample_daa + 6;

    // Burned between the sample and the frontier.
    persist(&newest[..3], sample_daa + 3);
    vp.service_strike_store.set(sample_daa + 3, strike_key(&miner, 0), StrikeEntry { count: 1, last_daa: sample_daa + 3 }).unwrap();
    // At the frontier, without the strike record: the flush of that daa is not complete.
    persist(&newest[3..5], cursor);
    refold();
    assert_eq!(vault(), without(3));

    // The same daa once its strike is recorded.
    vp.service_strike_store.set(cursor, strike_key(&miner, 1), StrikeEntry { count: 1, last_daa: cursor }).unwrap();
    refold();
    assert_eq!(vault(), without(5));
}

/// A template requested while the ledger is held keeps its wait bound.
#[tokio::test]
async fn template_wait_stays_bounded_while_the_ledger_is_held() {
    use keryx_consensus_core::config::params::ForkActivation;

    let config = ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| {
            p.pom_v3_activation = ForkActivation::always();
        })
        .build();
    let mut ctx = TestContext::new(TestConsensus::new(&config));
    for i in 0..5 {
        ctx.build_block_template_row(i..i + 1).validate_and_insert_row().await;
    }
    let vp = ctx.consensus.virtual_processor().clone();
    let (held_tx, held_rx) = std::sync::mpsc::channel();
    let holder = vp.clone();
    let hold = std::thread::spawn(move || {
        let _guard = holder.service_ledger.lock();
        held_tx.send(()).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(3_500));
    });
    held_rx.recv().unwrap();
    assert!(!vp.service_ledger_folded_tip());

    let started = std::time::Instant::now();
    ctx.simulated_time += ctx.consensus.params().target_time_per_block();
    let _template = ctx.build_block_template(99, ctx.simulated_time);
    let waited = started.elapsed();
    assert!(waited < std::time::Duration::from_millis(3_000));
    hold.join().unwrap();
    assert!(vp.service_ledger_folded_tip());
}

/// A template requested between the virtual commit and the ledger fold waits for the fold.
#[tokio::test]
async fn template_waits_for_the_ledger_to_fold_the_sink() {
    use crate::model::stores::pruning::PruningStoreReader;
    use keryx_consensus_core::ChainPath;
    use keryx_consensus_core::config::params::ForkActivation;

    let config = ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| {
            p.pom_v3_activation = ForkActivation::always();
        })
        .build();
    let mut ctx = TestContext::new(TestConsensus::new(&config));
    for i in 0..5 {
        ctx.build_block_template_row(i..i + 1).validate_and_insert_row().await;
    }
    let vp = ctx.consensus.virtual_processor().clone();
    assert!(vp.service_ledger_folded_tip());

    vp.rewind_test_ledger_tip();
    assert!(!vp.service_ledger_folded_tip());
    let folder = vp.clone();
    let fold = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(100));
        let pp = folder.pruning_point_store.read().pruning_point().unwrap();
        folder.advance_service_ledger(&ChainPath::default(), pp);
    });

    let started = std::time::Instant::now();
    ctx.simulated_time += ctx.consensus.params().target_time_per_block();
    let _template = ctx.build_block_template(99, ctx.simulated_time);
    let waited = started.elapsed();
    assert!(waited >= std::time::Duration::from_millis(100));
    assert!(waited < std::time::Duration::from_millis(1_500));
    assert!(vp.service_ledger_folded_tip());
    fold.join().unwrap();
}

/// A heavier branch rejected at the frontier does not pull the sink back off the valid chain.
#[tokio::test]
async fn rejected_heavier_branch_across_the_frontier_keeps_the_valid_sink() {
    assert_eq!(late_sibling_across_a_suspension_start(false, 20, true).await, (BlockStatus::StatusDisqualifiedFromChain, false, true));
}

/// The first block at the gate follows the selected-parent rule; the block before it does not.
#[tokio::test]
async fn suspension_rule_switches_exactly_at_the_gate() {
    use keryx_consensus_core::config::params::ForkActivation;

    let (_, daa) = suspension_recorded_after_the_template_at(ForkActivation::never()).await;
    let (at_gate, at_daa) = suspension_recorded_after_the_template_at(ForkActivation::new(daa)).await;
    let (before_gate, before_daa) = suspension_recorded_after_the_template_at(ForkActivation::new(daa + 1)).await;
    assert_eq!((at_daa, before_daa), (daa, daa));
    assert_eq!(at_gate, BlockStatus::StatusUTXOValid);
    assert_eq!(before_gate, BlockStatus::StatusDisqualifiedFromChain);
}

/// Overlapping suspension windows across the gate.
async fn overlapping_windows_pay(gate: bool) -> bool {
    use crate::model::stores::headers::HeaderStoreReader;
    use keryx_consensus_core::collateral::{SERVICE_SUSPENSION_DAA, miner_key};

    let (mut ctx, template, miner_spk) = suspension_fixture(gate).await;
    let vp = ctx.consensus.virtual_processor().clone();
    let parent_daa = vp.headers_store.get_daa_score(template.block.header.direct_parents()[0]).unwrap();
    let first = parent_daa + SERVICE_SUSPENSION_DAA;
    let second = parent_daa + 10 + SERVICE_SUSPENSION_DAA;
    vp.service_suspended.write().insert(miner_key(&miner_spk), vec![first, second]);

    ctx.simulated_time += ctx.consensus.params().target_time_per_block();
    let block = ctx.build_block_template(7, ctx.simulated_time);
    let paid = pays(&block, &miner_spk);
    let hash = block.block.header.hash;
    ctx.validate_and_insert_block(block.block.to_immutable()).await;
    assert_eq!(ctx.consensus.block_status(hash), BlockStatus::StatusUTXOValid);
    paid
}

#[tokio::test]
async fn overlapping_windows_pay_before_the_gate_and_burn_past_it() {
    assert!(overlapping_windows_pay(false).await);
    assert!(!overlapping_windows_pay(true).await);
}

/// The strikes snapshot lists one entry per identity, with the latest deadline in force.
#[tokio::test]
async fn strikes_snapshot_reports_the_latest_window_in_force() {
    use keryx_consensus_core::collateral::SERVICE_SUSPENSION_DAA;

    let (ctx, _template, _spk) = suspension_fixture(true).await;
    let vp = ctx.consensus.virtual_processor().clone();
    let id = Hash::from_bytes([9; 32]);
    let pov = 2_000_000;
    let (older, newer) = (pov + 100, pov + 200);
    vp.service_suspended.write().insert(id, vec![older, newer]);
    assert_eq!(vp.service_strikes_snapshot(pov).suspended, vec![(id, newer)]);
    let only_older = newer - SERVICE_SUSPENSION_DAA - 1;
    assert!(only_older >= older - SERVICE_SUSPENSION_DAA);
    assert_eq!(vp.service_strikes_snapshot(only_older).suspended, vec![(id, older)]);
}

/// Before the gate the strikes snapshot reads only the latest deadline, as the consensus does.
#[tokio::test]
async fn strikes_snapshot_reads_the_latest_deadline_before_the_gate() {
    use keryx_consensus_core::collateral::SERVICE_SUSPENSION_DAA;

    let (ctx, _template, _spk) = suspension_fixture(false).await;
    let vp = ctx.consensus.virtual_processor().clone();
    let id = Hash::from_bytes([9; 32]);
    let pov = 2_000_000;
    let (older, newer) = (pov + 100, pov + 200);
    vp.service_suspended.write().insert(id, vec![older, newer]);
    assert_eq!(vp.service_strikes_snapshot(pov).suspended, vec![(id, newer)]);
    let only_older = newer - SERVICE_SUSPENSION_DAA - 1;
    assert!(vp.service_strikes_snapshot(only_older).suspended.is_empty());
}

fn suspension_config(finality: u64) -> keryx_consensus_core::config::Config {
    use keryx_consensus_core::config::params::ForkActivation;
    ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| {
            p.pom_activation = ForkActivation::always();
            p.pom_v3_activation = ForkActivation::always();
            p.exact_verification_activation = ForkActivation::always();
            p.ratio_verification_activation = ForkActivation::always();
            p.suspension_pov_activation = ForkActivation::always();
            p.finality_depth = finality;
        })
        .build()
}

/// Two suspensions of one identity recorded through the ledger both survive a restart.
#[tokio::test]
async fn two_recorded_suspensions_survive_a_restart() {
    use keryx_consensus_core::collateral::miner_key;
    use keryx_database::prelude::ConnBuilder;

    let config = suspension_config(20);
    let (db_lifetime, db) = keryx_database::create_temp_db!(ConnBuilder::default().with_files_limit(10));
    std::mem::forget(db_lifetime);
    let (sender, _receiver) = async_channel::unbounded();
    let mut ctx = TestContext::new(TestConsensus::with_db(db.clone(), &config, sender));
    let identity = miner_key(&ctx.miner_data.script_public_key);
    let mut queued = Vec::new();
    for i in 0..45 {
        ctx.build_block_template_row(i..i + 1).validate_and_insert_row().await.assert_valid_utxo_tip();
        if i == 4 || i == 10 {
            queued.push(ctx.consensus.virtual_processor().queue_test_suspension(identity));
        }
    }
    let recorded = ctx.consensus.virtual_processor().service_suspended.read().get(&identity).cloned().unwrap_or_default();
    assert_eq!(recorded.len(), 2, "both suspensions must be recorded: queued at {queued:?}");
    drop(ctx);

    let mut reopen = config.clone();
    reopen.process_genesis = false;
    let (sender, _receiver) = async_channel::unbounded();
    let ctx = TestContext::new(TestConsensus::with_db(db.clone(), &reopen, sender));
    assert_eq!(ctx.consensus.virtual_processor().service_suspended.read().get(&identity).cloned().unwrap_or_default(), recorded);
}

/// Queues a third strike on block X, optionally reorgs X away, then mines far past its start.
/// Returns whether the suspension got recorded.
async fn queued_suspension_recorded(reorg: bool) -> bool {
    use keryx_consensus_core::api::ConsensusApi;
    use keryx_consensus_core::collateral::miner_key;

    let config = suspension_config(20);
    let mut a = TestContext::new(TestConsensus::new(&config));
    let mut b = TestContext::new(TestConsensus::new(&config));
    let identity = miner_key(&a.miner_data.script_public_key);
    for i in 0..6u64 {
        a.simulated_time += a.consensus.params().target_time_per_block();
        let block = a.build_block_template(i, a.simulated_time).block.to_immutable();
        a.validate_and_insert_block(block.clone()).await;
        b.simulated_time = a.simulated_time;
        b.validate_and_insert_block(block).await;
    }

    a.simulated_time += a.consensus.params().target_time_per_block();
    let x = a.build_block_template(100, a.simulated_time).block.to_immutable();
    a.validate_and_insert_block(x.clone()).await;
    a.consensus.virtual_processor().queue_test_suspension(identity);

    if reorg {
        for k in 0..3u64 {
            b.simulated_time += b.consensus.params().target_time_per_block();
            let block = b.build_block_template(200 + k, b.simulated_time).block.to_immutable();
            b.validate_and_insert_block(block.clone()).await;
            a.simulated_time = a.simulated_time.max(b.simulated_time);
            a.validate_and_insert_block(block).await;
        }
        assert_eq!(a.consensus.get_sink(), b.consensus.get_sink(), "A must follow the heavier branch");
        assert_ne!(a.consensus.get_sink(), x.header.hash);
    }

    for i in 0..40u64 {
        a.build_block_template_row((300 + i) as usize..(301 + i) as usize).validate_and_insert_row().await.assert_valid_utxo_tip();
    }
    let recorded = a.consensus.virtual_processor().service_suspended.read().contains_key(&identity);
    recorded
}

/// A queued third strike on a block that a reorg removes is never recorded.
#[tokio::test]
async fn reorg_drops_a_queued_suspension_before_it_is_recorded() {
    assert!(queued_suspension_recorded(false).await, "without the reorg the suspension is recorded");
    assert!(!queued_suspension_recorded(true).await);
}

/// A suspended identity's blue merged as a non-selected parent is burned too.
#[tokio::test]
async fn suspended_non_selected_blue_is_burned() {
    use crate::model::stores::headers::HeaderStoreReader;
    use keryx_consensus_core::collateral::{SERVICE_SUSPENSION_DAA, miner_key};

    let config = suspension_config(80);
    let mut ctx = TestContext::new(TestConsensus::new(&config));
    for i in 0..5 {
        ctx.build_block_template_row(i..i + 1).validate_and_insert_row().await.assert_valid_utxo_tip();
    }
    let honest = ctx.miner_data.clone();
    let suspended = new_miner_data();
    let suspended_spk = suspended.script_public_key.clone();

    ctx.simulated_time += ctx.consensus.params().target_time_per_block();
    ctx.miner_data = suspended;
    let x1 = ctx.build_block_template(10, ctx.simulated_time).block.to_immutable();
    ctx.miner_data = honest;
    let h1 = ctx.build_block_template(11, ctx.simulated_time).block.to_immutable();
    ctx.validate_and_insert_block(h1).await;
    ctx.simulated_time += ctx.consensus.params().target_time_per_block();
    let h2 = ctx.build_block_template(12, ctx.simulated_time).block.to_immutable();
    let h2_hash = h2.header.hash;
    ctx.validate_and_insert_block(h2).await;
    ctx.validate_and_insert_block(x1.clone()).await;

    ctx.simulated_time += ctx.consensus.params().target_time_per_block();
    let control = ctx.build_block_template(13, ctx.simulated_time);
    assert!(control.block.header.direct_parents().contains(&x1.header.hash), "x1 must be merged");
    assert_eq!(control.block.header.direct_parents().len(), 2);
    assert!(pays(&control, &suspended_spk), "without a suspension x1's miner is paid");

    let vp = ctx.consensus.virtual_processor().clone();
    let sp_daa = vp.headers_store.get_daa_score(h2_hash).unwrap();
    vp.service_suspended.write().insert(miner_key(&suspended_spk), vec![sp_daa + SERVICE_SUSPENSION_DAA]);
    let burning = ctx.build_block_template(14, ctx.simulated_time);
    assert_eq!(burning.block.header.direct_parents(), control.block.header.direct_parents());
    assert!(!pays(&burning, &suspended_spk), "the suspended non-selected blue is still paid");
    let hash = burning.block.header.hash;
    ctx.validate_and_insert_block(burning.block.to_immutable()).await;
    assert_eq!(ctx.consensus.block_status(hash), BlockStatus::StatusUTXOValid);
}

/// The probation slices resolved with the ratio window match a direct sum over the chain blocks
/// whose daa lies in each slice, on the committed chain and on a deep side chain, with several
/// producers and merged parallel blocks so that chain index and daa diverge.
#[tokio::test]
async fn ratio_probation_slices_match_direct_sums() {
    use crate::model::stores::headers::HeaderStoreReader;
    use crate::model::stores::selected_chain::SelectedChainStoreReader;
    use crate::pipeline::virtual_processor::utxo_validation::ProductionWindowCtx;
    use keryx_consensus_core::coinbase::MinerData;
    use keryx_consensus_core::config::params::{ForkActivation, RATIO_PROBATION_SLICES};
    use keryx_consensus_core::tx::ScriptPublicKey;

    const WINDOW: u64 = 64;
    let config = ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| {
            p.pom_level_activation = ForkActivation::always();
            p.pom_v3_activation = ForkActivation::always();
            p.ratio_probation_activation = ForkActivation::always();
            p.ratio_reward_window_daa = WINDOW;
        })
        .build();
    let tc = TestConsensus::new(&config);
    let handles = tc.init();

    let producers: Vec<ScriptPublicKey> = (1..=5u8).map(|k| ScriptPublicKey::from_vec(0, vec![k; 3])).collect();
    let mut nonce = 0u64;
    let mut add = |hash: Hash, parents: Vec<Hash>| {
        nonce += 1;
        let spk = producers[(nonce % producers.len() as u64) as usize].clone();
        let md = MinerData::new(spk, keryx_inference::gen_opoi_extra_data(0));
        tc.validate_and_insert_block(tc.build_utxo_valid_block_with_parents(hash, parents, md, vec![]).to_immutable())
            .virtual_state_task
    };

    const MAIN: u64 = 7_200_000;
    const PAR: u64 = 7_250_000;
    const SIDE: u64 = 7_300_000;
    let main = |n: u64| Hash::from(MAIN + n);
    let side = |n: u64| Hash::from(SIDE + n);
    // Every third step two parallel blocks are merged by the next main block.
    let mut parent = config.genesis.hash;
    for n in 1..=200u64 {
        if n % 3 == 0 {
            let (a, b) = (Hash::from(PAR + 2 * n), Hash::from(PAR + 2 * n + 1));
            add(a, vec![parent]).await.unwrap();
            add(b, vec![parent]).await.unwrap();
            add(main(n), vec![a, b]).await.unwrap();
        } else {
            add(main(n), vec![parent]).await.unwrap();
        }
        parent = main(n);
    }
    // A long linear branch off main block 100: lighter than the main chain, so its tip stays off it.
    let fork = main(100);
    let mut parent = fork;
    for n in 1..=70u64 {
        add(side(n), vec![parent]).await.unwrap();
        parent = side(n);
    }

    let vp = tc.virtual_processor().clone();
    let slice = WINDOW / RATIO_PROBATION_SLICES;
    let daa = |h: Hash| vp.headers_store.get_daa_score(h).unwrap();
    let sum_over = |blocks: &[Hash], spk: &ScriptPublicKey, lo: u64, hi: u64| -> u64 {
        blocks
            .iter()
            .filter(|h| daa(**h) > lo && daa(**h) <= hi)
            .map(|h| vp.block_productions(*h).iter().filter(|(s, _)| s == spk).map(|(_, c)| *c).sum::<u64>())
            .sum()
    };

    let chain: Vec<Hash> = {
        let sc = vp.selected_chain_store.read();
        let (tip_idx, _) = sc.get_tip().unwrap();
        (1..=tip_idx).map(|i| sc.get_by_index(i).unwrap()).collect()
    };
    assert_eq!(chain.last(), Some(&main(200)), "the main chain must stay selected");
    let tip_idx = chain.len() as u64;
    assert!(daa(main(200)) > tip_idx + 50, "merged parallel blocks must spread daa away from the chain index");

    let check = |m_sp: Hash, own_chain: &[Hash], case_b: bool, slices_with_side: bool| {
        let (window, slices) = vp.production_window_ctxs(m_sp, 0, true);
        let (oldest, latest) = slices.expect("slices are resolved in the daa era");
        assert_eq!(matches!(window, ProductionWindowCtx::SideChain { .. }), case_b);
        if let (ProductionWindowCtx::SideChain { side_by_spk, .. }, true) = (&oldest, slices_with_side) {
            assert!(side_by_spk.values().any(|v| *v > 0), "the oldest slice must reach side blocks");
        }
        let top = daa(m_sp);
        let bottom = top - WINDOW;
        let mut olds = Vec::new();
        for spk in producers.iter() {
            let w = vp.windowed_production_with_ctx(spk, &window);
            assert_eq!(w, sum_over(own_chain, spk, bottom, top));
            let o = vp.windowed_production_with_ctx(spk, &oldest);
            let l = vp.windowed_production_with_ctx(spk, &latest);
            assert_eq!(o, sum_over(own_chain, spk, bottom, bottom + slice));
            assert_eq!(l, sum_over(own_chain, spk, top - slice, top));
            olds.push(o);
        }
        assert!(olds.iter().any(|v| *v > 0), "the oldest slice must carry production");
    };

    for n in [90u64, 120, 150, 199, 200] {
        check(main(n), &chain, false, false);
    }
    let fork_pos = chain.iter().position(|h| *h == fork).unwrap();
    let mut side_chain: Vec<Hash> = chain[..=fork_pos].to_vec();
    for n in 1..=70u64 {
        side_chain.push(side(n));
        // From 57 side blocks on, the oldest slice reaches above the fork.
        check(side(n), &side_chain, true, n >= 57);
    }

    tc.shutdown(handles);
}

/// Ratio bracket of B's last block, with the probation gate off or on.
async fn probation_bracket_of_last_block(probation: bool, continuous: bool) -> u64 {
    use crate::model::stores::virtual_state::VirtualStateStoreReader;
    use keryx_consensus_core::coinbase::MinerData;
    use keryx_consensus_core::config::params::ForkActivation;
    use keryx_consensus_core::tx::ScriptPublicKey;

    let config = ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| {
            p.pom_level_activation = ForkActivation::always();
            p.pom_v3_activation = ForkActivation::always();
            p.ratio_reward_activation = ForkActivation::always();
            p.ratio_reward_v3_activation = ForkActivation::never();
            p.coin_age_activation = ForkActivation::never();
            p.ratio_probation_activation = if probation { ForkActivation::always() } else { ForkActivation::never() };
            p.ratio_reward_window_daa = 64;
        })
        .build();
    let tc = TestConsensus::new(&config);
    let handles = tc.init();

    let a = ScriptPublicKey::from_vec(0, vec![0xa1; 3]);
    let b = ScriptPublicKey::from_vec(0, vec![0xb2; 3]);
    let mut parent = config.genesis.hash;
    for n in 1..=503u64 {
        let spk = if continuous || !(401..=500).contains(&n) { b.clone() } else { a.clone() };
        let hash = Hash::from(7_400_000 + n);
        let md = MinerData::new(spk, keryx_inference::gen_opoi_extra_data(0));
        tc.validate_and_insert_block(tc.build_utxo_valid_block_with_parents(hash, vec![parent], md, vec![]).to_immutable())
            .virtual_state_task
            .await
            .unwrap();
        parent = hash;
    }

    let vp = tc.virtual_processor().clone();
    let state = vp.virtual_stores.read().state.get().unwrap();
    let map = vp.ratio_bps_by_block(&state.ghostdag_data, &state.mergeset_non_daa, &state.mergeset_rewards, state.daa_score, &[], None);
    let bps = *map.get(&Hash::from(7_400_000 + 503)).expect("the last block is a rewarded blue of the virtual");
    tc.shutdown(handles);
    bps
}

/// The probation gate lowers a returning address's bracket and leaves a continuous producer's unchanged.
#[tokio::test]
async fn ratio_probation_lowers_the_bracket_of_a_returning_address_only() {
    let returning_off = probation_bracket_of_last_block(false, false).await;
    let returning_on = probation_bracket_of_last_block(true, false).await;
    assert!(returning_on < returning_off, "returning address: {returning_on} bps with probation, {returning_off} without");

    let continuous_off = probation_bracket_of_last_block(false, true).await;
    let continuous_on = probation_bracket_of_last_block(true, true).await;
    assert_eq!(continuous_on, continuous_off, "a continuous producer keeps its bracket");
}

/// The coin-age self-check runs on a snapshot in the background: commits go on while it runs, a
/// clean index raises no request, a divergent one requests a rebuild that the next commit performs,
/// and a request made stale by an intermediate rebuild is dropped.
#[tokio::test]
async fn coin_age_selfcheck_runs_in_background_and_requests_rebuild() {
    use crate::model::stores::age_buckets::AgeBuckets;
    use keryx_consensus_core::coinbase::MinerData;
    use keryx_consensus_core::config::params::ForkActivation;
    use keryx_database::prelude::ConnBuilder;
    use rocksdb::WriteBatch;
    use std::sync::atomic::Ordering;

    let config = ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| {
            p.coin_age_activation = ForkActivation::always();
        })
        .build();
    let (db_lifetime, db) = keryx_database::create_temp_db!(ConnBuilder::default().with_files_limit(10));
    let (sender, _receiver) = async_channel::unbounded();
    let tc = TestConsensus::with_db(db.clone(), &config, sender);
    std::mem::forget(db_lifetime);
    let handles = tc.init();

    let miner = ScriptPublicKey::from_vec(0, vec![0xc3; 3]);
    let add = |n: u64| {
        let md = MinerData::new(miner.clone(), keryx_inference::gen_opoi_extra_data(0));
        let parent = if n == 1 { config.genesis.hash } else { Hash::from(7_500_000 + n - 1) };
        tc.validate_and_insert_block(tc.build_utxo_valid_block_with_parents(Hash::from(7_500_000 + n), vec![parent], md, vec![]).to_immutable())
            .virtual_state_task
    };
    for n in 1..=10u64 {
        add(n).await.unwrap();
    }
    let vp = tc.virtual_processor().clone();
    let wait = || {
        for _ in 0..1_000 {
            if !vp.age_selfcheck_running.load(Ordering::Acquire) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("the background self-check did not finish");
    };
    let completed = || vp.age_selfcheck_completed.load(Ordering::Acquire);
    let requested = || vp.age_rebuild_requested.load(Ordering::Acquire);
    let generation = || vp.age_rebuild_generation.load(Ordering::Acquire);
    let inject_bogus = |byte: u8| {
        let mut batch = WriteBatch::default();
        vp.age_buckets_store.set_batch(&mut batch, &ScriptPublicKey::from_vec(0, vec![byte; 3]), AgeBuckets { b_mat: 7, b_imm: 0, a_imm: 0 }).unwrap();
        db.write(batch).unwrap();
    };

    // Commits go on while a check is held, a second check is skipped, and the held snapshot
    // does not see the later commits.
    vp.age_selfcheck_pause.store(true, Ordering::Release);
    assert!(vp.selfcheck_age_buckets_index());
    assert!(!vp.selfcheck_age_buckets_index(), "a second check while one runs is skipped");
    for n in 11..=13u64 {
        add(n).await.unwrap();
    }
    assert!(vp.age_selfcheck_running.load(Ordering::Acquire));
    vp.age_selfcheck_pause.store(false, Ordering::Release);
    wait();
    assert_eq!(completed(), 1, "the check ran to completion");
    assert_eq!(requested(), 0, "a clean index must not request a rebuild");

    // A divergent index requests a rebuild, performed by the next commit.
    inject_bogus(0xd4);
    let before = generation();
    assert!(vp.selfcheck_age_buckets_index());
    wait();
    assert_eq!(completed(), 2);
    assert_ne!(requested(), 0, "a divergent index must request a rebuild");
    add(14).await.unwrap();
    assert_eq!(requested(), 0, "the next commit consumes the request");
    assert_eq!(generation(), before + 1, "the next commit rebuilds once");
    assert!(!vp.age_buckets_store.collect().contains_key(&ScriptPublicKey::from_vec(0, vec![0xd4; 3])));

    // A request made stale by an intermediate rebuild is dropped.
    inject_bogus(0xe5);
    vp.age_selfcheck_pause.store(true, Ordering::Release);
    assert!(vp.selfcheck_age_buckets_index());
    vp.rebuild_age_buckets_index();
    let after_manual = generation();
    vp.age_selfcheck_pause.store(false, Ordering::Release);
    wait();
    assert_ne!(requested(), 0);
    add(15).await.unwrap();
    assert_eq!(requested(), 0);
    assert_eq!(generation(), after_manual, "a stale request does not trigger another rebuild");

    tc.shutdown(handles);
}

fn inactivity_shortcut_config() -> keryx_consensus_core::config::Config {
    ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| {
            p.finality_depth = 2;
            p.toccata_activation = ForkActivation::always();
        })
        .build()
}

/// Blocks with `bs <= finality_depth` have no resolvable shortcut yet;
/// the recorded `inactivity_shortcut_block` clamps to genesis, which folds
/// to `ZERO_HASH` via `inactivity_shortcut()` and seeds forward walks
/// correctly once descendants cross `bs = finality_depth + 1`.
#[tokio::test]
async fn inactivity_shortcut_block_clamps_to_genesis_within_finality_depth() {
    let config = inactivity_shortcut_config();
    let mut ctx = TestContext::new(TestConsensus::new(&config));
    let finality_depth = config.finality_depth();
    assert_eq!(finality_depth, 2);

    let mut chain = vec![config.genesis.hash];
    for _ in 0..2 {
        ctx.build_block_template_row(0..1).validate_and_insert_row().await;
        chain.push(ctx.consensus.get_sink());
    }

    for hash in chain.iter().copied().skip(1) {
        let header = ctx.consensus.get_header(hash).unwrap();
        assert!(header.blue_score <= finality_depth);
        let meta = ctx.consensus.smt_block_metadata(hash);
        assert_eq!(meta.inactivity_shortcut_block(), config.genesis.hash, "bs={}", header.blue_score);
    }
}

/// Tip at `bs = finality_depth + 4` records the chain block at
/// `bs = target_bs = tip_bs - finality_depth - 1` as its
/// inactivity_shortcut block hash.
#[tokio::test]
async fn inactivity_shortcut_resolves_to_chain_block_at_target_bs() {
    let config = inactivity_shortcut_config();
    let mut ctx = TestContext::new(TestConsensus::new(&config));
    let finality_depth = config.finality_depth();

    let mut chain = Vec::new();
    for _ in 0..6 {
        ctx.build_block_template_row(0..1).validate_and_insert_row().await;
        chain.push(ctx.consensus.get_sink());
    }

    let tip = *chain.last().unwrap();
    let tip_header = ctx.consensus.get_header(tip).unwrap();
    assert_eq!(tip_header.blue_score, 6);
    let target_bs = tip_header.blue_score - finality_depth - 1; // = 3

    let expected_block = *chain.iter().find(|h| ctx.consensus.get_header(**h).unwrap().blue_score == target_bs).unwrap();
    let recorded = ctx.consensus.smt_block_metadata(tip).inactivity_shortcut_block();
    assert_eq!(recorded, expected_block);
}

/// Consecutive chain blocks: the inactivity_shortcut advances by one chain
/// block per parent-to-child step, since `target_bs` grows in lockstep with
/// `blue_score` on a no-merge chain.
#[tokio::test]
async fn inactivity_shortcut_advances_one_block_per_chain_step() {
    let config = inactivity_shortcut_config();
    let mut ctx = TestContext::new(TestConsensus::new(&config));

    let mut chain = vec![config.genesis.hash];
    for _ in 0..6 {
        ctx.build_block_template_row(0..1).validate_and_insert_row().await;
        chain.push(ctx.consensus.get_sink());
    }

    for (i, hash) in chain.iter().copied().enumerate().skip(4) {
        let expected = chain[i - 3];
        assert_eq!(ctx.consensus.smt_block_metadata(hash).inactivity_shortcut_block(), expected, "block index {i}");
    }
}
