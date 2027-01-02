#[cfg(test)]
#[allow(clippy::arithmetic_side_effects)]
mod tests {
    use crate::{
        MiningCounters,
        block_template::{builder::BlockTemplateBuilder, policy::Policy},
        errors::{MiningManagerError, MiningManagerResult},
        manager::MiningManager,
        mempool::{
            config::{Config, DEFAULT_MINIMUM_RELAY_TRANSACTION_FEE, MINIMUM_FLAT_TX_FEE_SOMPI},
            errors::RuleError,
            model::frontier::selectors::TakeAllSelector,
            tx::{Orphan, Priority, RbfPolicy},
        },
        model::{tx_insert::TransactionInsertion, tx_query::TransactionQuery},
        testutils::consensus_mock::ConsensusMock,
    };
    use itertools::Itertools;
    use keryx_addresses::{Address, Prefix, Version};
    use keryx_consensus_core::{
        api::ConsensusApi,
        block::TemplateBuildMode,
        coinbase::MinerData,
        config::{
            constants::consensus::{DEFAULT_GAS_PER_LANE_LIMIT, DEFAULT_LANES_PER_BLOCK_LIMIT},
            params::ForkActivation,
        },
        constants::{MAX_TX_IN_SEQUENCE_NUM, SOMPI_PER_KASPA, TX_VERSION},
        errors::tx::TxRuleError,
        mass::{BlockLaneLimits, BlockMassLimits, NonContextualMasses, transaction_estimated_serialized_size},
        subnets::{SUBNETWORK_ID_COINBASE, SUBNETWORK_ID_NATIVE},
        tx::{
            MutableTransaction, ScriptPublicKey, Transaction, TransactionId, TransactionInput, TransactionOutpoint, TransactionOutput,
            UtxoEntry, scriptvec,
        },
    };
    use keryx_hashes::Hash;
    use keryx_mining_errors::mempool::RuleResult;
    use keryx_txscript::{
        pay_to_address_script, pay_to_script_hash_signature_script,
        test_helpers::{create_transaction, create_transaction_with_change, op_true_script},
    };
    use keryx_utils::mem_size::MemSizeEstimator;
    use std::{iter::once, sync::Arc};
    use tokio::sync::mpsc::{error::TryRecvError, unbounded_channel};

    const TARGET_TIME_PER_BLOCK: u64 = 1_000;
    const MAX_BLOCK_MASS: u64 = 500_000;
    const BLOCK_LANE_LIMITS: BlockLaneLimits =
        BlockLaneLimits { lanes_per_block: DEFAULT_LANES_PER_BLOCK_LIMIT, gas_per_lane: DEFAULT_GAS_PER_LANE_LIMIT };

    fn default_mining_manager() -> MiningManager {
        new_mining_manager(Arc::new(MiningCounters::default()))
    }

    fn new_mining_manager(counters: Arc<MiningCounters>) -> MiningManager {
        MiningManager::new(
            TARGET_TIME_PER_BLOCK,
            false,
            BlockMassLimits::with_shared_limit(MAX_BLOCK_MASS),
            ForkActivation::never(),
            BLOCK_LANE_LIMITS,
            None,
            counters,
        )
    }

    // test_validate_and_insert_transaction verifies that valid transactions were successfully inserted into the mempool.
    #[test]
    fn test_validate_and_insert_transaction() {
        const TX_COUNT: u32 = 10;

        for (priority, orphan, rbf_policy) in all_priority_orphan_rbf_policy_combinations() {
            let consensus = Arc::new(ConsensusMock::new());
            let mining_manager = default_mining_manager();
            let transactions_to_insert = (0..TX_COUNT).map(|i| create_transaction_with_utxo_entry(i, 0)).collect::<Vec<_>>();
            for transaction in transactions_to_insert.iter() {
                let result = into_mempool_result(mining_manager.validate_and_insert_mutable_transaction(
                    consensus.as_ref(),
                    transaction.clone(),
                    priority,
                    orphan,
                    rbf_policy,
                ));
                match rbf_policy {
                    RbfPolicy::Forbidden | RbfPolicy::Allowed => {
                        assert!(result.is_ok(), "({priority:?}, {orphan:?}, {rbf_policy:?}) inserting a valid transaction failed");
                    }
                    RbfPolicy::Mandatory => {
                        assert!(
                            result.is_err(),
                            "({priority:?}, {orphan:?}, {rbf_policy:?}) replacing a valid transaction without replacement in mempool should fail"
                        );
                        let err = result.unwrap_err();
                        assert_eq!(
                            RuleError::RejectRbfNoDoubleSpend,
                            err,
                            "({priority:?}, {orphan:?}, {rbf_policy:?}) wrong error: expected {} got: {}",
                            RuleError::RejectRbfNoDoubleSpend,
                            err,
                        );
                    }
                }
            }

            // The UtxoEntry was filled manually for those transactions, so the transactions won't be considered orphans.
            // Therefore, all the transactions expected to be contained in the mempool if replace by fee policy allowed it.
            let (transactions_from_pool, _) = mining_manager.get_all_transactions(TransactionQuery::TransactionsOnly);
            let transactions_inserted = match rbf_policy {
                RbfPolicy::Forbidden | RbfPolicy::Allowed => transactions_to_insert.clone(),
                RbfPolicy::Mandatory => {
                    vec![]
                }
            };
            assert_eq!(
                transactions_inserted.len(),
                transactions_from_pool.len(),
                "({priority:?}, {orphan:?}, {rbf_policy:?}) wrong number of transactions in mempool: expected: {}, got: {}",
                transactions_inserted.len(),
                transactions_from_pool.len()
            );
            transactions_inserted.iter().for_each(|tx_to_insert| {
                let found_exact_match = transactions_from_pool.contains(tx_to_insert);
                let tx_from_pool = transactions_from_pool.iter().find(|tx_from_pool| tx_from_pool.id() == tx_to_insert.id());
                let found_transaction_id = tx_from_pool.is_some();
                if found_transaction_id && !found_exact_match {
                    let tx = tx_from_pool.unwrap();
                    assert_eq!(
                        tx_to_insert.calculated_fee.unwrap(),
                        tx.calculated_fee.unwrap(),
                        "({priority:?}, {orphan:?}, {rbf_policy:?}) wrong fee in transaction {}: expected: {}, got: {}",
                        tx.id(),
                        tx_to_insert.calculated_fee.unwrap(),
                        tx.calculated_fee.unwrap()
                    );
                    assert_eq!(
                        tx_to_insert.calculated_non_contextual_masses.unwrap(),
                        tx.calculated_non_contextual_masses.unwrap(),
                        "({priority:?}, {orphan:?}, {rbf_policy:?}) wrong mass in transaction {}: expected: {}, got: {}",
                        tx.id(),
                        tx_to_insert.calculated_non_contextual_masses.unwrap(),
                        tx.calculated_non_contextual_masses.unwrap()
                    );
                }
                assert!(
                    found_exact_match,
                    "({priority:?}, {orphan:?}, {rbf_policy:?}) missing transaction {} in the mempool, no exact match",
                    tx_to_insert.id()
                );
            });

            // The parent's transaction was inserted into the consensus, so we want to verify that
            // the child transaction is not considered an orphan and inserted into the mempool.
            let transaction_not_an_orphan = create_child_and_parent_txs_and_add_parent_to_consensus(&consensus);
            let result = mining_manager.validate_and_insert_transaction(
                consensus.as_ref(),
                transaction_not_an_orphan.clone(),
                priority,
                orphan,
                RbfPolicy::Forbidden,
            );
            assert!(
                result.is_ok(),
                "({priority:?}, {orphan:?}, {rbf_policy:?}) inserting the child transaction {} into the mempool failed",
                transaction_not_an_orphan.id()
            );
            let (transactions_from_pool, _) = mining_manager.get_all_transactions(TransactionQuery::TransactionsOnly);
            assert!(
                contained_by(transaction_not_an_orphan.id(), &transactions_from_pool),
                "({priority:?}, {orphan:?}, {rbf_policy:?}) missing transaction {} in the mempool",
                transaction_not_an_orphan.id()
            );
        }
    }

    /// A child naming an output its mempool parent does not have is rejected, alone or in a batch.
    #[test]
    fn test_reject_missing_output_of_a_mempool_parent() {
        let consensus = Arc::new(ConsensusMock::new());
        let mining_manager = MiningManager::new(
            TARGET_TIME_PER_BLOCK,
            true,
            BlockMassLimits::with_shared_limit(MAX_BLOCK_MASS),
            ForkActivation::never(),
            BLOCK_LANE_LIMITS,
            None,
            Arc::new(MiningCounters::default()),
        );
        let parent = create_transaction_with_utxo_entry(0, 0);
        let parent_id = parent.id();
        let outputs = parent.tx.outputs.clone();
        let insert = |tx: MutableTransaction| {
            into_mempool_result(mining_manager.validate_and_insert_mutable_transaction(
                consensus.as_ref(),
                tx,
                Priority::Low,
                Orphan::Allowed,
                RbfPolicy::Forbidden,
            ))
        };
        insert(parent).expect("the parent is valid");

        let child = |index: u32| {
            let input = TransactionInput::new(TransactionOutpoint::new(parent_id, index), vec![], MAX_TX_IN_SEQUENCE_NUM, 1);
            Transaction::new(TX_VERSION, vec![input], outputs.clone(), 0, SUBNETWORK_ID_NATIVE, 0, vec![])
        };
        for index in [outputs.len() as u32, u32::MAX] {
            let result = insert(MutableTransaction::from_tx(child(index)));
            assert_eq!(result.err(), Some(RuleError::RejectImpossibleOutpoint), "index {index}");
            let batch = mining_manager.validate_and_insert_transaction_batch(
                consensus.as_ref(),
                vec![child(index)],
                Priority::Low,
                Orphan::Allowed,
                RbfPolicy::Forbidden,
            );
            assert!(batch.into_iter().all(|r| r.is_err()), "index {index}");
        }
        let (transactions, orphans) = mining_manager.get_all_transactions(TransactionQuery::All);
        assert_eq!((transactions.len(), orphans.len()), (1, 0));
    }

    #[test]
    fn test_reject_coinbase_transaction() {
        let consensus = ConsensusMock::new();
        // Coinbase transactions must be rejected even when non-standard transactions are allowed.
        let mining_manager = MiningManager::new(
            TARGET_TIME_PER_BLOCK,
            true,
            BlockMassLimits::with_shared_limit(MAX_BLOCK_MASS),
            ForkActivation::never(),
            BLOCK_LANE_LIMITS,
            None,
            Arc::new(MiningCounters::default()),
        );
        let transaction = Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_COINBASE, 0, vec![]);
        let transaction_id = transaction.id();

        let result = into_mempool_result(mining_manager.validate_and_insert_transaction(
            &consensus,
            transaction,
            Priority::Low,
            Orphan::Allowed,
            RbfPolicy::Allowed,
        ));

        assert_eq!(result, Err(RuleError::RejectCoinbase(transaction_id)));
        assert!(mining_manager.get_transaction(&transaction_id, TransactionQuery::All).is_none());
    }

    /// test_simulated_error_in_consensus verifies that a predefined result is actually
    /// returned by the consensus mock as expected when the mempool tries to validate and
    /// insert a transaction.
    /// Private inference: an AiResponse carrying an inline (sealed) body is admitted only from a
    /// responder its request was sealed to, and only while that request is pending — here in the
    /// mempool's own index (the consensus mock knows no ledger). Body-less responses are unaffected.
    #[test]
    fn test_private_response_body_admission() {
        use keryx_consensus_core::collateral::responder_signature_message;
        use keryx_consensus_core::subnets::{SUBNETWORK_ID_AI_REQUEST, SUBNETWORK_ID_AI_RESPONSE};
        use keryx_inference::{AiResponder, AiResponsePayload, seal_request};
        use secp256k1::{Keypair, Message, SECP256K1};

        fn escrow(seed: u8) -> Keypair {
            Keypair::from_seckey_slice(SECP256K1, &[seed; 32]).unwrap()
        }

        fn signed_response(keypair: &Keypair, request_hash: [u8; 32], body: Option<Vec<u8>>) -> Transaction {
            let mut resp = AiResponsePayload::new(request_hash, 1, [0x12u8; 34], 1);
            if let Some(body) = body {
                resp = resp.with_private_body(body);
            }
            let sig = keypair.sign_schnorr(Message::from_digest(responder_signature_message(&resp.signed_bytes())));
            resp.responder = Some(AiResponder { escrow_pubkey: keypair.x_only_public_key().0.serialize(), signature: *sig.as_ref() });
            Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_RESPONSE, 0, resp.serialize())
        }

        let consensus = Arc::new(ConsensusMock::new());
        let counters = Arc::new(MiningCounters::default());
        let mining_manager = new_mining_manager(counters);
        let insert = |tx: Transaction| {
            into_mempool_result(mining_manager.validate_and_insert_transaction(
                consensus.as_ref(),
                tx,
                Priority::Low,
                Orphan::Allowed,
                RbfPolicy::Forbidden,
            ))
        };

        let named = escrow(1);
        let stranger = escrow(2);
        let late = escrow(3);
        let named_key = named.x_only_public_key().0.serialize();
        let body = vec![0xAB; 64];

        // The request the responses answer: a funded transaction turned into a private AiRequest
        // sealed to `named` alone.
        let (payload, _secret) = seal_request([0xAA; 32], 64, 1, 1, b"a prompt nobody else may read", &[named_key]).unwrap();
        // The 1 KRX funding entry of the fixture, spent with the 0.3 KRX flat minimum fee the
        // mempool enforces on every fee-paying transaction.
        let funded = create_transaction_with_utxo_entry(77, 0);
        let mut tx = funded.tx.as_ref().clone();
        tx.subnetwork_id = SUBNETWORK_ID_AI_REQUEST;
        tx.payload = payload.serialize();
        tx.outputs[0].value = SOMPI_PER_KASPA - keryx_inference::MIN_AI_REQUEST_PRIORITY_FEE;
        tx.finalize();
        let mut request = MutableTransaction::from_tx(tx);
        request.entries = funded.entries.clone();
        let request_hash = request.id().as_bytes();

        // Nothing pending: a body-carrying response is refused, whoever signs it.
        assert_eq!(insert(signed_response(&named, request_hash, Some(body.clone()))), Err(RuleError::RejectAiResponseBody(hex::encode(request_hash))));

        // The request enters the mempool, so its recipients are known here.
        into_mempool_result(mining_manager.validate_and_insert_mutable_transaction(
            consensus.as_ref(),
            request.clone(),
            Priority::Low,
            Orphan::Allowed,
            RbfPolicy::Forbidden,
        ))
        .unwrap();
        assert_eq!(insert(signed_response(&stranger, request_hash, Some(body.clone()))), Err(RuleError::RejectAiResponseBody(hex::encode(request_hash))));
        // A body-less answer from anyone is still admitted (the ledger, not the mempool, decides credit).
        insert(signed_response(&stranger, request_hash, None)).unwrap();
        // The named responder's sealed answer is admitted.
        insert(signed_response(&named, request_hash, Some(body.clone()))).unwrap();
        // Under the ledger rule, a request still in the mempool admits its named responders only.
        consensus.set_response_rule(true);
        assert_eq!(insert(signed_response(&late, request_hash, None)), Err(RuleError::RejectAiResponseNotAwaited(hex::encode(request_hash))));
        consensus.set_response_rule(false);

        // Once the request leaves the mempool (mined), the mempool index forgets it; with no ledger
        // behind the mock, a later body-carrying answer is refused again.
        let block = build_block_transactions(once(request.tx.as_ref()));
        mining_manager.handle_new_block_transactions(consensus.as_ref(), 2, &block).unwrap();
        assert_eq!(insert(signed_response(&late, request_hash, Some(body))), Err(RuleError::RejectAiResponseBody(hex::encode(request_hash))));

        // Under the ledger rule, a response counts only while the ledger still takes it.
        consensus.set_response_rule(true);
        let (fresh, armed) = ([0x33u8; 32], [0x34u8; 32]);
        let late_key = late.x_only_public_key().0.serialize();
        // A request a block just carried is not in the ledger yet: its answers still enter.
        insert(signed_response(&late, request_hash, None)).unwrap();
        assert_eq!(insert(signed_response(&late, fresh, None)), Err(RuleError::RejectAiResponseNotAwaited(hex::encode(fresh))));
        consensus.set_unarmed_request(fresh);
        insert(signed_response(&late, fresh, None)).unwrap();
        consensus.await_response(armed, late_key, 10);
        insert(signed_response(&late, armed, None)).unwrap();
        assert_eq!(insert(signed_response(&stranger, armed, None)), Err(RuleError::RejectAiResponseNotAwaited(hex::encode(armed))));

        // Held under the draw rule, even a request a block just carried only takes drawn answers.
        consensus.set_drawn_request(request_hash);
        let drawn = escrow(5);
        assert_eq!(insert(signed_response(&drawn, request_hash, None)), Err(RuleError::RejectAiResponseNotAwaited(hex::encode(request_hash))));
        consensus.await_response(request_hash, drawn.x_only_public_key().0.serialize(), 10);
        insert(signed_response(&drawn, request_hash, None)).unwrap();
    }

    /// Openings are admitted only for a response awaiting one, signed by its escrow key, one per
    /// piece of a response, feeless, up to the largest opening body.
    #[test]
    fn test_ai_opening_admission() {
        use keryx_consensus_core::collateral::opening_signature_message;
        use keryx_consensus_core::subnets::SUBNETWORK_ID_AI_OPENING;
        use keryx_verifiable_inference::opening::{MAX_BODY_LEN, VERSION, VERSION_ATTN, VERSION_RECUR};
        use secp256k1::{Keypair, Message, SECP256K1};

        fn opening(keypair: &Keypair, response_txid: [u8; 32], body_len: usize, tamper: bool) -> Transaction {
            piece(keypair, response_txid, body_len, tamper, VERSION)
        }

        fn piece(keypair: &Keypair, response_txid: [u8; 32], body_len: usize, tamper: bool, version: u8) -> Transaction {
            let mut body = vec![0u8; body_len];
            body[0] = version;
            body[1..33].copy_from_slice(&response_txid);
            let sig = keypair.sign_schnorr(Message::from_digest(opening_signature_message(&body)));
            let mut payload = body;
            payload.extend_from_slice(&keypair.x_only_public_key().0.serialize());
            payload.extend_from_slice(sig.as_ref());
            if tamper {
                payload[40] ^= 1;
            }
            Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_OPENING, 0, payload)
        }

        let consensus = Arc::new(ConsensusMock::new());
        let counters = Arc::new(MiningCounters::default());
        let mining_manager = new_mining_manager(counters);
        let insert = |tx: Transaction| {
            into_mempool_result(mining_manager.validate_and_insert_transaction(
                consensus.as_ref(),
                tx,
                Priority::Low,
                Orphan::Allowed,
                RbfPolicy::Forbidden,
            ))
        };
        let miner = Keypair::from_seckey_slice(SECP256K1, &[1u8; 32]).unwrap();
        let other = Keypair::from_seckey_slice(SECP256K1, &[2u8; 32]).unwrap();
        let (a, b) = ([0xA1u8; 32], [0xB2u8; 32]);
        let not_awaited = |t: [u8; 32]| Err(RuleError::RejectAiOpeningNotAwaited(hex::encode(t)));

        assert_eq!(insert(opening(&miner, a, 64, false)), not_awaited(a));
        consensus.await_opening(a, miner.x_only_public_key().0.serialize());
        consensus.await_opening(b, miner.x_only_public_key().0.serialize());
        assert_eq!(insert(opening(&other, a, 64, false)), not_awaited(a));
        assert_eq!(insert(opening(&miner, a, 64, true)), not_awaited(a));
        insert(opening(&miner, a, 64, false)).unwrap();
        assert_eq!(insert(opening(&miner, a, 65, false)), Err(RuleError::RejectDuplicateAiOpening(hex::encode(a))));
        insert(piece(&miner, a, 66, false, VERSION_ATTN)).unwrap();
        insert(piece(&miner, a, 67, false, VERSION_RECUR)).unwrap();
        assert_eq!(insert(piece(&miner, a, 68, false, VERSION_ATTN)), Err(RuleError::RejectDuplicateAiOpening(hex::encode(a))));
        insert(opening(&miner, b, MAX_BODY_LEN, false)).unwrap();

        let phase = |keypair: &Keypair, response_txid: [u8; 32], path: Vec<u64>, filler: u8| {
            let mut body = keryx_verifiable_inference::opening::AttnOpening { response_txid, path, partials: vec![filler; 8], ..Default::default() }.encode();
            let sig = keypair.sign_schnorr(Message::from_digest(opening_signature_message(&body)));
            body.extend_from_slice(&keypair.x_only_public_key().0.serialize());
            body.extend_from_slice(sig.as_ref());
            Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_OPENING, 0, body)
        };
        let c = [0xC3u8; 32];
        consensus.await_opening(c, miner.x_only_public_key().0.serialize());
        assert_eq!(insert(phase(&miner, c, vec![], 1)), not_awaited(c), "no attention phase awaited");
        consensus.await_attention_path(c, vec![]);
        insert(phase(&miner, c, vec![], 1)).unwrap();
        assert_eq!(insert(phase(&miner, c, vec![2], 2)), not_awaited(c), "a path not drawn yet");
        consensus.await_attention_path(c, vec![2]);
        insert(phase(&miner, c, vec![2], 2)).unwrap();
        assert_eq!(insert(phase(&miner, c, vec![3], 3)), not_awaited(c), "another child");
        assert_eq!(insert(phase(&miner, c, vec![2], 4)), Err(RuleError::RejectDuplicateAiOpening(hex::encode(c))));

        let d = [0xD4u8; 32];
        consensus.await_opening(d, miner.x_only_public_key().0.serialize());
        consensus.await_attention_path(d, vec![]);
        consensus.await_pieces(d, 1);
        assert_eq!(insert(phase(&miner, d, vec![], 5)), not_awaited(d), "an audit without attention takes no attention phase");
        assert_eq!(insert(piece(&miner, d, 69, false, VERSION_RECUR)), not_awaited(d), "nor a recurrent piece");
        insert(opening(&miner, d, 70, false)).unwrap();
        let e = [0xE5u8; 32];
        consensus.await_opening(e, miner.x_only_public_key().0.serialize());
        consensus.await_pieces(e, 2 | 4);
        assert_eq!(insert(opening(&miner, e, 71, false)), not_awaited(e), "a proven trace piece is not taken again");
        insert(piece(&miner, e, 72, false, VERSION_RECUR)).unwrap();
    }

    /// An awaited opening leads the template even when paying transactions fill the block.
    #[test]
    fn test_awaited_opening_leads_the_template() {
        use keryx_consensus_core::collateral::opening_signature_message;
        use keryx_consensus_core::subnets::SUBNETWORK_ID_AI_OPENING;
        use keryx_verifiable_inference::opening::{MAX_BODY_LEN, VERSION};
        use secp256k1::{Keypair, Message, SECP256K1};

        let consensus = Arc::new(ConsensusMock::new());
        let counters = Arc::new(MiningCounters::default());
        let mining_manager = new_mining_manager(counters);
        let insert = |tx: Transaction| {
            into_mempool_result(mining_manager.validate_and_insert_transaction(
                consensus.as_ref(),
                tx,
                Priority::Low,
                Orphan::Allowed,
                RbfPolicy::Forbidden,
            ))
        };

        let miner = Keypair::from_seckey_slice(SECP256K1, &[1u8; 32]).unwrap();
        let response_txid = [0xA1u8; 32];
        consensus.await_opening(response_txid, miner.x_only_public_key().0.serialize());
        let mut body = vec![0u8; MAX_BODY_LEN];
        body[0] = VERSION;
        body[1..33].copy_from_slice(&response_txid);
        let sig = miner.sign_schnorr(Message::from_digest(opening_signature_message(&body)));
        let mut payload = body;
        payload.extend_from_slice(&miner.x_only_public_key().0.serialize());
        payload.extend_from_slice(sig.as_ref());
        let opening = Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_OPENING, 0, payload);
        insert(opening.clone()).unwrap();

        let (parent_txs, _) = create_arrays_of_parent_and_children_transactions(&consensus, 2000);
        for tx in parent_txs {
            insert(tx).unwrap();
        }
        for _ in 0..20 {
            let selected = mining_manager.build_selector(consensus.as_ref()).select_transactions();
            assert_eq!(selected[0].id(), opening.id());
            assert_eq!(selected.iter().filter(|tx| tx.id() == opening.id()).count(), 1);
            assert!(selected.len() > 1, "paying transactions fill the remaining room");
        }

        consensus.clear_awaited_opening(&response_txid);
        let selected = mining_manager.build_selector(consensus.as_ref()).select_transactions();
        assert!(!contained_by(opening.id(), &selected), "fee selection alone leaves the opening out");
    }

    /// Request parts are admitted once their request is known, lead a template one at a time once
    /// the ledger misses them, and leave the mempool with their use.
    #[test]
    fn test_request_parts_follow_their_request() {
        use keryx_consensus_core::subnets::{SUBNETWORK_ID_AI_REQUEST, SUBNETWORK_ID_AI_REQUEST_PART, SUBNETWORK_ID_COINBASE};
        use keryx_inference::{AiRequestPart, escrow_pubkey_of, seal_request_in_parts};

        let consensus = Arc::new(ConsensusMock::new());
        let mining_manager = new_mining_manager(Arc::new(MiningCounters::default()));
        let insert = |tx: Transaction| {
            into_mempool_result(mining_manager.validate_and_insert_transaction(
                consensus.as_ref(),
                tx,
                Priority::Low,
                Orphan::Allowed,
                RbfPolicy::Forbidden,
            ))
        };
        let key = escrow_pubkey_of(&[7u8; 32]).unwrap();
        let (payload, parts, _) = seal_request_in_parts([5; 32], 64, 1, 1, &vec![b'p'; 80_000], 80_000, &[key]).unwrap();
        let request = Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_REQUEST, 0, payload.serialize());
        let hash = request.id().as_bytes();
        let part = |index: u8, data: &[u8]| {
            let payload = AiRequestPart { request_txid: hash, index, data: data.to_vec() }.serialize();
            Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_REQUEST_PART, 0, payload)
        };
        let txs: Vec<Transaction> = parts.iter().enumerate().map(|(i, data)| part(i as u8, data)).collect();
        assert_eq!(txs.len(), 3);
        let refused = |tx: &Transaction| Err(RuleError::RejectAiRequestPartNotAwaited(tx.id()));
        assert_eq!(insert(txs[0].clone()), refused(&txs[0]), "unknown request");

        // A block carries the request; the ledger does not hold it yet.
        let coinbase = Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_COINBASE, 0, vec![]);
        mining_manager.handle_new_block_transactions(consensus.as_ref(), 10, &[coinbase.clone(), request]).unwrap();
        let swapped = part(1, &parts[0]);
        assert_eq!(insert(swapped.clone()), refused(&swapped), "not the bytes the request commits to");
        for tx in txs.iter() {
            insert(tx.clone()).unwrap();
        }
        let (_, mass) = mining_manager.mempool_leads(consensus.as_ref());
        assert_eq!(mass, 0, "no part leads before the ledger holds the request");

        consensus.set_missing_parts(hash, vec![0, 2]);
        let mut seen = std::collections::HashSet::new();
        for _ in 0..64 {
            let (leads, _) = mining_manager.mempool_leads(consensus.as_ref());
            assert_eq!(leads.len(), 1);
            seen.insert(leads[0].id());
        }
        assert_eq!(seen, [txs[0].id(), txs[2].id()].into());
        mining_manager.expire_low_priority_transactions(consensus.as_ref());
        assert_eq!(insert(txs[1].clone()), refused(&txs[1]), "the accepted part left the mempool");

        // A part a block carried is refused for a while, then admitted again if still missing.
        mining_manager.handle_new_block_transactions(consensus.as_ref(), 20, &[coinbase.clone(), txs[0].clone()]).unwrap();
        consensus.set_virtual_daa_score(20);
        assert_eq!(insert(txs[0].clone()), Err(RuleError::RejectAlreadyAccepted(txs[0].id())));
        consensus.set_virtual_daa_score(120);
        insert(txs[0].clone()).unwrap();
    }

    /// Awaited responses lead the template by deadline, within their share of the block mass.
    #[test]
    fn test_awaited_responses_lead_the_template() {
        use keryx_consensus_core::collateral::responder_signature_message;
        use keryx_consensus_core::subnets::SUBNETWORK_ID_AI_RESPONSE;
        use keryx_inference::{AiResponder, AiResponsePayload};
        use secp256k1::{Keypair, Message, SECP256K1};

        let consensus = Arc::new(ConsensusMock::new());
        let counters = Arc::new(MiningCounters::default());
        let mining_manager = new_mining_manager(counters);
        let insert = |tx: Transaction| {
            into_mempool_result(mining_manager.validate_and_insert_transaction(
                consensus.as_ref(),
                tx,
                Priority::Low,
                Orphan::Allowed,
                RbfPolicy::Forbidden,
            ))
        };
        let response = |seed: u8, request_hash: [u8; 32]| {
            let keypair = Keypair::from_seckey_slice(SECP256K1, &[seed; 32]).unwrap();
            let mut resp = AiResponsePayload::new(request_hash, 1, [0x12u8; 34], 1);
            let sig = keypair.sign_schnorr(Message::from_digest(responder_signature_message(&resp.signed_bytes())));
            let escrow_pubkey = keypair.x_only_public_key().0.serialize();
            resp.responder = Some(AiResponder { escrow_pubkey, signature: *sig.as_ref() });
            (Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_RESPONSE, 0, resp.serialize()), escrow_pubkey)
        };

        let request_hash = [0x5Au8; 32];
        let (late, late_key) = response(1, request_hash);
        let (soon, soon_key) = response(2, request_hash);
        let (idle, _) = response(3, request_hash);
        for tx in [late.clone(), soon.clone(), idle.clone()] {
            insert(tx).unwrap();
        }
        consensus.await_response(request_hash, late_key, 50);
        consensus.await_response(request_hash, soon_key, 10);

        let (parent_txs, _) = create_arrays_of_parent_and_children_transactions(&consensus, 4000);
        for tx in parent_txs {
            insert(tx).unwrap();
        }

        let selected = mining_manager.build_selector(consensus.as_ref()).select_transactions();
        assert_eq!(selected[0].id(), soon.id());
        assert_eq!(selected[1].id(), late.id());
        assert!(!contained_by(idle.id(), &selected), "a response no audit awaits gets no room");

        consensus.clear_awaited_response(request_hash, soon_key);
        consensus.clear_awaited_response(request_hash, late_key);
        let selected = mining_manager.build_selector(consensus.as_ref()).select_transactions();
        assert!(!contained_by(soon.id(), &selected) && !contained_by(late.id(), &selected), "fee selection alone leaves them out");
    }

    /// A response more urgent than the opening that cannot share its block leads instead.
    #[test]
    fn test_an_urgent_response_goes_before_a_heavy_opening() {
        use keryx_consensus_core::collateral::{opening_signature_message, responder_signature_message};
        use keryx_consensus_core::subnets::{SUBNETWORK_ID_AI_OPENING, SUBNETWORK_ID_AI_RESPONSE};
        use keryx_inference::{AiResponder, AiResponsePayload};
        use keryx_verifiable_inference::opening::{MAX_BODY_LEN, VERSION};
        use secp256k1::{Keypair, Message, SECP256K1};

        const SMALL_BLOCK: u64 = 120_000;
        let consensus = Arc::new(ConsensusMock::new());
        let counters = Arc::new(MiningCounters::default());
        let mining_manager = MiningManager::new(
            TARGET_TIME_PER_BLOCK,
            false,
            BlockMassLimits::with_shared_limit(SMALL_BLOCK),
            ForkActivation::never(),
            BLOCK_LANE_LIMITS,
            None,
            counters,
        );
        let insert = |tx: Transaction| {
            into_mempool_result(mining_manager.validate_and_insert_transaction(
                consensus.as_ref(),
                tx,
                Priority::Low,
                Orphan::Allowed,
                RbfPolicy::Forbidden,
            ))
        };
        let miner = Keypair::from_seckey_slice(SECP256K1, &[1u8; 32]).unwrap();
        let key = miner.x_only_public_key().0.serialize();
        let response_txid = [0xA1u8; 32];
        consensus.await_opening(response_txid, key);
        consensus.set_opening_deadline(response_txid, 500);
        let mut body = vec![0u8; MAX_BODY_LEN];
        body[0] = VERSION;
        body[1..33].copy_from_slice(&response_txid);
        let sig = miner.sign_schnorr(Message::from_digest(opening_signature_message(&body)));
        let mut payload = body;
        payload.extend_from_slice(&key);
        payload.extend_from_slice(sig.as_ref());
        let opening = Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_OPENING, 0, payload);
        insert(opening.clone()).unwrap();

        let request_hash = [0x5Au8; 32];
        let mut resp = AiResponsePayload::new(request_hash, 1, [0x12u8; 34], 1).with_private_body(vec![7u8; 20_000]);
        let sig = miner.sign_schnorr(Message::from_digest(responder_signature_message(&resp.signed_bytes())));
        resp.responder = Some(AiResponder { escrow_pubkey: key, signature: *sig.as_ref() });
        let response = Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_RESPONSE, 0, resp.serialize());
        consensus.set_private_recipients(request_hash, vec![key]);
        insert(response.clone()).unwrap();

        consensus.await_response(request_hash, key, 900);
        let selected = mining_manager.build_selector(consensus.as_ref()).select_transactions();
        assert_eq!(selected[0].id(), opening.id(), "the opening is due first");
        consensus.await_response(request_hash, key, 100);
        let selected = mining_manager.build_selector(consensus.as_ref()).select_transactions();
        assert_eq!(selected[0].id(), response.id(), "the urgent response that cannot share the block leads");
        assert!(!selected.iter().any(|tx| tx.id() == opening.id()));

        let light_hash = [0x5Bu8; 32];
        let mut light = AiResponsePayload::new(light_hash, 1, [0x12u8; 34], 1).with_private_body(vec![7u8; 500]);
        let sig = miner.sign_schnorr(Message::from_digest(responder_signature_message(&light.signed_bytes())));
        light.responder = Some(AiResponder { escrow_pubkey: key, signature: *sig.as_ref() });
        let light = Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_RESPONSE, 0, light.serialize());
        consensus.set_private_recipients(light_hash, vec![key]);
        insert(light.clone()).unwrap();
        consensus.clear_awaited_response(request_hash, key);
        consensus.await_response(light_hash, key, 100);
        let selected = mining_manager.build_selector(consensus.as_ref()).select_transactions();
        assert_eq!(selected[0].id(), opening.id(), "an urgent response that fits beside the opening does not displace it");
        assert!(selected.iter().any(|tx| tx.id() == light.id()));
    }

    /// A full mempool admits openings and responses and never evicts them for a paying transaction.
    #[test]
    fn test_full_mempool_keeps_openings_and_responses() {
        use keryx_consensus_core::collateral::{opening_signature_message, responder_signature_message};
        use keryx_consensus_core::subnets::{SUBNETWORK_ID_AI_OPENING, SUBNETWORK_ID_AI_RESPONSE};
        use keryx_inference::{AiResponder, AiResponsePayload};
        use keryx_verifiable_inference::opening::VERSION;
        use secp256k1::{Keypair, Message, SECP256K1};

        let consensus = Arc::new(ConsensusMock::new());
        let counters = Arc::new(MiningCounters::default());
        let mut config = Config::build_default(TARGET_TIME_PER_BLOCK, false, BlockMassLimits::with_shared_limit(MAX_BLOCK_MASS), BLOCK_LANE_LIMITS);
        config.maximum_transaction_count = 11;
        let mining_manager = MiningManager::with_config(config, ForkActivation::never(), None, counters);
        let insert = |tx: Transaction| {
            into_mempool_result(mining_manager.validate_and_insert_transaction(
                consensus.as_ref(),
                tx,
                Priority::Low,
                Orphan::Allowed,
                RbfPolicy::Forbidden,
            ))
        };

        let (parent_txs, _) = create_arrays_of_parent_and_children_transactions(&consensus, 20);
        let mut paid = parent_txs.into_iter();
        for tx in paid.by_ref().take(9) {
            insert(tx).unwrap();
        }

        let miner = Keypair::from_seckey_slice(SECP256K1, &[1u8; 32]).unwrap();
        let response_txid = [0xA1u8; 32];
        consensus.await_opening(response_txid, miner.x_only_public_key().0.serialize());
        let mut body = vec![0u8; 64];
        body[0] = VERSION;
        body[1..33].copy_from_slice(&response_txid);
        let sig = miner.sign_schnorr(Message::from_digest(opening_signature_message(&body)));
        let mut payload = body;
        payload.extend_from_slice(&miner.x_only_public_key().0.serialize());
        payload.extend_from_slice(sig.as_ref());
        let opening = Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_OPENING, 0, payload);
        let mut resp = AiResponsePayload::new([0x5Au8; 32], 1, [0x12u8; 34], 1);
        let sig = miner.sign_schnorr(Message::from_digest(responder_signature_message(&resp.signed_bytes())));
        resp.responder = Some(AiResponder { escrow_pubkey: miner.x_only_public_key().0.serialize(), signature: *sig.as_ref() });
        let response = Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_RESPONSE, 0, resp.serialize());
        consensus.await_response([0x5Au8; 32], miner.x_only_public_key().0.serialize(), 0);
        let stranger = Keypair::from_seckey_slice(SECP256K1, &[3u8; 32]).unwrap();
        let mut idle = AiResponsePayload::new([0x5Au8; 32], 1, [0x12u8; 34], 1);
        let sig = stranger.sign_schnorr(Message::from_digest(responder_signature_message(&idle.signed_bytes())));
        idle.responder = Some(AiResponder { escrow_pubkey: stranger.x_only_public_key().0.serialize(), signature: *sig.as_ref() });
        let idle = Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_RESPONSE, 0, idle.serialize());

        insert(paid.next().unwrap()).unwrap();
        insert(paid.next().unwrap()).unwrap();
        insert(opening.clone()).unwrap();
        insert(response.clone()).unwrap();
        for tx in paid {
            insert(tx).unwrap();
        }
        assert_eq!(insert(idle), Err(RuleError::RejectMempoolIsFull), "a response no audit awaits does not outbid paying transactions");
        let selected = mining_manager.build_selector(consensus.as_ref()).select_transactions();
        assert!(contained_by(opening.id(), &selected));
        assert!(contained_by(response.id(), &selected));
    }

    /// A full mempool reads the awaited openings once per virtual score, not once per insertion.
    #[test]
    fn test_a_full_mempool_reads_the_awaited_set_once_per_score() {
        use keryx_consensus_core::collateral::opening_signature_message;
        use keryx_consensus_core::subnets::SUBNETWORK_ID_AI_OPENING;
        use keryx_verifiable_inference::opening::VERSION;
        use secp256k1::{Keypair, Message, SECP256K1};

        let consensus = Arc::new(ConsensusMock::new());
        let counters = Arc::new(MiningCounters::default());
        let mut config = Config::build_default(TARGET_TIME_PER_BLOCK, false, BlockMassLimits::with_shared_limit(MAX_BLOCK_MASS), BLOCK_LANE_LIMITS);
        config.maximum_transaction_count = 6;
        let mining_manager = MiningManager::with_config(config, ForkActivation::never(), None, counters);
        let insert = |tx: Transaction| {
            into_mempool_result(mining_manager.validate_and_insert_transaction(
                consensus.as_ref(),
                tx,
                Priority::Low,
                Orphan::Allowed,
                RbfPolicy::Forbidden,
            ))
        };
        let miner = Keypair::from_seckey_slice(SECP256K1, &[1u8; 32]).unwrap();
        let response_txid = [0xA1u8; 32];
        consensus.await_opening(response_txid, miner.x_only_public_key().0.serialize());
        let mut body = vec![0u8; 64];
        body[0] = VERSION;
        body[1..33].copy_from_slice(&response_txid);
        let sig = miner.sign_schnorr(Message::from_digest(opening_signature_message(&body)));
        let mut payload = body;
        payload.extend_from_slice(&miner.x_only_public_key().0.serialize());
        payload.extend_from_slice(sig.as_ref());
        let opening = Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_OPENING, 0, payload);
        insert(opening.clone()).unwrap();

        let (parent_txs, _) = create_arrays_of_parent_and_children_transactions(&consensus, 50);
        let mut paid = parent_txs.into_iter();
        for tx in paid.by_ref().take(5) {
            insert(tx).unwrap();
        }
        let before = consensus.opening_key_queries();
        for tx in paid.by_ref().take(35) {
            insert(tx).unwrap();
        }
        assert!(consensus.opening_key_queries() - before <= 1, "{} queries for 35 insertions", consensus.opening_key_queries() - before);
        assert!(mining_manager.has_transaction(&opening.id(), TransactionQuery::All), "the awaited opening is never evicted");

        consensus.set_virtual_daa_score(1);
        let before = consensus.opening_key_queries();
        for tx in paid {
            insert(tx).unwrap();
        }
        assert_eq!(consensus.opening_key_queries() - before, 1, "one read at the new score");
        assert!(mining_manager.has_transaction(&opening.id(), TransactionQuery::All));
    }

    /// Templates spread their lead over the openings about due, and keep a lone one in front.
    #[test]
    fn test_openings_about_due_share_the_lead() {
        use keryx_consensus_core::collateral::opening_signature_message;
        use keryx_consensus_core::subnets::SUBNETWORK_ID_AI_OPENING;
        use keryx_verifiable_inference::opening::VERSION;
        use secp256k1::{Keypair, Message, SECP256K1};

        let consensus = Arc::new(ConsensusMock::new());
        let counters = Arc::new(MiningCounters::default());
        let mining_manager = new_mining_manager(counters);
        let opening = |seed: u8, deadline: u64| {
            let miner = Keypair::from_seckey_slice(SECP256K1, &[seed; 32]).unwrap();
            let response_txid = [seed; 32];
            consensus.await_opening(response_txid, miner.x_only_public_key().0.serialize());
            consensus.set_opening_deadline(response_txid, deadline);
            let mut body = vec![0u8; 64];
            body[0] = VERSION;
            body[1..33].copy_from_slice(&response_txid);
            let sig = miner.sign_schnorr(Message::from_digest(opening_signature_message(&body)));
            let mut payload = body;
            payload.extend_from_slice(&miner.x_only_public_key().0.serialize());
            payload.extend_from_slice(sig.as_ref());
            let tx = Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_OPENING, 0, payload);
            into_mempool_result(mining_manager.validate_and_insert_transaction(
                consensus.as_ref(),
                tx.clone(),
                Priority::Low,
                Orphan::Allowed,
                RbfPolicy::Forbidden,
            ))
            .unwrap();
            tx.id()
        };
        consensus.set_virtual_daa_score(10);
        let (a, b, far, _late) = (opening(1, 50), opening(2, 80), opening(3, 5_000), opening(4, 5));
        let leads: Vec<TransactionId> = (0..200).map(|_| mining_manager.build_selector(consensus.as_ref()).select_transactions()[0].id()).collect();
        assert!(leads.iter().all(|id| *id == a || *id == b), "neither an opening far from due nor one past due leads");
        assert!(leads.contains(&a) && leads.contains(&b), "both openings about due get the lead");

        consensus.set_opening_deadline([2; 32], 3_000);
        let leads: Vec<TransactionId> = (0..50).map(|_| mining_manager.build_selector(consensus.as_ref()).select_transactions()[0].id()).collect();
        assert!(leads.iter().all(|id| *id == a), "a lone opening about due always leads");
        assert!(!leads.contains(&far));
    }

    /// An opening a block carried enters again while its piece is still awaited.
    #[test]
    fn test_an_opening_a_block_carried_enters_again_while_awaited() {
        use keryx_consensus_core::collateral::opening_signature_message;
        use keryx_consensus_core::subnets::SUBNETWORK_ID_AI_OPENING;
        use keryx_verifiable_inference::opening::VERSION;
        use secp256k1::{Keypair, Message, SECP256K1};

        let consensus = Arc::new(ConsensusMock::new());
        let counters = Arc::new(MiningCounters::default());
        let mining_manager = new_mining_manager(counters);
        let insert = |tx: Transaction| {
            into_mempool_result(mining_manager.validate_and_insert_transaction(
                consensus.as_ref(),
                tx,
                Priority::Low,
                Orphan::Allowed,
                RbfPolicy::Forbidden,
            ))
        };
        let miner = Keypair::from_seckey_slice(SECP256K1, &[1u8; 32]).unwrap();
        let response_txid = [0xA1u8; 32];
        consensus.await_opening(response_txid, miner.x_only_public_key().0.serialize());
        let mut body = vec![0u8; 64];
        body[0] = VERSION;
        body[1..33].copy_from_slice(&response_txid);
        let sig = miner.sign_schnorr(Message::from_digest(opening_signature_message(&body)));
        let mut payload = body;
        payload.extend_from_slice(&miner.x_only_public_key().0.serialize());
        payload.extend_from_slice(sig.as_ref());
        let opening = Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_OPENING, 0, payload);
        let (parent_txs, _) = create_arrays_of_parent_and_children_transactions(&consensus, 1);
        let paid = parent_txs[0].clone();
        insert(opening.clone()).unwrap();
        insert(paid.clone()).unwrap();

        let block = build_block_transactions([&opening, &paid].into_iter());
        mining_manager.handle_new_block_transactions(consensus.as_ref(), 2, &block).unwrap();
        assert!(!mining_manager.has_transaction(&opening.id(), TransactionQuery::All));
        assert_eq!(insert(paid.clone()), Err(RuleError::RejectAlreadyAccepted(paid.id())), "a paying transaction stays accepted");
        assert_eq!(insert(opening.clone()), Err(RuleError::RejectAlreadyAccepted(opening.id())), "held right after its block");
        assert!(mining_manager.unknown_transactions(vec![opening.id()]).is_empty(), "not fetched again from peers");

        consensus.set_virtual_daa_score(101);
        assert_eq!(insert(opening.clone()), Err(RuleError::RejectAlreadyAccepted(opening.id())), "still held one DAA before the end");
        consensus.set_virtual_daa_score(102);
        insert(opening.clone()).unwrap();

        mining_manager.handle_new_block_transactions(consensus.as_ref(), 103, &block).unwrap();
        consensus.set_virtual_daa_score(300);
        consensus.clear_awaited_opening(&response_txid);
        assert_eq!(insert(opening), Err(RuleError::RejectAiOpeningNotAwaited(hex::encode(response_txid))), "a proven piece is refused");
    }

    /// An opening naming its seed block is admitted only when that block gives the awaited draw seed.
    #[test]
    fn test_seeded_ai_opening_admission() {
        use keryx_consensus_core::collateral::{opening_signature_message, trace_seed};
        use keryx_consensus_core::subnets::SUBNETWORK_ID_AI_OPENING;
        use keryx_verifiable_inference::opening::{VERSION, VERSION_SEEDED};
        use secp256k1::{Keypair, Message, SECP256K1};

        fn opening(keypair: &Keypair, response_txid: [u8; 32], seed_block: Option<[u8; 32]>, filler: u8) -> Transaction {
            let mut body = vec![filler; 100];
            body[1..33].copy_from_slice(&response_txid);
            match seed_block {
                Some(block) => {
                    body[0] = VERSION_SEEDED;
                    body[33..65].copy_from_slice(&block);
                    body[65] = VERSION;
                }
                None => body[0] = VERSION,
            }
            let sig = keypair.sign_schnorr(Message::from_digest(opening_signature_message(&body)));
            let mut payload = body;
            payload.extend_from_slice(&keypair.x_only_public_key().0.serialize());
            payload.extend_from_slice(sig.as_ref());
            Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_OPENING, 0, payload)
        }

        let consensus = Arc::new(ConsensusMock::new());
        let counters = Arc::new(MiningCounters::default());
        let mining_manager = new_mining_manager(counters);
        let insert = |tx: Transaction| {
            into_mempool_result(mining_manager.validate_and_insert_transaction(
                consensus.as_ref(),
                tx,
                Priority::Low,
                Orphan::Allowed,
                RbfPolicy::Forbidden,
            ))
        };
        let miner = Keypair::from_seckey_slice(SECP256K1, &[1u8; 32]).unwrap();
        let (a, b) = ([0xA1u8; 32], [0xB2u8; 32]);
        let (drawn_block, other_block) = ([0x0Du8; 32], [0x0Eu8; 32]);
        let not_awaited = |t: [u8; 32]| Err(RuleError::RejectAiOpeningNotAwaited(hex::encode(t)));
        for t in [a, b] {
            consensus.await_opening(t, miner.x_only_public_key().0.serialize());
            consensus.await_opening_seed(t, trace_seed(&Hash::from_bytes(drawn_block), &t));
        }

        assert_eq!(insert(opening(&miner, a, Some(other_block), 1)), not_awaited(a));
        let first = opening(&miner, a, Some(drawn_block), 2);
        insert(first.clone()).unwrap();
        insert(opening(&miner, b, None, 3)).unwrap();

        let mut copy = first.clone();
        copy.lock_time = 1;
        copy.finalize();
        assert!(matches!(insert(copy), Err(RuleError::RejectNonStandard(..))), "a copy outside the signed body");

        consensus.await_opening_seed(a, trace_seed(&Hash::from_bytes(other_block), &a));
        let redrawn = opening(&miner, a, Some(other_block), 4);
        insert(redrawn.clone()).unwrap();
        assert!(!mining_manager.has_transaction(&first.id(), TransactionQuery::All), "the opening of the old draw makes way");
        assert!(mining_manager.has_transaction(&redrawn.id(), TransactionQuery::All));
        assert_eq!(insert(opening(&miner, a, Some(other_block), 5)), Err(RuleError::RejectDuplicateAiOpening(hex::encode(a))));

        consensus.await_opening_seed(a, trace_seed(&Hash::from_bytes(drawn_block), &a));
        mining_manager.expire_low_priority_transactions(consensus.as_ref());
        assert!(!mining_manager.has_transaction(&redrawn.id(), TransactionQuery::All), "an opening no longer awaited is dropped");
    }

    /// Private inference: once the gate is active (the consensus reports a cohort), a request is
    /// admitted only when sealed to every escrow key of its tier cohort, and never for an empty tier.
    #[test]
    fn test_private_request_cohort_coverage_admission() {
        use keryx_consensus_core::subnets::SUBNETWORK_ID_AI_REQUEST;
        use keryx_inference::{escrow_pubkey_of, seal_request};

        let consensus = Arc::new(ConsensusMock::new());
        let counters = Arc::new(MiningCounters::default());
        let mining_manager = new_mining_manager(counters);
        let keys: Vec<[u8; 32]> = (1u8..=5).map(|i| escrow_pubkey_of(&[i; 32]).unwrap()).collect();
        let mut sorted = keys.clone();
        sorted.sort_unstable();

        let request = |seed: u64, recipients: &[[u8; 32]]| {
            let (payload, _) = seal_request([0xAA; 32], 64, 1, 1, b"sealed prompt", recipients).unwrap();
            let funded = create_transaction_with_utxo_entry(seed as u32, 0);
            let mut tx = funded.tx.as_ref().clone();
            tx.subnetwork_id = SUBNETWORK_ID_AI_REQUEST;
            tx.payload = payload.serialize();
            tx.outputs[0].value = SOMPI_PER_KASPA - keryx_inference::MIN_AI_REQUEST_PRIORITY_FEE;
            tx.finalize();
            let mut mtx = MutableTransaction::from_tx(tx);
            mtx.entries = funded.entries.clone();
            into_mempool_result(mining_manager.validate_and_insert_mutable_transaction(
                consensus.as_ref(),
                mtx,
                Priority::Low,
                Orphan::Allowed,
                RbfPolicy::Forbidden,
            ))
        };

        consensus.set_private_cohort(Some(sorted.clone()));
        assert_eq!(request(81, &keys[..4]).map(|_| ()), Err(RuleError::RejectPrivateRequestCoverage(1, 5)));
        request(82, &keys).unwrap();
        consensus.set_private_cohort(Some(vec![]));
        assert_eq!(request(83, &keys).map(|_| ()), Err(RuleError::RejectPrivateRequestEmptyCohort));
        // Before the gate the consensus reports no cohort and the mempool checks nothing.
        consensus.set_private_cohort(None);
        request(84, &keys[..1]).unwrap();
    }

    /// A keyless request, the release of its key and the answers of the miners drawn go through the
    /// mempool; the release leads the templates, once and up to date.
    #[test]
    fn test_keyless_request_goes_through_the_mempool() {
        use keryx_consensus_core::collateral::{private_cohort_seed, responder_signature_message};
        use keryx_consensus_core::subnets::{SUBNETWORK_ID_AI_REQUEST, SUBNETWORK_ID_AI_REQUEST_PART, SUBNETWORK_ID_AI_RESPONSE};
        use keryx_inference::key_release::ReleaseContext;
        use keryx_inference::{AiKeyRelease, AiRequestPart, AiResponder, AiResponsePayload, escrow_pubkey_of, seal_request_keyless};
        use secp256k1::{Keypair, Message, SECP256K1};

        let consensus = Arc::new(ConsensusMock::new());
        let mining_manager = new_mining_manager(Arc::new(MiningCounters::default()));
        let insert_mutable = |mtx: MutableTransaction| {
            into_mempool_result(mining_manager.validate_and_insert_mutable_transaction(
                consensus.as_ref(),
                mtx,
                Priority::Low,
                Orphan::Allowed,
                RbfPolicy::Forbidden,
            ))
        };
        let insert = |tx: &Transaction| insert_mutable(MutableTransaction::from_tx(tx.clone())).map(|_| ());
        let mut keys: Vec<[u8; 32]> = (1u8..=5).map(|i| escrow_pubkey_of(&[i; 32]).unwrap()).collect();
        keys.sort_unstable();

        let funded = create_transaction_with_utxo_entry(91, 0);
        let seed = private_cohort_seed(&funded.tx.inputs[0].previous_outpoint);
        let (payload, _, secret) = seal_request_keyless([0xAA; 32], 64, 1, 1, b"prompt", 1, &seed).unwrap();
        let mut tx = funded.tx.as_ref().clone();
        tx.subnetwork_id = SUBNETWORK_ID_AI_REQUEST;
        tx.payload = payload.serialize();
        tx.outputs[0].value = SOMPI_PER_KASPA - keryx_inference::MIN_AI_REQUEST_PRIORITY_FEE;
        tx.finalize();
        let hash = tx.id().as_bytes();
        let mut mtx = MutableTransaction::from_tx(tx);
        mtx.entries = funded.entries.clone();
        consensus.set_private_cohort(Some(vec![]));
        assert_eq!(insert_mutable(mtx.clone()).map(|_| ()), Err(RuleError::RejectPrivateRequestEmptyCohort));
        consensus.set_private_cohort(Some(keys.clone()));
        insert_mutable(mtx).unwrap();

        let release = |round: u8, escrows: &[[u8; 32]]| {
            let context = ReleaseContext { request_txid: hash, round };
            let payload = AiKeyRelease { context, release: secret.release_key(&context, escrows).unwrap() }.serialize();
            Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_REQUEST_PART, 0, payload)
        };
        let refused = |tx: &Transaction| Err(RuleError::RejectAiRequestPartNotAwaited(tx.id()));
        let (first, second) = (release(1, &keys[..3]), release(1, &keys[1..4]));
        assert_eq!(insert(&first), refused(&first), "not drawn");
        // The node is a block behind the draw, then sees another one.
        consensus.await_key(hash, 1, &[]);
        insert(&first).unwrap();
        assert_eq!(insert(&second), refused(&second), "one release a round");
        assert!(mining_manager.awaited_request_parts(consensus.as_ref(), 10).is_empty());
        consensus.await_key(hash, 1, &keys[1..4]);
        insert(&second).unwrap();
        assert_eq!(insert(&first), refused(&first));
        mining_manager.expire_low_priority_transactions(consensus.as_ref());
        assert_eq!(mining_manager.awaited_request_parts(consensus.as_ref(), 10), vec![second.id()]);

        let part_payload = AiRequestPart { request_txid: [9; 32], index: 0, data: vec![1; 100] }.serialize();
        let part = Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_REQUEST_PART, 0, part_payload);
        consensus.set_missing_parts([9; 32], vec![0]);
        insert(&part).unwrap();
        for _ in 0..20 {
            assert_eq!(mining_manager.mempool_leads(consensus.as_ref()).0[0].id(), second.id());
        }

        let answer = |i: u8| {
            let miner = Keypair::from_seckey_slice(SECP256K1, &[i; 32]).unwrap();
            let mut resp = AiResponsePayload::new(hash, 1, [0x12u8; 34], 1).with_private_body(vec![7u8; 500]);
            let sig = miner.sign_schnorr(Message::from_digest(responder_signature_message(&resp.signed_bytes())));
            let key = miner.x_only_public_key().0.serialize();
            resp.responder = Some(AiResponder { escrow_pubkey: key, signature: *sig.as_ref() });
            (key, Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_RESPONSE, 0, resp.serialize()))
        };
        consensus.set_response_rule(true);
        consensus.set_drawn_request(hash);
        let body_refused = Err(RuleError::RejectAiResponseBody(hex::encode(hash)));
        assert!((1..=5).all(|i| insert(&answer(i).1) == body_refused), "nobody holds the key yet");
        keys[1..4].iter().for_each(|key| consensus.await_response(hash, *key, 900));
        for (key, response) in (1..=5).map(answer) {
            assert_eq!(insert(&response), if keys[1..4].contains(&key) { Ok(()) } else { body_refused.clone() });
        }
    }

    /// Private inference above the recipient cap: a request must cover the target cohort drawn
    /// from its first input, and covering 128 other members of the tier is not enough.
    #[test]
    fn test_private_request_target_cohort_admission() {
        use keryx_consensus_core::collateral::{private_cohort_seed, private_target_cohort};
        use keryx_consensus_core::subnets::SUBNETWORK_ID_AI_REQUEST;
        use keryx_hashes::Hash;
        use keryx_inference::{MAX_PRIVATE_RECIPIENTS, escrow_pubkey_of, max_private_prompt_len, seal_request};

        let consensus = Arc::new(ConsensusMock::new());
        let counters = Arc::new(MiningCounters::default());
        let mining_manager = new_mining_manager(counters);
        let mut keys: Vec<[u8; 32]> = (1u8..=150).map(|i| escrow_pubkey_of(&[i; 32]).unwrap()).collect();
        keys.sort_unstable();
        consensus.set_private_cohort(Some(keys.clone()));

        type Pick<'a> = dyn Fn(&[[u8; 32]]) -> Vec<[u8; 32]> + 'a;
        let request = |funding: u32, prompt: &[u8], pick: &Pick<'_>| {
            let funded = create_transaction_with_utxo_entry(funding, 0);
            let seed = private_cohort_seed(&funded.tx.inputs[0].previous_outpoint);
            let cohort: Vec<Hash> = keys.iter().copied().map(Hash::from_bytes).collect();
            let target: Vec<[u8; 32]> = private_target_cohort(&seed, &cohort).into_iter().map(|k| k.as_bytes()).collect();
            let (payload, _) = seal_request([0xAA; 32], 64, 1, 1, prompt, &pick(&target)).unwrap();
            let mut tx = funded.tx.as_ref().clone();
            tx.subnetwork_id = SUBNETWORK_ID_AI_REQUEST;
            tx.payload = payload.serialize();
            tx.outputs[0].value = SOMPI_PER_KASPA - keryx_inference::MIN_AI_REQUEST_PRIORITY_FEE;
            tx.finalize();
            let id = tx.id();
            let mut mtx = MutableTransaction::from_tx(tx);
            mtx.entries = funded.entries.clone();
            into_mempool_result(mining_manager.validate_and_insert_mutable_transaction(
                consensus.as_ref(),
                mtx,
                Priority::Low,
                Orphan::Allowed,
                RbfPolicy::Forbidden,
            ))
            .map(|_| id)
        };

        // A full-size private request (16 KiB payload, 128 recipients) is standard at the flat minimum fee.
        let full = request(91, &vec![b'p'; max_private_prompt_len(MAX_PRIVATE_RECIPIENTS)], &|target| target.to_vec()).unwrap();
        let pooled = mining_manager.get_transaction(&full, TransactionQuery::All).unwrap();
        assert_eq!(pooled.tx.payload.len(), keryx_inference::MAX_AI_REQUEST_PRIVATE_PAYLOAD_LEN);
        let swap_one = |target: &[[u8; 32]]| -> Vec<[u8; 32]> {
            let mut out: Vec<[u8; 32]> = target[1..].to_vec();
            out.push(*keys.iter().find(|k| !target.contains(k)).unwrap());
            out
        };
        assert_eq!(request(92, b"sealed prompt", &swap_one).map(|_| ()), Err(RuleError::RejectPrivateRequestCoverage(1, MAX_PRIVATE_RECIPIENTS)));
    }

    #[test]
    fn test_simulated_error_in_consensus() {
        for (priority, orphan, rbf_policy) in all_priority_orphan_rbf_policy_combinations() {
            let consensus = Arc::new(ConsensusMock::new());
            let mining_manager = default_mining_manager();

            // Build an invalid transaction with some gas and inform the consensus mock about the result it should return
            // when the mempool will submit this transaction for validation.
            let mut transaction = create_transaction_with_utxo_entry(0, 1);
            Arc::make_mut(&mut transaction.tx).gas = 1000;
            let tx_err = TxRuleError::TxHasGas("simulated non-zero gas validation error");
            let expected = match rbf_policy {
                RbfPolicy::Forbidden | RbfPolicy::Allowed => Err(RuleError::from(tx_err.clone())),
                RbfPolicy::Mandatory => Err(RuleError::RejectRbfNoDoubleSpend),
            };
            consensus.set_status(transaction.id(), Err(tx_err));

            // Try validate and insert the transaction into the mempool
            let result = into_mempool_result(mining_manager.validate_and_insert_mutable_transaction(
                consensus.as_ref(),
                transaction.clone(),
                priority,
                orphan,
                rbf_policy,
            ));

            assert_eq!(
                expected, result,
                "({priority:?}, {orphan:?}, {rbf_policy:?}) unexpected result when trying to insert an invalid transaction: expected: {expected:?}, got: {result:?}",
            );
            let pool_tx = mining_manager.get_transaction(&transaction.id(), TransactionQuery::All);
            assert!(
                pool_tx.is_none(),
                "({priority:?}, {orphan:?}, {rbf_policy:?}) mempool contains a transaction that should have been rejected"
            );
        }
    }

    /// test_insert_double_transactions_to_mempool verifies that an attempt to insert a transaction
    /// more than once into the mempool will result in raising an appropriate error.
    #[test]
    fn test_insert_double_transactions_to_mempool() {
        for (priority, orphan, rbf_policy) in all_priority_orphan_rbf_policy_combinations() {
            let consensus = Arc::new(ConsensusMock::new());
            let mining_manager = default_mining_manager();

            let transaction = create_transaction_with_utxo_entry(0, 0);

            // submit the transaction to the mempool
            let result = mining_manager.validate_and_insert_mutable_transaction(
                consensus.as_ref(),
                transaction.clone(),
                priority,
                orphan,
                rbf_policy.for_insert(),
            );
            assert!(
                result.is_ok(),
                "({priority:?}, {orphan:?}, {rbf_policy:?}) mempool should have accepted a valid transaction but did not"
            );

            // submit the same transaction again to the mempool
            let result = into_mempool_result(mining_manager.validate_and_insert_transaction(
                consensus.as_ref(),
                transaction.tx.as_ref().clone(),
                priority,
                orphan,
                rbf_policy,
            ));
            match result {
                Err(RuleError::RejectDuplicate(transaction_id)) => {
                    assert_eq!(
                        transaction.id(),
                        transaction_id,
                        "({priority:?}, {orphan:?}, {rbf_policy:?}) the error returned by the mempool should include transaction id {} but provides {}",
                        transaction.id(),
                        transaction_id
                    );
                }
                Err(err) => {
                    panic!(
                        "({priority:?}, {orphan:?}, {rbf_policy:?}) the error returned by the mempool should be {:?} but is {err:?}",
                        RuleError::RejectDuplicate(transaction.id())
                    );
                }
                Ok(()) => {
                    panic!(
                        "({priority:?}, {orphan:?}, {rbf_policy:?}) mempool should refuse a double submit of the same transaction but accepts it"
                    );
                }
            }
        }
    }

    /// test_double_spend_in_mempool verifies that an attempt to insert a transaction double-spending
    /// another transaction already in the mempool will result in raising an appropriate error.
    #[test]
    fn test_double_spend_in_mempool() {
        for (priority, orphan, rbf_policy) in all_priority_orphan_rbf_policy_combinations() {
            let consensus = Arc::new(ConsensusMock::new());
            let mining_manager = default_mining_manager();

            let transaction = create_child_and_parent_txs_and_add_parent_to_consensus(&consensus);
            assert!(
                consensus.can_finance_transaction(&MutableTransaction::from_tx(transaction.clone())),
                "({priority:?}, {orphan:?}, {rbf_policy:?}) the consensus mock should have spendable UTXOs for the newly created transaction {}",
                transaction.id()
            );

            let result = mining_manager.validate_and_insert_transaction(
                consensus.as_ref(),
                transaction.clone(),
                priority,
                orphan,
                RbfPolicy::Forbidden,
            );
            assert!(
                result.is_ok(),
                "({priority:?}, {orphan:?}, {rbf_policy:?}) the mempool should accept a valid transaction when it is able to populate its UTXO entries"
            );

            let mut double_spending_transaction = transaction.clone();
            double_spending_transaction.outputs[0].value += 1; // do some minor change so that txID is different while not increasing fee
            double_spending_transaction.finalize();
            assert_ne!(
                transaction.id(),
                double_spending_transaction.id(),
                "({priority:?}, {orphan:?}, {rbf_policy:?}) two transactions differing by only one output value should have different ids"
            );
            let result = into_mempool_result(mining_manager.validate_and_insert_transaction(
                consensus.as_ref(),
                double_spending_transaction.clone(),
                priority,
                orphan,
                rbf_policy,
            ));
            match result {
                Err(RuleError::RejectDoubleSpendInMempool(_, transaction_id)) => {
                    assert_eq!(
                        transaction.id(),
                        transaction_id,
                        "({priority:?}, {orphan:?}, {rbf_policy:?}) the error returned by the mempool should include id {} but provides {}",
                        transaction.id(),
                        transaction_id
                    );
                }
                Err(err) => {
                    panic!(
                        "({priority:?}, {orphan:?}, {rbf_policy:?}) the error returned by the mempool should be RuleError::RejectDoubleSpendInMempool but is {err:?}"
                    );
                }
                Ok(()) => {
                    panic!(
                        "({priority:?}, {orphan:?}, {rbf_policy:?}) mempool should refuse a double spend transaction ineligible to RBF but accepts it"
                    );
                }
            }
        }
    }

    /// test_replace_by_fee_in_mempool verifies that an attempt to insert a double-spending transaction
    /// will cause or not the transaction(s) double spending in the mempool to be replaced/removed,
    /// depending on varying factors.
    #[test]
    fn test_replace_by_fee_in_mempool() {
        const BASE_FEE: u64 = MINIMUM_FLAT_TX_FEE_SOMPI;

        struct TxOp {
            /// Funding transaction indexes
            tx: Vec<usize>,
            /// Funding transaction output indexes
            output: Vec<usize>,
            /// Add a change output to the transaction
            change: bool,
            /// Transaction fee
            fee: u64,
            /// Children binary tree depth
            depth: usize,
        }

        impl TxOp {
            fn change(&self) -> Option<u64> {
                self.change.then_some(900 * SOMPI_PER_KASPA)
            }
        }

        struct Test {
            name: &'static str,
            /// Initial transactions in the mempool
            starts: Vec<TxOp>,
            /// Replacement transaction submitted to the mempool
            replacement: TxOp,
            /// Expected RBF result for the 3 policies [Forbidden, Allowed, Mandatory]
            expected: [bool; 3],
        }

        impl Test {
            fn run_rbf(&self, rbf_policy: RbfPolicy, expected: bool) {
                let consensus = Arc::new(ConsensusMock::new());
                let mining_manager = default_mining_manager();
                let funding_transactions = create_and_add_funding_transactions(&consensus, 10);

                // RPC submit the initial transactions
                let (transactions, children): (Vec<_>, Vec<_>) =
                    self.starts
                        .iter()
                        .map(|tx_op| {
                            let transaction = create_funded_transaction(
                                select_transactions(&funding_transactions, &tx_op.tx),
                                tx_op.output.clone(),
                                tx_op.change(),
                                tx_op.fee,
                            );
                            assert!(
                                consensus.can_finance_transaction(&MutableTransaction::from_tx(transaction.clone())),
                                "[{}, {:?}] the consensus should have spendable UTXOs for the newly created transaction {}",
                                self.name, rbf_policy, transaction.id()
                            );
                            let result = mining_manager.validate_and_insert_transaction(
                                consensus.as_ref(),
                                transaction.clone(),
                                Priority::High,
                                Orphan::Allowed,
                                RbfPolicy::Forbidden,
                            );
                            assert!(
                                result.is_ok(),
                                "[{}, {:?}] the mempool should accept a valid transaction when it is able to populate its UTXO entries",
                                self.name, rbf_policy,
                            );
                            let children = create_children_tree(&transaction, tx_op.depth);
                            let children_count = (2_usize.pow(tx_op.depth as u32) - 1) * transaction.outputs.len();
                            assert_eq!(
                                children.len(), children_count,
                                "[{}, {:?}] a parent transaction with {} output(s) should generate a binary children tree of depth {} with {} children but got {}",
                                self.name, rbf_policy, transaction.outputs.len(), tx_op.depth, children_count, children.len(),
                            );
                            validate_and_insert_transactions(
                                &mining_manager,
                                consensus.as_ref(),
                                children.iter(),
                                Priority::High,
                                Orphan::Allowed,
                                RbfPolicy::Forbidden,
                            );
                            (transaction, children)
                        })
                        .unzip();

                // RPC submit transaction replacement
                let transaction_replacement = create_funded_transaction(
                    select_transactions(&funding_transactions, &self.replacement.tx),
                    self.replacement.output.clone(),
                    self.replacement.change(),
                    self.replacement.fee,
                );
                assert!(
                    consensus.can_finance_transaction(&MutableTransaction::from_tx(transaction_replacement.clone())),
                    "[{}, {:?}] the consensus should have spendable UTXOs for the newly created transaction {}",
                    self.name,
                    rbf_policy,
                    transaction_replacement.id()
                );
                let tx_count = mining_manager.transaction_count(TransactionQuery::TransactionsOnly);
                let expected_tx_count = match expected {
                    true => tx_count + 1 - transactions.len() - children.iter().map(|x| x.len()).sum::<usize>(),
                    false => tx_count,
                };
                let priority = match rbf_policy {
                    RbfPolicy::Forbidden | RbfPolicy::Mandatory => Priority::High,
                    RbfPolicy::Allowed => Priority::Low,
                };
                let result = mining_manager.validate_and_insert_transaction(
                    consensus.as_ref(),
                    transaction_replacement.clone(),
                    priority,
                    Orphan::Forbidden,
                    rbf_policy,
                );
                if expected {
                    assert!(result.is_ok(), "[{}, {:?}] mempool should accept a RBF transaction", self.name, rbf_policy,);
                    let tx_insertion = result.unwrap();
                    assert_eq!(
                        tx_insertion.removed.as_ref().unwrap().id(),
                        transactions[0].id(),
                        "[{}, {:?}] RBF should return the removed transaction",
                        self.name,
                        rbf_policy,
                    );
                    transactions.iter().for_each(|x| {
                        assert!(
                            !mining_manager.has_transaction(&x.id(), TransactionQuery::All),
                            "[{}, {:?}] RBF replaced transaction should no longer be in the mempool",
                            self.name,
                            rbf_policy,
                        );
                    });
                    assert_transaction_count(
                        &mining_manager,
                        expected_tx_count,
                        &format!(
                            "[{}, {:?}] RBF should remove all chained transactions of the removed mempool transaction(s)",
                            self.name, rbf_policy
                        ),
                    );
                } else {
                    assert!(result.is_err(), "[{}, {:?}] mempool should reject the RBF transaction", self.name, rbf_policy);
                    transactions.iter().for_each(|x| {
                        assert!(
                            mining_manager.has_transaction(&x.id(), TransactionQuery::All),
                            "[{}, {:?}] RBF transaction target is no longer in the mempool",
                            self.name,
                            rbf_policy
                        );
                    });
                    assert_transaction_count(
                        &mining_manager,
                        expected_tx_count,
                        &format!("[{}, {:?}] a failing RBF should leave the mempool unchanged", self.name, rbf_policy),
                    );
                }
            }

            fn run(&self) {
                [RbfPolicy::Forbidden, RbfPolicy::Allowed, RbfPolicy::Mandatory].iter().copied().enumerate().for_each(
                    |(i, rbf_policy)| {
                        self.run_rbf(rbf_policy, self.expected[i]);
                    },
                )
            }
        }

        let tests = vec![
            Test {
                name: "1 input, 1 output <=> 1 input, 1 output, constant fee",
                starts: vec![TxOp { tx: vec![0], output: vec![0], change: false, fee: BASE_FEE, depth: 0 }],
                replacement: TxOp { tx: vec![0], output: vec![0], change: false, fee: BASE_FEE, depth: 0 },
                expected: [false, false, false],
            },
            Test {
                name: "1 input, 1 output <=> 1 input, 1 output, increased fee",
                starts: vec![TxOp { tx: vec![0], output: vec![0], change: false, fee: BASE_FEE, depth: 0 }],
                replacement: TxOp { tx: vec![0], output: vec![0], change: false, fee: BASE_FEE * 2, depth: 0 },
                expected: [false, true, true],
            },
            Test {
                name: "2 inputs, 2 outputs <=> 2 inputs, 2 outputs, increased fee",
                starts: vec![TxOp { tx: vec![0, 1], output: vec![0], change: true, fee: BASE_FEE, depth: 2 }],
                replacement: TxOp { tx: vec![0, 1], output: vec![0], change: true, fee: BASE_FEE * 2, depth: 0 },
                expected: [false, true, true],
            },
            Test {
                name: "4 inputs, 2 outputs <=> 2 inputs, 2 outputs, constant fee",
                starts: vec![TxOp { tx: vec![0, 1], output: vec![0, 1], change: true, fee: BASE_FEE, depth: 2 }],
                replacement: TxOp { tx: vec![0, 1], output: vec![0], change: true, fee: BASE_FEE, depth: 0 },
                expected: [false, true, true],
            },
            Test {
                name: "2 inputs, 2 outputs <=> 2 inputs, 1 output, constant fee",
                starts: vec![TxOp { tx: vec![0, 1], output: vec![0], change: true, fee: BASE_FEE, depth: 2 }],
                replacement: TxOp { tx: vec![0, 1], output: vec![0], change: false, fee: BASE_FEE, depth: 0 },
                expected: [false, true, true],
            },
            Test {
                name: "2 inputs, 2 outputs <=> 4 inputs, 2 output, constant fee (MUST FAIL on fee/mass)",
                starts: vec![TxOp { tx: vec![0, 1], output: vec![0], change: true, fee: BASE_FEE, depth: 2 }],
                replacement: TxOp { tx: vec![0, 1], output: vec![0, 1], change: true, fee: BASE_FEE, depth: 0 },
                expected: [false, false, false],
            },
            Test {
                name: "2 inputs, 1 output <=> 4 inputs, 2 output, increased fee (MUST FAIL on fee/mass)",
                starts: vec![TxOp { tx: vec![0, 1], output: vec![0], change: false, fee: BASE_FEE, depth: 2 }],
                replacement: TxOp { tx: vec![0, 1], output: vec![0, 1], change: true, fee: BASE_FEE + 10, depth: 0 },
                expected: [false, false, false],
            },
            Test {
                name: "2 inputs, 2 outputs <=> 2 inputs, 1 output, constant fee, partial double spend overlap",
                starts: vec![TxOp { tx: vec![0, 1], output: vec![0], change: true, fee: BASE_FEE, depth: 2 }],
                replacement: TxOp { tx: vec![0, 2], output: vec![0], change: false, fee: BASE_FEE, depth: 0 },
                expected: [false, true, true],
            },
            Test {
                name: "(2 inputs, 2 outputs) * 2 <=> 4 inputs, 2 outputs, increased fee, 2 double spending mempool transactions (MUST FAIL on Mandatory)",
                starts: vec![
                    TxOp { tx: vec![0, 1], output: vec![0], change: true, fee: BASE_FEE, depth: 2 },
                    TxOp { tx: vec![0, 1], output: vec![1], change: true, fee: BASE_FEE, depth: 2 },
                ],
                replacement: TxOp { tx: vec![0, 1], output: vec![0, 1], change: true, fee: BASE_FEE * 2, depth: 0 },
                expected: [false, true, false],
            },
        ];

        for test in tests {
            test.run();
        }
    }

    /// test_handle_new_block_transactions verifies that all the transactions in the block were successfully removed from the mempool.
    #[test]
    fn test_handle_new_block_transactions() {
        let consensus = Arc::new(ConsensusMock::new());
        let mining_manager = default_mining_manager();

        const TX_COUNT: u32 = 10;
        let transactions_to_insert = (0..TX_COUNT).map(|i| create_transaction_with_utxo_entry(i, 0)).collect::<Vec<_>>();
        for transaction in transactions_to_insert.iter() {
            let result = mining_manager.validate_and_insert_transaction(
                consensus.as_ref(),
                transaction.tx.as_ref().clone(),
                Priority::Low,
                Orphan::Allowed,
                RbfPolicy::Forbidden,
            );
            assert!(result.is_ok(), "the insertion of a new valid transaction in the mempool failed");
        }

        const PARTIAL_LEN: usize = 3;
        let (first_part, rest) = transactions_to_insert.split_at(PARTIAL_LEN);

        let block_with_first_part = build_block_transactions(first_part.iter().map(|mtx| mtx.tx.as_ref()));
        let block_with_rest = build_block_transactions(rest.iter().map(|mtx| mtx.tx.as_ref()));

        let result = mining_manager.handle_new_block_transactions(consensus.as_ref(), 2, &block_with_first_part);
        assert!(
            result.is_ok(),
            "the handling by the mempool of the transactions of a block accepted by the consensus should succeed but returned {result:?}"
        );
        for handled_tx_id in first_part.iter().map(|x| x.id()) {
            assert!(
                mining_manager.get_transaction(&handled_tx_id, TransactionQuery::All).is_none(),
                "the transaction {handled_tx_id} should not be in the mempool"
            );
        }
        // There are no chained/double-spends transactions, and hence it is expected that all the other
        // transactions, will still be included in the mempool.
        for handled_tx_id in rest.iter().map(|x| x.id()) {
            assert!(
                mining_manager.get_transaction(&handled_tx_id, TransactionQuery::All).is_some(),
                "the transaction {handled_tx_id} is lacking from the mempool"
            );
        }

        // Handle all the other transactions.
        let result = mining_manager.handle_new_block_transactions(consensus.as_ref(), 3, &block_with_rest);
        assert!(
            result.is_ok(),
            "the handling by the mempool of the transactions of a block accepted by the consensus should succeed but returned {result:?}"
        );
        for handled_tx_id in rest.iter().map(|x| x.id()) {
            assert!(
                mining_manager.get_transaction(&handled_tx_id, TransactionQuery::All).is_none(),
                "the transaction {handled_tx_id} should no longer be in the mempool"
            );
        }
    }

    #[test]
    /// test_double_spend_with_block verifies that any transactions which are now double spends as a result of the block's new transactions
    /// will be removed from the mempool.
    fn test_double_spend_with_block() {
        let consensus = Arc::new(ConsensusMock::new());
        let mining_manager = default_mining_manager();

        let transaction_in_the_mempool = create_transaction_with_utxo_entry(0, 0);
        let result = mining_manager.validate_and_insert_transaction(
            consensus.as_ref(),
            transaction_in_the_mempool.tx.as_ref().clone(),
            Priority::Low,
            Orphan::Allowed,
            RbfPolicy::Forbidden,
        );
        assert!(result.is_ok());

        let mut double_spend_transaction_in_the_block = create_transaction_with_utxo_entry(0, 0);
        Arc::make_mut(&mut double_spend_transaction_in_the_block.tx).inputs[0].previous_outpoint =
            transaction_in_the_mempool.tx.inputs[0].previous_outpoint;
        let block_transactions = build_block_transactions(std::iter::once(double_spend_transaction_in_the_block.tx.as_ref()));

        let result = mining_manager.handle_new_block_transactions(consensus.as_ref(), 2, &block_transactions);
        assert!(result.is_ok());

        assert!(
            mining_manager.get_transaction(&transaction_in_the_mempool.id(), TransactionQuery::All).is_none(),
            "the transaction {} shouldn't be in the mempool since at least one output was already spent",
            transaction_in_the_mempool.id()
        );
    }

    /// test_orphan_transactions verifies that a transaction could be a part of a new block template only if it's not an orphan.
    #[test]
    fn test_orphan_transactions() {
        let consensus = Arc::new(ConsensusMock::new());
        let mining_manager = default_mining_manager();

        // Before each parent transaction we add a transaction that funds it and insert the funding transaction in the consensus.
        const TX_PAIRS_COUNT: usize = 5;
        let (parent_txs, child_txs) = create_arrays_of_parent_and_children_transactions(&consensus, TX_PAIRS_COUNT);

        assert_eq!(parent_txs.len(), TX_PAIRS_COUNT);
        assert_eq!(child_txs.len(), TX_PAIRS_COUNT);
        for orphan in child_txs.iter() {
            let result = mining_manager.validate_and_insert_transaction(
                consensus.as_ref(),
                orphan.clone(),
                Priority::Low,
                Orphan::Allowed,
                RbfPolicy::Forbidden,
            );
            assert!(result.is_ok(), "the mempool should accept the valid orphan transaction {}", orphan.id());
        }
        let (populated_txs, orphans) = mining_manager.get_all_transactions(TransactionQuery::All);
        assert!(populated_txs.is_empty(), "the mempool should have no populated transaction since only orphans were submitted");
        for orphan in orphans.iter() {
            assert!(
                contained_by(orphan.id(), &child_txs),
                "orphan transaction {} should exist in the child transactions",
                orphan.id()
            );
        }
        for child in child_txs.iter() {
            assert!(contained_by(child.id(), &orphans), "child transaction {} should exist in the orphan pool", child.id());
        }

        // Try to build a block template.
        // It is expected to only contain a coinbase transaction since all children are orphans.
        let miner_data = get_miner_data(Prefix::Testnet);
        let result = mining_manager.get_block_template(consensus.as_ref(), &miner_data);
        assert!(result.is_ok(), "failed at getting a block template");

        let template = result.unwrap();
        for block_tx in template.block.transactions.iter().skip(1) {
            assert!(
                !contained_by(block_tx.id(), &child_txs),
                "transaction {} is an orphan and is found in a built block template",
                block_tx.id()
            );
        }

        // Simulate a block having been added to consensus with all but the first parent transactions.
        const SKIPPED_TXS: usize = 1;
        mining_manager.clear_block_template();
        let added_parent_txs = parent_txs.iter().skip(SKIPPED_TXS).cloned().collect::<Vec<_>>();
        added_parent_txs.iter().for_each(|x| consensus.add_transaction(x.clone(), 1));
        let result =
            mining_manager.handle_new_block_transactions(consensus.as_ref(), 2, &build_block_transactions(added_parent_txs.iter()));
        assert!(result.is_ok(), "mining manager should handle new block transactions successfully but returns {result:?}");
        let unorphaned_txs = result.unwrap();
        let (populated_txs, orphans) = mining_manager.get_all_transactions(TransactionQuery::All);
        assert_eq!(
            unorphaned_txs.len(),
            child_txs.len() - SKIPPED_TXS,
            "the mempool is expected to have unorphaned all but one child transactions after all but one parent transactions were accepted by the consensus: expected: {}, got: {}",
            unorphaned_txs.len(),
            child_txs.len() - SKIPPED_TXS
        );
        assert_eq!(
            child_txs.len() - SKIPPED_TXS,
            populated_txs.len(),
            "the mempool is expected to contain all but one child transactions after all but one parent transactions were accepted by the consensus: expected: {}, got: {}",
            child_txs.len() - SKIPPED_TXS,
            populated_txs.len()
        );
        for populated in populated_txs.iter() {
            assert!(
                contained_by(populated.id(), &unorphaned_txs),
                "mempool transaction {} should exist in the unorphaned transactions",
                populated.id()
            );
            assert!(
                contained_by(populated.id(), &child_txs),
                "mempool transaction {} should exist in the child transactions",
                populated.id()
            );
        }
        for child in child_txs.iter().skip(SKIPPED_TXS) {
            assert!(
                contained_by(child.id(), &unorphaned_txs),
                "child transaction {} should exist in the unorphaned transactions",
                child.id()
            );
            assert!(contained_by(child.id(), &populated_txs), "child transaction {} should exist in the mempool", child.id());
        }
        assert_eq!(
            SKIPPED_TXS,
            orphans.len(),
            "the orphan pool is expected to contain one child transaction after all but one parent transactions were accepted by the consensus: expected: {}, got: {}",
            SKIPPED_TXS,
            orphans.len()
        );
        for orphan in orphans.iter() {
            assert!(
                contained_by(orphan.id(), &child_txs),
                "orphan transaction {} should exist in the child transactions",
                orphan.id()
            );
        }
        for child in child_txs.iter().take(SKIPPED_TXS) {
            assert!(contained_by(child.id(), &orphans), "child transaction {} should exist in the orphan pool", child.id());
        }

        // Build a new block template with all ready transactions, meaning all child transactions but one.
        // Note that the call to get_block_template will actually build a new block template and not use the
        // cached block because clear_block_template was called manually. This call is normally initiated by
        // the flow context OnNewBlockTemplate but wasn't in the context of this unit test.
        let result = mining_manager.get_block_template(consensus.as_ref(), &miner_data);
        assert!(result.is_ok(), "failed at getting a block template");

        let template = result.unwrap();
        assert_eq!(
            populated_txs.len(),
            template.block.transactions.len() - 1,
            "build block template should contain all ready child transactions: expected: {}, got: {}",
            populated_txs.len(),
            template.block.transactions.len() - 1
        );
        for block_tx in template.block.transactions.iter().skip(1) {
            assert!(
                contained_by(block_tx.id(), &child_txs),
                "transaction {} in the built block template does not exist in ready child transactions",
                block_tx.id()
            );
        }
        for child in child_txs.iter().skip(SKIPPED_TXS) {
            assert!(
                contained_by(child.id(), &template.block.transactions),
                "child transaction {} in the mempool was ready but is not found in the built block template",
                child.id()
            )
        }

        // Simulate the built block being added to consensus
        mining_manager.clear_block_template();
        let added_child_txs = child_txs.iter().skip(SKIPPED_TXS).cloned().collect::<Vec<_>>();
        added_child_txs.iter().for_each(|x| consensus.add_transaction(x.clone(), 2));
        let result =
            mining_manager.handle_new_block_transactions(consensus.as_ref(), 4, &build_block_transactions(added_child_txs.iter()));
        assert!(result.is_ok(), "mining manager should handle new block transactions successfully but returns {result:?}");

        let unorphaned_txs = result.unwrap();
        let (populated_txs, orphans) = mining_manager.get_all_transactions(TransactionQuery::All);
        assert_eq!(
            0,
            unorphaned_txs.len(),
            "the unorphaned transaction set should be empty: expected: {}, got: {}",
            0,
            unorphaned_txs.len()
        );
        assert_eq!(0, populated_txs.len(), "the mempool should be empty: expected: {}, got: {}", 0, populated_txs.len());
        assert_eq!(
            1,
            orphans.len(),
            "the orphan pool should contain one remaining child transaction: expected: {}, got: {}",
            1,
            orphans.len()
        );

        // Add the remaining parent transaction into the mempool
        let result = mining_manager.validate_and_insert_transaction(
            consensus.as_ref(),
            parent_txs[0].clone(),
            Priority::Low,
            Orphan::Allowed,
            RbfPolicy::Forbidden,
        );
        assert!(result.is_ok(), "the insertion of the remaining parent transaction in the mempool failed");
        let unorphaned_txs = result.unwrap().accepted;
        let (populated_txs, orphans) = mining_manager.get_all_transactions(TransactionQuery::All);
        assert_eq!(
            unorphaned_txs.len(),
            SKIPPED_TXS + 1,
            "the mempool is expected to have unorphaned the remaining child transaction after the matching parent transaction was inserted into the mempool: expected: {}, got: {}",
            SKIPPED_TXS + 1,
            unorphaned_txs.len()
        );
        assert_eq!(
            SKIPPED_TXS + SKIPPED_TXS,
            populated_txs.len(),
            "the mempool is expected to contain the remaining child/parent transactions pair: expected: {}, got: {}",
            SKIPPED_TXS + SKIPPED_TXS,
            populated_txs.len()
        );
        for parent in parent_txs.iter().take(SKIPPED_TXS) {
            assert!(
                contained_by(parent.id(), &populated_txs),
                "mempool transaction {} should exist in the remaining parent transactions",
                parent.id()
            );
        }
        for child in child_txs.iter().take(SKIPPED_TXS) {
            assert!(
                contained_by(child.id(), &populated_txs),
                "mempool transaction {} should exist in the remaining child transactions",
                child.id()
            );
        }
        assert_eq!(0, orphans.len(), "the orphan pool is expected to be empty: {}, got: {}", 0, orphans.len());
    }

    /// test_high_priority_transactions verifies that inserting a high priority orphan transaction when the orphan pool is full
    /// evicts a low-priority transaction, if available, or fails if the pool is already filled with high priority transactions.
    #[test]
    fn test_high_priority_transactions() {
        struct TestStep {
            name: &'static str,
            priority: Priority,
            should_enter_orphan_pool: bool,
            should_unorphan: bool,
        }

        impl TestStep {
            fn insert_result(&self) -> &'static str {
                match self.should_enter_orphan_pool {
                    false => "rejected by",
                    true => "inserted into",
                }
            }

            fn parent_insert_result(&self) -> &'static str {
                match (self.should_enter_orphan_pool, self.should_unorphan) {
                    (false, _) => "rejected by",
                    (true, false) => "remove from",
                    (true, true) => "inserted into",
                }
            }
        }

        let tests = [
            TestStep {
                name: "low-priority transaction into an empty orphan pool",
                priority: Priority::Low,
                should_enter_orphan_pool: true,
                should_unorphan: false,
            },
            TestStep {
                name: "high-priority transaction into a non-full orphan pool",
                priority: Priority::High,
                should_enter_orphan_pool: true,
                should_unorphan: true,
            },
            TestStep {
                name: "high-priority transaction into an orphan pool having some low-priority tx",
                priority: Priority::High,
                should_enter_orphan_pool: true,
                should_unorphan: true,
            },
            TestStep {
                name: "low-priority transaction into an orphan pool filled with high-priority only txs",
                priority: Priority::Low,
                should_enter_orphan_pool: false,
                should_unorphan: false,
            },
            TestStep {
                name: "high-priority transaction into an orphan pool filled with high-priority only txs",
                priority: Priority::Low,
                should_enter_orphan_pool: false,
                should_unorphan: false,
            },
        ];

        let consensus = Arc::new(ConsensusMock::new());
        let mut config =
            Config::build_default(TARGET_TIME_PER_BLOCK, false, BlockMassLimits::with_shared_limit(MAX_BLOCK_MASS), BLOCK_LANE_LIMITS);
        // Limit the orphan pool to 2 transactions
        config.maximum_orphan_transaction_count = 2;
        let counters = Arc::new(MiningCounters::default());
        let mining_manager = MiningManager::with_config(config.clone(), ForkActivation::never(), None, counters);

        // Create pairs of transaction parent-and-child pairs according to the test vector
        let (parent_txs, child_txs) = create_arrays_of_parent_and_children_transactions(&consensus, tests.len());

        // Try submit children while rejecting orphans
        for (tx, test) in child_txs.iter().zip(tests.iter()) {
            let result = mining_manager.validate_and_insert_transaction(
                consensus.as_ref(),
                tx.clone(),
                test.priority,
                Orphan::Forbidden,
                RbfPolicy::Forbidden,
            );
            assert!(result.is_err(), "mempool should reject an orphan transaction with {:?} when asked to do so", test.priority);
            if let Err(MiningManagerError::MempoolError(RuleError::RejectDisallowedOrphan(transaction_id))) = result {
                assert_eq!(
                    tx.id(),
                    transaction_id,
                    "the error returned by the mempool should include id {} but provides {}",
                    tx.id(),
                    transaction_id
                );
            } else {
                panic!(
                    "the nested error returned by the mempool should be variant RuleError::RejectDisallowedOrphan but is {:?}",
                    result.err().unwrap()
                );
            }
        }

        // Try submit children while accepting orphans
        for (tx, test) in child_txs.iter().zip(tests.iter()) {
            let result = mining_manager.validate_and_insert_transaction(
                consensus.as_ref(),
                tx.clone(),
                test.priority,
                Orphan::Allowed,
                RbfPolicy::Forbidden,
            );
            assert_eq!(
                test.should_enter_orphan_pool,
                result.is_ok(),
                "{}: child transaction should be {} the orphan pool",
                test.name,
                test.insert_result()
            );
            if let Ok(unorphaned_txs) = result {
                assert!(unorphaned_txs.accepted.is_empty(), "mempool should unorphan no transaction since it only contains orphans");
            } else if let Err(MiningManagerError::MempoolError(RuleError::RejectOrphanPoolIsFull(pool_len, config_len))) = result {
                assert_eq!(
                    (config.maximum_orphan_transaction_count as usize, config.maximum_orphan_transaction_count),
                    (pool_len, config_len),
                    "the error returned by the mempool should include id {:?} but provides {:?}",
                    (config.maximum_orphan_transaction_count as usize, config.maximum_orphan_transaction_count),
                    (pool_len, config_len),
                );
            } else {
                panic!(
                    "the nested error returned by the mempool should be variant RuleError::RejectOrphanPoolIsFull but is {:?}",
                    result.err().unwrap()
                );
            }
        }

        // Submit all the parents
        for (i, (tx, test)) in parent_txs.iter().zip(tests.iter()).enumerate() {
            let result = mining_manager.validate_and_insert_transaction(
                consensus.as_ref(),
                tx.clone(),
                test.priority,
                Orphan::Allowed,
                RbfPolicy::Forbidden,
            );
            assert!(result.is_ok(), "mempool should accept a valid transaction with {:?} when asked to do so", test.priority,);
            let unorphaned_txs = &result.as_ref().unwrap().accepted;
            assert_eq!(
                test.should_unorphan,
                unorphaned_txs.len() > 1,
                "{}: child transaction should have been {} the orphan pool",
                test.name,
                test.parent_insert_result()
            );
            if unorphaned_txs.len() > 1 {
                assert_eq!(unorphaned_txs[1].id(), child_txs[i].id(), "the unorphaned transaction should match the inserted parent");
            }
        }
    }

    /// test_revalidate_high_priority_transactions verifies that a transaction spending an output of a transaction initially
    /// accepted by the consensus is later removed from the mempool when the funding transaction gets invalidated in consensus
    /// by a reorg.
    #[test]
    fn test_revalidate_high_priority_transactions() {
        let consensus = Arc::new(ConsensusMock::new());
        let mining_manager = default_mining_manager();

        // Create two valid transactions that double-spend each other (child_tx_1, child_tx_2)
        let (parent_tx, child_tx_1) = create_parent_and_children_transactions(&consensus, vec![3000 * SOMPI_PER_KASPA]);
        consensus.add_transaction(parent_tx, 0);

        let mut child_tx_2 = child_tx_1.clone();
        child_tx_2.outputs[0].value -= 1; // decrement value to change id
        child_tx_2.finalize();

        // Simulate: Mine 1 block with confirming child_tx_1 and 2 blocks confirming child_tx_2, so that
        // child_tx_2 is accepted
        consensus.add_transaction(child_tx_2.clone(), 3);

        // Add to mempool a transaction that spends child_tx_2 (as high priority)
        let spending_tx = create_transaction(&child_tx_2, MINIMUM_FLAT_TX_FEE_SOMPI);
        let result = mining_manager.validate_and_insert_transaction(
            consensus.as_ref(),
            spending_tx.clone(),
            Priority::High,
            Orphan::Allowed,
            RbfPolicy::Forbidden,
        );
        assert!(result.is_ok(), "the insertion in the mempool of the spending transaction failed");

        // Revalidate, to make sure spending_tx is still valid
        let (tx, mut rx) = unbounded_channel();
        mining_manager.revalidate_high_priority_transactions(consensus.as_ref(), tx);
        let result = rx.blocking_recv();
        assert!(result.is_some(), "the revalidation of high-priority transactions must yield one message");
        assert_eq!(
            Err(TryRecvError::Disconnected),
            rx.try_recv(),
            "the revalidation of high-priority transactions must yield exactly one message"
        );
        let valid_txs = result.unwrap();
        assert_eq!(1, valid_txs.len(), "the revalidated transaction count is wrong: expected: {}, got: {}", 1, valid_txs.len());
        assert_eq!(spending_tx.id(), valid_txs[0], "the revalidated transaction is not the right one");

        // Simulate: Mine 2 more blocks on top of tip1, to re-org out child_tx_1, thus making spending_tx invalid
        consensus.add_transaction(child_tx_1, 1);
        consensus.set_status(spending_tx.id(), Err(TxRuleError::MissingTxOutpoints));

        // Make sure spending_tx is still in mempool
        assert!(
            mining_manager.get_transaction(&spending_tx.id(), TransactionQuery::TransactionsOnly).is_some(),
            "the spending transaction is no longer in the mempool"
        );

        // Revalidate again, this time valid_txs should be empty
        let (tx, mut rx) = unbounded_channel();
        mining_manager.revalidate_high_priority_transactions(consensus.as_ref(), tx);
        assert_eq!(
            Err(TryRecvError::Disconnected),
            rx.try_recv(),
            "the revalidation of high-priority transactions must yield no message"
        );

        // And the mempool should be empty too
        let (populated_txs, orphan_txs) = mining_manager.get_all_transactions(TransactionQuery::All);
        assert!(populated_txs.is_empty(), "mempool should be empty");
        assert!(orphan_txs.is_empty(), "orphan pool should be empty");
    }

    /// test_modify_block_template verifies that modifying a block template changes coinbase data correctly.
    #[test]
    fn test_modify_block_template() {
        let consensus = Arc::new(ConsensusMock::new());
        let mining_manager = default_mining_manager();

        // Before each parent transaction we add a transaction that funds it and insert the funding transaction in the consensus.
        const TX_PAIRS_COUNT: usize = 12;
        let (parent_txs, child_txs) = create_arrays_of_parent_and_children_transactions(&consensus, TX_PAIRS_COUNT);

        for (parent_tx, child_tx) in parent_txs.iter().zip(child_txs.iter()) {
            let result = mining_manager.validate_and_insert_transaction(
                consensus.as_ref(),
                parent_tx.clone(),
                Priority::Low,
                Orphan::Allowed,
                RbfPolicy::Forbidden,
            );
            assert!(result.is_ok(), "the mempool should accept the valid parent transaction {}", parent_tx.id());
            let result = mining_manager.validate_and_insert_transaction(
                consensus.as_ref(),
                child_tx.clone(),
                Priority::Low,
                Orphan::Allowed,
                RbfPolicy::Forbidden,
            );
            assert!(result.is_ok(), "the mempool should accept the valid child transaction {}", parent_tx.id());
        }

        // Collect all parent transactions for the next block template.
        // They are ready since they have no parents in the mempool.
        let transactions = mining_manager.build_selector(consensus.as_ref()).select_transactions();
        assert_eq!(
            TX_PAIRS_COUNT,
            transactions.len(),
            "the mempool should provide all parent transactions as candidates for the next block template"
        );
        parent_txs.iter().for_each(|x| {
            assert!(
                transactions.iter().any(|tx| tx.id() == x.id()),
                "the parent transaction {} should be candidate for the next block template",
                x.id()
            );
        });

        // Test modify block template
        sweep_compare_modified_template_to_built(consensus.as_ref(), Prefix::Testnet, &mining_manager, transactions);

        // TODO: extend the test according to the golang scenario
    }

    // This is a sanity test for the mempool eviction policy. We check that if the mempool reached to its maximum
    // (in bytes) a high paying transaction will evict as much transactions as needed so it can enter the
    // mempool.
    // TODO: Add a test where we try to add a heavy transaction with fee rate that's higher than some of the mempool
    // transactions, but not enough, so the transaction will be rejected nonetheless.
    #[test]
    fn test_evict() {
        const TX_COUNT: usize = 10;
        let txs = (0..TX_COUNT).map(|i| create_transaction_with_utxo_entry(i as u32, 0)).collect_vec();

        let consensus = Arc::new(ConsensusMock::new());
        let counters = Arc::new(MiningCounters::default());
        let mut config =
            Config::build_default(TARGET_TIME_PER_BLOCK, false, BlockMassLimits::with_shared_limit(MAX_BLOCK_MASS), BLOCK_LANE_LIMITS);
        let tx_size = txs[0].mempool_estimated_bytes();
        let size_limit = TX_COUNT * tx_size;
        config.mempool_size_limit = size_limit;
        let mining_manager = MiningManager::with_config(config, ForkActivation::never(), None, counters);

        for tx in txs {
            validate_and_insert_mutable_transaction(&mining_manager, consensus.as_ref(), tx).unwrap();
        }
        assert_eq!(mining_manager.get_all_transactions(TransactionQuery::TransactionsOnly).0.len(), TX_COUNT);
        let high_fee = MAX_BLOCK_MASS * DEFAULT_MINIMUM_RELAY_TRANSACTION_FEE / 1000;

        let heavy_tx_low_fee = {
            let mut heavy_tx = create_transaction_with_utxo_entry(TX_COUNT as u32, 0);
            let mut inner_tx = (*(heavy_tx.tx)).clone();
            inner_tx.payload = vec![0u8; TX_COUNT / 2 * tx_size - inner_tx.estimate_mem_bytes()];
            heavy_tx.tx = inner_tx.into();
            heavy_tx.calculated_fee = Some(MINIMUM_FLAT_TX_FEE_SOMPI * 2081 / 1000);
            heavy_tx
        };
        assert!(validate_and_insert_mutable_transaction(&mining_manager, consensus.as_ref(), heavy_tx_low_fee.clone()).is_err());
        assert_eq!(mining_manager.get_all_transactions(TransactionQuery::TransactionsOnly).0.len(), TX_COUNT);

        let heavy_tx_high_fee = {
            let mut heavy_tx = create_transaction_with_utxo_entry(TX_COUNT as u32 + 1, 0);
            let mut inner_tx = (*(heavy_tx.tx)).clone();
            inner_tx.payload = vec![0u8; TX_COUNT / 2 * tx_size - inner_tx.estimate_mem_bytes()];
            heavy_tx.tx = inner_tx.into();
            heavy_tx.calculated_fee = Some(MINIMUM_FLAT_TX_FEE_SOMPI * 500);
            heavy_tx
        };
        validate_and_insert_mutable_transaction(&mining_manager, consensus.as_ref(), heavy_tx_high_fee.clone()).unwrap();
        assert_eq!(mining_manager.get_all_transactions(TransactionQuery::TransactionsOnly).0.len(), TX_COUNT - 5);
        assert!(mining_manager.get_estimated_size() <= size_limit);

        let too_big_tx = {
            let mut heavy_tx = create_transaction_with_utxo_entry(TX_COUNT as u32 + 2, 0);
            let mut inner_tx = (*(heavy_tx.tx)).clone();
            inner_tx.payload = vec![0u8; size_limit];
            heavy_tx.tx = inner_tx.into();
            heavy_tx.calculated_fee = Some(MINIMUM_FLAT_TX_FEE_SOMPI * 500);
            heavy_tx
        };
        assert!(validate_and_insert_mutable_transaction(&mining_manager, consensus.as_ref(), too_big_tx.clone()).is_err());
    }

    #[test]
    fn test_realtime_feerate_estimations_respect_minimum_standard_feerate() {
        let minimum_feerate = DEFAULT_MINIMUM_RELAY_TRANSACTION_FEE as f64 / 1000.0;

        for tx_count in [0, 1, 10, 100, 500] {
            let consensus = Arc::new(ConsensusMock::new());
            let mining_manager = default_mining_manager();

            for i in 0..tx_count {
                let tx = create_transaction_with_utxo_entry(i, 0);
                validate_and_insert_mutable_transaction(&mining_manager, consensus.as_ref(), tx).unwrap();
            }

            let estimations = mining_manager.get_realtime_feerate_estimations();
            for bucket in estimations.ordered_buckets() {
                assert!(
                    bucket.feerate >= minimum_feerate,
                    "mempool with {tx_count} txs returned bucket feerate {} below minimum standard feerate {}",
                    bucket.feerate,
                    minimum_feerate
                );
            }
        }
    }

    fn validate_and_insert_mutable_transaction(
        mining_manager: &MiningManager,
        consensus: &dyn ConsensusApi,
        tx: MutableTransaction,
    ) -> Result<TransactionInsertion, MiningManagerError> {
        mining_manager.validate_and_insert_mutable_transaction(consensus, tx, Priority::Low, Orphan::Allowed, RbfPolicy::Forbidden)
    }

    fn sweep_compare_modified_template_to_built(
        consensus: &dyn ConsensusApi,
        address_prefix: Prefix,
        mining_manager: &MiningManager,
        transactions: Vec<Transaction>,
    ) {
        let transactions = transactions.into_iter().map(Arc::new).collect::<Vec<_>>();
        for _ in 0..4 {
            // Run a few times to get more randomness
            compare_modified_template_to_built(
                consensus,
                address_prefix,
                mining_manager,
                transactions.clone(),
                OpType::Usual,
                OpType::Usual,
            );
            compare_modified_template_to_built(
                consensus,
                address_prefix,
                mining_manager,
                transactions.clone(),
                OpType::Edcsa,
                OpType::Edcsa,
            );
        }
        compare_modified_template_to_built(
            consensus,
            address_prefix,
            mining_manager,
            transactions.clone(),
            OpType::True,
            OpType::Usual,
        );
        compare_modified_template_to_built(
            consensus,
            address_prefix,
            mining_manager,
            transactions.clone(),
            OpType::Usual,
            OpType::True,
        );
        compare_modified_template_to_built(
            consensus,
            address_prefix,
            mining_manager,
            transactions.clone(),
            OpType::Edcsa,
            OpType::Usual,
        );
        compare_modified_template_to_built(
            consensus,
            address_prefix,
            mining_manager,
            transactions.clone(),
            OpType::Usual,
            OpType::Edcsa,
        );
        compare_modified_template_to_built(
            consensus,
            address_prefix,
            mining_manager,
            transactions.clone(),
            OpType::Empty,
            OpType::Usual,
        );
        compare_modified_template_to_built(consensus, address_prefix, mining_manager, transactions, OpType::Usual, OpType::Empty);
    }

    fn compare_modified_template_to_built(
        consensus: &dyn ConsensusApi,
        address_prefix: Prefix,
        mining_manager: &MiningManager,
        transactions: Vec<Arc<Transaction>>,
        first_op: OpType,
        second_op: OpType,
    ) {
        let miner_data_1 = generate_new_coinbase(address_prefix, first_op);
        let miner_data_2 = generate_new_coinbase(address_prefix, second_op);

        // Build a fresh template for coinbase2 as a reference
        let builder = mining_manager.block_template_builder();
        let result = builder.build_block_template(
            consensus,
            &miner_data_2,
            Box::new(TakeAllSelector::new(transactions, Policy::new(u64::MAX, BLOCK_LANE_LIMITS))),
            TemplateBuildMode::Standard,
        );
        assert!(result.is_ok(), "build block template failed for miner data 2");
        let expected_template = result.unwrap();

        // Modify to miner_data_1
        let result = BlockTemplateBuilder::modify_block_template(consensus, &miner_data_1, &expected_template);
        assert!(result.is_ok(), "modify block template failed for miner data 1");
        let mut modified_template = result.unwrap();
        // Make sure timestamps are equal before comparing the hash
        if modified_template.block.header.timestamp != expected_template.block.header.timestamp {
            modified_template.block.header.timestamp = expected_template.block.header.timestamp;
            modified_template.block.header.finalize();
        }

        // Compare hashes
        let expected_block = expected_template.clone().block.to_immutable();
        let modified_block = modified_template.clone().block.to_immutable();
        assert_ne!(
            expected_template.block.header.hash, modified_template.block.header.hash,
            "built and modified block templates should have different hashes"
        );
        assert_ne!(expected_block.hash(), modified_block.hash(), "built and modified blocks should have different hashes");

        // And modify back to miner_data_2
        let result = BlockTemplateBuilder::modify_block_template(consensus, &miner_data_2, &modified_template);
        assert!(result.is_ok(), "modify block template failed for miner data 2");
        let mut modified_template_2 = result.unwrap();
        // Make sure timestamps are equal before comparing the hash
        if modified_template_2.block.header.timestamp != expected_template.block.header.timestamp {
            modified_template_2.block.header.timestamp = expected_template.block.header.timestamp;
            modified_template_2.block.header.finalize();
        }

        // Compare hashes
        let modified_block = modified_template_2.clone().block.to_immutable();
        assert_eq!(
            expected_template.block.header.hash, modified_template_2.block.header.hash,
            "built and modified block templates should have same hashes"
        );
        assert_eq!(
            expected_block.hash(),
            modified_block.hash(),
            "built and modified block templates should have same hashes \n\n{expected_block:?}\n\n{modified_block:?}\n\n"
        );
    }

    #[derive(Clone, Debug)]
    enum OpType {
        Usual,
        Edcsa,
        True,
        Empty,
    }

    fn generate_new_coinbase(address_prefix: Prefix, op: OpType) -> MinerData {
        match op {
            OpType::Usual => get_miner_data(address_prefix), // TODO: use lib_kaspa_wallet.CreateKeyPair, util.NewAddressPublicKeyECDSA equivalents
            OpType::Edcsa => get_miner_data(address_prefix), // TODO: use lib_kaspa_wallet.CreateKeyPair, util.NewAddressPublicKey equivalents
            OpType::True => {
                let (script, _) = op_true_script();
                MinerData::new(script, vec![])
            }
            OpType::Empty => MinerData::new(ScriptPublicKey::new(0, scriptvec![]), vec![]),
        }
    }

    fn create_transaction_with_utxo_entry(i: u32, block_daa_score: u64) -> MutableTransaction {
        let previous_outpoint = TransactionOutpoint::new(Hash::default(), i);
        let (script_public_key, redeem_script) = op_true_script();
        let signature_script = pay_to_script_hash_signature_script(redeem_script, vec![]).expect("the redeem script is canonical");

        let input = TransactionInput::new(previous_outpoint, signature_script, MAX_TX_IN_SEQUENCE_NUM, 1);
        let entry = UtxoEntry::new(SOMPI_PER_KASPA, script_public_key.clone(), block_daa_score, true, None);
        let output = TransactionOutput::new(SOMPI_PER_KASPA - MINIMUM_FLAT_TX_FEE_SOMPI, script_public_key);
        let transaction = Transaction::new(TX_VERSION, vec![input], vec![output], 0, SUBNETWORK_ID_NATIVE, 0, vec![]);

        let mut mutable_tx = MutableTransaction::from_tx(transaction);
        mutable_tx.calculated_fee = Some(MINIMUM_FLAT_TX_FEE_SOMPI);
        // Please note: this is the ConsensusMock version of the calculated_mass which differs from Consensus
        let transaction_serialized_size = transaction_estimated_serialized_size(&mutable_tx.tx);
        mutable_tx.calculated_non_contextual_masses =
            Some(NonContextualMasses::new(transaction_serialized_size, transaction_serialized_size));
        mutable_tx.entries[0] = Some(entry);

        mutable_tx
    }

    fn create_and_add_funding_transactions(consensus: &Arc<ConsensusMock>, count: usize) -> Vec<Transaction> {
        // Make the funding amounts always different so that funding txs have different ids
        (0..count)
            .map(|i| {
                let funding_tx = create_transaction_without_input(vec![1_000 * SOMPI_PER_KASPA, 2_500 * SOMPI_PER_KASPA + i as u64]);
                consensus.add_transaction(funding_tx.clone(), 1);
                funding_tx
            })
            .collect_vec()
    }

    fn select_transactions<'a>(transactions: &'a [Transaction], indexes: &'a [usize]) -> impl Iterator<Item = &'a Transaction> {
        indexes.iter().map(|i| &transactions[*i])
    }

    fn create_funded_transaction<'a>(
        txs_to_spend: impl Iterator<Item = &'a Transaction>,
        output_indexes: Vec<usize>,
        change: Option<u64>,
        fee: u64,
    ) -> Transaction {
        create_transaction_with_change(txs_to_spend, output_indexes, change, fee)
    }

    fn create_children_tree(parent: &Transaction, depth: usize) -> Vec<Transaction> {
        let mut tree = vec![];
        let root = [parent.clone()];
        let mut parents = &root[..];
        let mut first_child = 0;
        for _ in 0..depth {
            let mut children = vec![];
            for parent in parents {
                children.extend(parent.outputs.iter().enumerate().map(|(i, output)| {
                    create_transaction_with_change(
                        once(parent),
                        vec![i],
                        Some(output.value / 2),
                        MINIMUM_FLAT_TX_FEE_SOMPI,
                    )
                }));
            }
            tree.extend(children);
            parents = &tree[first_child..];
            first_child = tree.len()
        }
        tree
    }

    fn validate_and_insert_transactions<'a>(
        mining_manager: &MiningManager,
        consensus: &dyn ConsensusApi,
        transactions: impl Iterator<Item = &'a Transaction>,
        priority: Priority,
        orphan: Orphan,
        rbf_policy: RbfPolicy,
    ) {
        transactions.for_each(|transaction| {
            let result = mining_manager.validate_and_insert_transaction(consensus, transaction.clone(), priority, orphan, rbf_policy);
            assert!(result.is_ok(), "the mempool should accept a valid transaction when it is able to populate its UTXO entries");
        });
    }

    fn create_arrays_of_parent_and_children_transactions(
        consensus: &Arc<ConsensusMock>,
        count: usize,
    ) -> (Vec<Transaction>, Vec<Transaction>) {
        // Make the funding amounts always different so that funding txs have different ids
        (0..count)
            .map(|i| {
                create_parent_and_children_transactions(consensus, vec![500 * SOMPI_PER_KASPA, 3_000 * SOMPI_PER_KASPA + i as u64])
            })
            .unzip()
    }

    fn create_parent_and_children_transactions(
        consensus: &Arc<ConsensusMock>,
        funding_amounts: Vec<u64>,
    ) -> (Transaction, Transaction) {
        let funding_tx = create_transaction_without_input(funding_amounts);
        let parent_tx = create_transaction(&funding_tx, MINIMUM_FLAT_TX_FEE_SOMPI);
        let child_tx = create_transaction(&parent_tx, MINIMUM_FLAT_TX_FEE_SOMPI);
        consensus.add_transaction(funding_tx, 1);

        (parent_tx, child_tx)
    }

    fn create_child_and_parent_txs_and_add_parent_to_consensus(consensus: &Arc<ConsensusMock>) -> Transaction {
        let parent_tx = create_transaction_without_input(vec![500 * SOMPI_PER_KASPA]);
        // One sompi above the minimum, so a double spend lowering the fee by one still pays it.
        let child_tx = create_transaction(&parent_tx, MINIMUM_FLAT_TX_FEE_SOMPI + 1);
        consensus.add_transaction(parent_tx, 1);
        child_tx
    }

    fn create_transaction_without_input(output_values: Vec<u64>) -> Transaction {
        let (script_public_key, _) = op_true_script();
        let outputs = output_values.iter().map(|value| TransactionOutput::new(*value, script_public_key.clone())).collect();
        Transaction::new(TX_VERSION, vec![], outputs, 0, SUBNETWORK_ID_NATIVE, 0, vec![])
    }

    fn contained_by<T: AsRef<Transaction>>(transaction_id: TransactionId, transactions: &[T]) -> bool {
        transactions.iter().any(|x| x.as_ref().id() == transaction_id)
    }

    fn into_mempool_result<T>(result: MiningManagerResult<T>) -> RuleResult<()> {
        match result {
            Ok(_) => Ok(()),
            Err(MiningManagerError::MempoolError(err)) => Err(err),
            _ => {
                panic!("result is an unsupported error");
            }
        }
    }

    fn get_dummy_coinbase_tx() -> Transaction {
        Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_NATIVE, 0, vec![])
    }

    fn build_block_transactions<'a>(transactions: impl Iterator<Item = &'a Transaction>) -> Vec<Transaction> {
        let mut block_transactions = vec![get_dummy_coinbase_tx()];
        block_transactions.extend(transactions.cloned());
        block_transactions
    }

    fn get_miner_data(prefix: Prefix) -> MinerData {
        let secp = secp256k1::Secp256k1::new();
        let mut rng = rand::thread_rng();
        let (_sk, pk) = secp.generate_keypair(&mut rng);
        let address = Address::new(prefix, Version::PubKeyECDSA, &pk.serialize());
        let script = pay_to_address_script(&address);
        MinerData::new(script, vec![])
    }

    #[allow(dead_code)]
    fn all_priority_orphan_combinations() -> impl Iterator<Item = (Priority, Orphan)> {
        [Priority::Low, Priority::High]
            .iter()
            .flat_map(|priority| [Orphan::Allowed, Orphan::Forbidden].iter().map(|orphan| (*priority, *orphan)))
    }

    fn all_priority_orphan_rbf_policy_combinations() -> impl Iterator<Item = (Priority, Orphan, RbfPolicy)> {
        [Priority::Low, Priority::High].iter().flat_map(|priority| {
            [Orphan::Allowed, Orphan::Forbidden].iter().flat_map(|orphan| {
                [RbfPolicy::Forbidden, RbfPolicy::Allowed, RbfPolicy::Mandatory]
                    .iter()
                    .map(|rbf_policy| (*priority, *orphan, *rbf_policy))
            })
        })
    }

    fn assert_transaction_count(mining_manager: &MiningManager, expected_count: usize, message: &str) {
        let count = mining_manager.transaction_count(TransactionQuery::TransactionsOnly);
        assert_eq!(expected_count, count, "{message} mempool transaction count: expected {}, got {}", expected_count, count);
    }
}
