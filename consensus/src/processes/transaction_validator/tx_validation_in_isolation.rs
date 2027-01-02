use keryx_inference::{
    AiChallengePayload, AiResponsePayload, MAX_AI_CHALLENGE_PAYLOAD_LEN, MAX_AI_REQUEST_PAYLOAD_LEN_H19, MAX_AI_RESPONSE_PAYLOAD_LEN,
    MIN_AI_CHALLENGE_PAYLOAD_LEN, MIN_AI_REQUEST_PAYLOAD_LEN, MIN_AI_RESPONSE_PAYLOAD_LEN,
};

use super::{
    TransactionValidator,
    errors::{TxResult, TxRuleError},
};
use crate::constants::{MAX_SOMPI, TX_VERSION_TOCCATA};
use keryx_consensus_core::subnets::{
    CoinbaseSubnetwork, NativeSubnetwork, SUBNETWORK_NAMESPACE_LEN, SUBNETWORK_ZERO_TAIL_LEN, Subnetwork,
};
use keryx_consensus_core::tx::Transaction;
use std::collections::HashSet;

impl TransactionValidator {
    /// Performs a variety of transaction validation checks which are independent of any
    /// context -- header or utxo. **Note** that any check performed here should be moved to
    /// header contextual validation if it becomes HF activation dependent. This is bcs we rely
    /// on checks here to be truly independent and avoid calling it multiple times wherever possible
    /// (e.g., BBT relies on mempool in isolation checks even though virtual daa score might have changed)   
    pub fn validate_tx_in_isolation(&self, tx: &Transaction) -> TxResult<()> {
        self.check_transaction_inputs_in_isolation(tx)?;
        self.check_transaction_outputs_in_isolation(tx)?;
        self.check_coinbase_in_isolation(tx)?;

        check_transaction_output_value_ranges(tx)?;
        check_duplicate_transaction_inputs(tx)?;
        check_gas(tx)?;
        check_transaction_subnetwork(tx)?;
        check_ai_payload_len(tx)?;
        check_ai_response_request_hash(tx)?;
        check_ai_challenge_response_hash(tx)?;
        check_transaction_version(tx)?;
        check_tx_version_specific_fields(tx)
    }

    fn check_transaction_inputs_in_isolation(&self, tx: &Transaction) -> TxResult<()> {
        self.check_transaction_inputs_count(tx)?;
        self.check_transaction_signature_scripts(tx)
    }

    fn check_transaction_outputs_in_isolation(&self, tx: &Transaction) -> TxResult<()> {
        self.check_transaction_outputs_count(tx)?;
        self.check_transaction_script_public_keys(tx)
    }

    fn check_coinbase_in_isolation(&self, tx: &Transaction) -> TxResult<()> {
        if !tx.is_coinbase() {
            return Ok(());
        }
        if !tx.inputs.is_empty() {
            return Err(TxRuleError::CoinbaseHasInputs(tx.inputs.len()));
        }

        if tx.storage_mass() > 0 {
            return Err(TxRuleError::CoinbaseNonZeroMassCommitment);
        }

        // Absolute structural bound only (the H3 builder max, 3*(K+1)+4 — see
        // `coinbase_outputs_limit`). The era-exact cap (legacy K+2 pre-H3) is activation-
        // dependent, so it is enforced with header context in the body processor's
        // `check_coinbase_outputs_count` — checks in this module must stay context-free.
        let outputs_limit = crate::processes::coinbase::coinbase_outputs_limit(self.ghostdag_k as u64, true, true);
        if tx.outputs.len() as u64 > outputs_limit {
            return Err(TxRuleError::CoinbaseTooManyOutputs(tx.outputs.len(), outputs_limit));
        }

        for (i, output) in tx.outputs.iter().enumerate() {
            if output.script_public_key.script().len() > self.coinbase_payload_script_public_key_max_len as usize {
                return Err(TxRuleError::CoinbaseScriptPublicKeyTooLong(i));
            }
        }
        Ok(())
    }

    fn check_transaction_outputs_count(&self, tx: &Transaction) -> TxResult<()> {
        if tx.is_coinbase() {
            // Coinbase output count is bounded by the structural builder max in
            // check_coinbase_in_isolation (and era-exactly in the body processor)
            return Ok(());
        }
        if tx.outputs.len() > self.max_tx_outputs {
            return Err(TxRuleError::TooManyOutputs(tx.outputs.len(), self.max_tx_inputs));
        }

        Ok(())
    }

    fn check_transaction_inputs_count(&self, tx: &Transaction) -> TxResult<()> {
        // Coinbase, AiResponse, AiChallenge, openings and request parts are data-publication transactions with no inputs.
        if !tx.is_coinbase() && !tx.is_ai_response() && !tx.is_ai_challenge() && !tx.is_ai_opening() && !tx.is_ai_request_part() && tx.inputs.is_empty() {
            return Err(TxRuleError::NoTxInputs);
        }

        if tx.inputs.len() > self.max_tx_inputs {
            return Err(TxRuleError::TooManyInputs(tx.inputs.len(), self.max_tx_inputs));
        }

        Ok(())
    }

    // The main purpose of this check is to avoid overflows when calculating transaction mass later.
    fn check_transaction_signature_scripts(&self, tx: &Transaction) -> TxResult<()> {
        // TODO(post-toccata): restore this to the const post-activation limit and remove
        // check_transaction_signature_scripts_in_header_context.
        let max_signature_script_len = self.max_signature_script_len.upper_bound();
        if let Some(i) = tx.inputs.iter().position(|input| input.signature_script.len() > max_signature_script_len) {
            return Err(TxRuleError::TooBigSignatureScript(i, max_signature_script_len));
        }

        Ok(())
    }

    // The main purpose of this check is to avoid overflows when calculating transaction mass later.
    fn check_transaction_script_public_keys(&self, tx: &Transaction) -> TxResult<()> {
        if let Some(i) = tx.outputs.iter().position(|out| out.script_public_key.script().len() > self.max_script_public_key_len) {
            return Err(TxRuleError::TooBigScriptPublicKey(i, self.max_script_public_key_len));
        }

        Ok(())
    }
}

fn check_duplicate_transaction_inputs(tx: &Transaction) -> TxResult<()> {
    let mut existing = HashSet::new();
    for input in &tx.inputs {
        if !existing.insert(input.previous_outpoint) {
            return Err(TxRuleError::TxDuplicateInputs);
        }
    }
    Ok(())
}

const ZEROES_19: &[u8; 19] = &[0; 19];

fn check_gas(tx: &Transaction) -> TxResult<()> {
    if tx.gas == 0 {
        return Ok(());
    }

    if tx.version < TX_VERSION_TOCCATA {
        return Err(TxRuleError::TxHasGas("gas is only allowed for Toccata-or-newer tx versions"));
    }

    // Only post-Toccata non-system lanes may carry gas; reserved system lanes
    // have a 19-byte zero suffix and must remain gas-free.
    if !matches!(tx.subnetwork_id.as_bytes(), [_x, rest @ ..] if rest == ZEROES_19) {
        return Ok(());
    }

    Err(TxRuleError::TxHasGas("native / system subnetworks must use zero gas"))
}

fn check_transaction_version(tx: &Transaction) -> TxResult<()> {
    if tx.version > TX_VERSION_TOCCATA {
        return Err(TxRuleError::UnknownTxVersion(tx.version));
    }
    Ok(())
}

fn check_transaction_output_value_ranges(tx: &Transaction) -> TxResult<()> {
    let mut total: u64 = 0;
    for (i, output) in tx.outputs.iter().enumerate() {
        if output.value == 0 {
            return Err(TxRuleError::TxOutZero(i));
        }

        if output.value > MAX_SOMPI {
            return Err(TxRuleError::TxOutTooHigh(i));
        }

        if let Some(new_total) = total.checked_add(output.value) {
            total = new_total
        } else {
            return Err(TxRuleError::OutputsValueOverflow);
        }

        if total > MAX_SOMPI {
            return Err(TxRuleError::TotalTxOutTooHigh);
        }
    }

    Ok(())
}

fn check_transaction_subnetwork(tx: &Transaction) -> TxResult<()> {
    const ZEROES_16: &[u8; SUBNETWORK_ZERO_TAIL_LEN] = &[0; SUBNETWORK_ZERO_TAIL_LEN];

    // KIP-21 subnetwork ID shape, checked in priority order:
    // - `[x, 0×19]` (19-byte zero suffix): reserved system ID. Only NATIVE and
    //   COINBASE first bytes and the inference subnetworks are valid; every other `x`
    //   is reserved for future system use and rejected.
    // - `[namespace (4 bytes), 0×16]`: user lane. Any first byte is allowed.
    //   Since the 19-suffix case is handled above, at least one of
    //   `bytes[1..4]` is non-zero, so the namespace is never all-zero here.
    //   Gated behind the Toccata HF.
    // - Any other shape: rejected.
    match tx.subnetwork_id.as_bytes() {
        // Native and coinbase (reserved) subnetwork IDs are always allowed
        [NativeSubnetwork::FIRST_BYTE, rest @ ..] | [CoinbaseSubnetwork::FIRST_BYTE, rest @ ..] if rest == ZEROES_19 => Ok(()),
        _ if tx.subnetwork_id.is_ai() => Ok(()),
        [_x, rest @ ..] if rest == ZEROES_19 => Err(TxRuleError::SubnetworksDisabled(tx.subnetwork_id)),
        bytes if tx.version >= TX_VERSION_TOCCATA && &bytes[SUBNETWORK_NAMESPACE_LEN..] == ZEROES_16 => Ok(()),
        _ => Err(TxRuleError::SubnetworksDisabled(tx.subnetwork_id)),
    }
}

fn check_ai_response_request_hash(tx: &Transaction) -> TxResult<()> {
    if !tx.is_ai_response() {
        return Ok(());
    }
    match AiResponsePayload::deserialize(&tx.payload) {
        None => Err(TxRuleError::AiPayloadTooShort(tx.payload.len(), MIN_AI_RESPONSE_PAYLOAD_LEN)),
        Some(r) if r.request_hash == [0u8; 32] => Err(TxRuleError::AiResponseNullRequestHash),
        _ => Ok(()),
    }
}

fn check_ai_payload_len(tx: &Transaction) -> TxResult<()> {
    let (min, max) = if tx.is_ai_request() {
        (MIN_AI_REQUEST_PAYLOAD_LEN, MAX_AI_REQUEST_PAYLOAD_LEN_H19)
    } else if tx.is_ai_response() {
        (MIN_AI_RESPONSE_PAYLOAD_LEN, MAX_AI_RESPONSE_PAYLOAD_LEN)
    } else if tx.is_ai_challenge() {
        (MIN_AI_CHALLENGE_PAYLOAD_LEN, MAX_AI_CHALLENGE_PAYLOAD_LEN)
    } else if tx.is_ai_opening() {
        (keryx_verifiable_inference::opening::MIN_PAYLOAD_LEN, keryx_verifiable_inference::opening::MAX_PAYLOAD_LEN)
    } else if tx.is_ai_request_part() {
        (keryx_inference::MIN_AI_REQUEST_PART_PAYLOAD_LEN, keryx_inference::MAX_AI_REQUEST_PART_PAYLOAD_LEN)
    } else if tx.is_krx_rate() {
        (keryx_consensus_core::krx_rate::PUBLICATION_LEN, keryx_consensus_core::krx_rate::PUBLICATION_LEN)
    } else if tx.is_reward_grid() {
        use keryx_consensus_core::{model_schedule as model, reward_grid as grid};
        if model::is_model_publication(&tx.payload) {
            (model::MODEL_PUBLICATION_LEN_MIN, model::MODEL_PUBLICATION_LEN_MAX)
        } else {
            (grid::PUBLICATION_LEN_MIN, grid::PUBLICATION_LEN_MAX)
        }
    } else {
        return Ok(());
    };
    let len = tx.payload.len();
    if len < min {
        return Err(TxRuleError::AiPayloadTooShort(len, min));
    }
    if len > max {
        return Err(TxRuleError::AiPayloadTooLong(len, max));
    }
    Ok(())
}

fn check_ai_challenge_response_hash(tx: &Transaction) -> TxResult<()> {
    if !tx.is_ai_challenge() {
        return Ok(());
    }
    match AiChallengePayload::deserialize(&tx.payload) {
        None => Err(TxRuleError::AiPayloadTooShort(tx.payload.len(), MIN_AI_CHALLENGE_PAYLOAD_LEN)),
        Some(c) if c.response_hash == [0u8; 32] => Err(TxRuleError::AiChallengeNullResponseHash),
        _ => Ok(()),
    }
}

fn check_tx_version_specific_fields(tx: &Transaction) -> TxResult<()> {
    if tx.version > 0 {
        for (i, input) in tx.inputs.iter().enumerate() {
            if let Some(sig_op_count) = input.compute_commit.sig_op_count() {
                return Err(TxRuleError::SigopCountInV1(i, sig_op_count));
            }
        }
    } else {
        for (i, input) in tx.inputs.iter().enumerate() {
            if let Some(compute_budget) = input.compute_commit.compute_budget() {
                return Err(TxRuleError::ComputeBudgetInV0(i, compute_budget));
            }
        }

        for (i, output) in tx.outputs.iter().enumerate() {
            if output.covenant.is_some() {
                return Err(TxRuleError::CovenantBindingInV0(i));
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use keryx_consensus_core::{
        constants::{TX_VERSION, TX_VERSION_TOCCATA},
        subnets::{SUBNETWORK_ID_COINBASE, SUBNETWORK_ID_NATIVE, SubnetworkId},
        tx::{
            ComputeCommit, ScriptPublicKey, Transaction, TransactionId, TransactionInput, TransactionOutpoint, TransactionOutput,
            scriptvec,
        },
    };
    use keryx_core::assert_match;

    use crate::{
        params::{ForkActivation, MAINNET_PARAMS},
        processes::transaction_validator::{TransactionValidator, errors::TxRuleError, tx_validation_in_header_context::LockTimeArg},
    };

    /// Private inference: a signed AiResponse carrying an inline body is a valid payload in
    /// isolation up to the extended maximum (the era gate lives in header/UTXO context), an
    /// oversized or malformed one is not.
    #[test]
    fn ai_response_inline_body_lengths_in_isolation() {
        use keryx_consensus_core::subnets::SUBNETWORK_ID_AI_RESPONSE;
        use keryx_inference::{AiResponder, AiResponsePayload, AI_RESPONSE_PAYLOAD_V2_LEN, MAX_AI_RESPONSE_PAYLOAD_LEN, MAX_AI_RESPONSE_PRIVATE_BODY_LEN};

        let params = MAINNET_PARAMS.clone();
        let tv = TransactionValidator::new_for_tests(
            params.max_tx_inputs,
            params.max_tx_outputs,
            params.max_signature_script_len(),
            params.max_script_public_key_len,
            params.coinbase_payload_script_public_key_max_len,
            params.coinbase_maturity(),
            params.ghostdag_k(),
            Default::default(),
        );
        let response = |payload: Vec<u8>| Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_RESPONSE, 0, payload);
        let responder = AiResponder { escrow_pubkey: [0x33u8; 32], signature: [0x44u8; 64] };
        let head = AiResponsePayload::new_v2([7u8; 32], 1, [0x12u8; 34], 1, responder);

        assert_eq!(head.serialize().len(), AI_RESPONSE_PAYLOAD_V2_LEN);
        tv.validate_tx_in_isolation(&response(head.serialize())).unwrap();
        let with_body = head.clone().with_private_body(vec![0xAB; 1_000]).serialize();
        tv.validate_tx_in_isolation(&response(with_body)).unwrap();
        let trace = keryx_inference::TraceCommitment { trace_root: [5u8; 32], n_prompt: 3, n_pos: 9, stage: 2, tokens_root: Some([6u8; 32]) };
        let max_body = head.clone().with_private_body(vec![0xAB; MAX_AI_RESPONSE_PRIVATE_BODY_LEN]).with_trace(trace).serialize();
        assert_eq!(max_body.len(), MAX_AI_RESPONSE_PAYLOAD_LEN);
        tv.validate_tx_in_isolation(&response(max_body)).unwrap();

        let oversized = head.clone().with_private_body(vec![0xAB; MAX_AI_RESPONSE_PRIVATE_BODY_LEN + 1]).serialize();
        assert_match!(
            tv.validate_tx_in_isolation(&response(oversized)),
            Err(TxRuleError::AiPayloadTooLong(_, _)) | Err(TxRuleError::AiPayloadTooShort(_, _))
        );
        let oversized = head.clone().with_private_body(vec![0xAB; MAX_AI_RESPONSE_PRIVATE_BODY_LEN + 1]).with_trace(trace).serialize();
        assert_match!(tv.validate_tx_in_isolation(&response(oversized)), Err(TxRuleError::AiPayloadTooLong(_, _)));
        // A truncated extension header is not a layout at all.
        let mut truncated = head.serialize();
        truncated.extend_from_slice(&[0x01, 0x02]);
        assert_match!(tv.validate_tx_in_isolation(&response(truncated)), Err(TxRuleError::AiPayloadTooShort(_, _)));

        // Openings are input-less data transactions bounded like the other AI payloads.
        use keryx_consensus_core::subnets::SUBNETWORK_ID_AI_OPENING;
        use keryx_verifiable_inference::opening::{MAX_PAYLOAD_LEN, MIN_PAYLOAD_LEN};
        let opening = |len: usize| Transaction::new(TX_VERSION, vec![], vec![], 0, SUBNETWORK_ID_AI_OPENING, 0, vec![1u8; len]);
        tv.validate_tx_in_isolation(&opening(MIN_PAYLOAD_LEN)).unwrap();
        tv.validate_tx_in_isolation(&opening(MAX_PAYLOAD_LEN)).unwrap();
        assert_match!(tv.validate_tx_in_isolation(&opening(MAX_PAYLOAD_LEN + 1)), Err(TxRuleError::AiPayloadTooLong(_, _)));
        assert_match!(tv.validate_tx_in_isolation(&opening(MIN_PAYLOAD_LEN - 1)), Err(TxRuleError::AiPayloadTooShort(_, _)));
    }

    /// AiRequest payloads are valid in isolation up to the private maximum; the era rule that
    /// keeps them at the historical maximum before the gate lives in the block body check.
    #[test]
    fn ai_request_private_lengths_in_isolation() {
        use keryx_consensus_core::subnets::SUBNETWORK_ID_AI_REQUEST;
        use keryx_inference::{MAX_AI_REQUEST_PAYLOAD_LEN, MAX_AI_REQUEST_PAYLOAD_LEN_H19};

        let params = MAINNET_PARAMS.clone();
        let tv = TransactionValidator::new_for_tests(
            params.max_tx_inputs,
            params.max_tx_outputs,
            params.max_signature_script_len(),
            params.max_script_public_key_len,
            params.coinbase_payload_script_public_key_max_len,
            params.coinbase_maturity(),
            params.ghostdag_k(),
            Default::default(),
        );
        let input = || {
            keryx_consensus_core::tx::TransactionInput::new(
                keryx_consensus_core::tx::TransactionOutpoint::new(Default::default(), 0),
                vec![],
                0,
                0,
            )
        };
        let request = |len: usize| Transaction::new(TX_VERSION, vec![input()], vec![], 0, SUBNETWORK_ID_AI_REQUEST, 0, vec![0u8; len]);
        tv.validate_tx_in_isolation(&request(MAX_AI_REQUEST_PAYLOAD_LEN + 1)).unwrap();
        tv.validate_tx_in_isolation(&request(MAX_AI_REQUEST_PAYLOAD_LEN_H19)).unwrap();
        assert_match!(
            tv.validate_tx_in_isolation(&request(MAX_AI_REQUEST_PAYLOAD_LEN_H19 + 1)),
            Err(TxRuleError::AiPayloadTooLong(_, _))
        );
    }

    #[test]
    fn validate_tx_in_isolation_test() {
        let mut params = MAINNET_PARAMS.clone();
        params.max_tx_inputs = 10;
        params.max_tx_outputs = 15;
        let tv = TransactionValidator::new_for_tests(
            params.max_tx_inputs,
            params.max_tx_outputs,
            params.max_signature_script_len(),
            params.max_script_public_key_len,
            params.coinbase_payload_script_public_key_max_len,
            params.coinbase_maturity(),
            params.ghostdag_k(),
            Default::default(),
        );

        let valid_cb = Transaction::new(
            0,
            vec![],
            vec![TransactionOutput {
                value: 0x12a05f200,
                script_public_key: ScriptPublicKey::new(
                    0,
                    scriptvec!(
                        0xa9, 0x14, 0xda, 0x17, 0x45, 0xe9, 0xb5, 0x49, 0xbd, 0x0b, 0xfa, 0x1a, 0x56, 0x99, 0x71, 0xc7, 0x7e, 0xba,
                        0x30, 0xcd, 0x5a, 0x4b, 0x87
                    ),
                ),
                covenant: None,
            }],
            0,
            SUBNETWORK_ID_COINBASE,
            0,
            vec![9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        );

        tv.validate_tx_in_isolation(&valid_cb).unwrap();

        // Structural coinbase output bound = 3*(K+1)+4 (H3 builder max — 3 outputs per mergeset
        // blue + 4 aggregates) plus the H8 reward-mint headroom. The boundary is accepted, one
        // above is rejected. The stricter era-exact caps live in the body processor, not here.
        let structural_max =
            3 * (params.ghostdag_k() as u64 + 1) + 4 + keryx_consensus_core::collateral::MAX_REWARD_MINTS_PER_BLOCK as u64;
        let cb_with = |n: u64| {
            let mut cb = valid_cb.clone();
            cb.outputs = vec![valid_cb.outputs[0].clone(); n as usize];
            cb
        };
        tv.validate_tx_in_isolation(&cb_with(structural_max)).unwrap();
        assert_match!(
            tv.validate_tx_in_isolation(&cb_with(structural_max + 1)),
            Err(TxRuleError::CoinbaseTooManyOutputs(_, _))
        );

        let valid_tx = Transaction::new(
            0,
            vec![TransactionInput {
                previous_outpoint: TransactionOutpoint {
                    transaction_id: TransactionId::from_slice(&[
                        0x03, 0x2e, 0x38, 0xe9, 0xc0, 0xa8, 0x4c, 0x60, 0x46, 0xd6, 0x87, 0xd1, 0x05, 0x56, 0xdc, 0xac, 0xc4, 0x1d,
                        0x27, 0x5e, 0xc5, 0x5f, 0xc0, 0x07, 0x79, 0xac, 0x88, 0xfd, 0xf3, 0x57, 0xa1, 0x87,
                    ]),
                    index: 0,
                },
                signature_script: vec![
                    0x49, // OP_DATA_73
                    0x30, 0x46, 0x02, 0x21, 0x00, 0xc3, 0x52, 0xd3, 0xdd, 0x99, 0x3a, 0x98, 0x1b, 0xeb, 0xa4, 0xa6, 0x3a, 0xd1, 0x5c,
                    0x20, 0x92, 0x75, 0xca, 0x94, 0x70, 0xab, 0xfc, 0xd5, 0x7d, 0xa9, 0x3b, 0x58, 0xe4, 0xeb, 0x5d, 0xce, 0x82, 0x02,
                    0x21, 0x00, 0x84, 0x07, 0x92, 0xbc, 0x1f, 0x45, 0x60, 0x62, 0x81, 0x9f, 0x15, 0xd3, 0x3e, 0xe7, 0x05, 0x5c, 0xf7,
                    0xb5, 0xee, 0x1a, 0xf1, 0xeb, 0xcc, 0x60, 0x28, 0xd9, 0xcd, 0xb1, 0xc3, 0xaf, 0x77, 0x48,
                    0x01, // 73-byte signature
                    0x41, // OP_DATA_65
                    0x04, 0xf4, 0x6d, 0xb5, 0xe9, 0xd6, 0x1a, 0x9d, 0xc2, 0x7b, 0x8d, 0x64, 0xad, 0x23, 0xe7, 0x38, 0x3a, 0x4e, 0x6c,
                    0xa1, 0x64, 0x59, 0x3c, 0x25, 0x27, 0xc0, 0x38, 0xc0, 0x85, 0x7e, 0xb6, 0x7e, 0xe8, 0xe8, 0x25, 0xdc, 0xa6, 0x50,
                    0x46, 0xb8, 0x2c, 0x93, 0x31, 0x58, 0x6c, 0x82, 0xe0, 0xfd, 0x1f, 0x63, 0x3f, 0x25, 0xf8, 0x7c, 0x16, 0x1b, 0xc6,
                    0xf8, 0xa6, 0x30, 0x12, 0x1d, 0xf2, 0xb3, 0xd3, // 65-byte pubkey
                ],
                sequence: u64::MAX,
                compute_commit: ComputeCommit::SigopCount(0.into()),
            }],
            vec![
                TransactionOutput {
                    value: 0x2123e300,
                    script_public_key: ScriptPublicKey::new(
                        0,
                        scriptvec!(
                            0x76, // OP_DUP
                            0xa9, // OP_HASH160
                            0x14, // OP_DATA_20
                            0xc3, 0x98, 0xef, 0xa9, 0xc3, 0x92, 0xba, 0x60, 0x13, 0xc5, 0xe0, 0x4e, 0xe7, 0x29, 0x75, 0x5e, 0xf7,
                            0xf5, 0x8b, 0x32, 0x88, // OP_EQUALVERIFY
                            0xac  // OP_CHECKSIG
                        ),
                    ),
                    covenant: None,
                },
                TransactionOutput {
                    value: 0x108e20f00,
                    script_public_key: ScriptPublicKey::new(
                        0,
                        scriptvec!(
                            0x76, // OP_DUP
                            0xa9, // OP_HASH160
                            0x14, // OP_DATA_20
                            0x94, 0x8c, 0x76, 0x5a, 0x69, 0x14, 0xd4, 0x3f, 0x2a, 0x7a, 0xc1, 0x77, 0xda, 0x2c, 0x2f, 0x6b, 0x52,
                            0xde, 0x3d, 0x7c, 0x88, // OP_EQUALVERIFY
                            0xac  // OP_CHECKSIG
                        ),
                    ),
                    covenant: None,
                },
            ],
            0,
            SUBNETWORK_ID_NATIVE,
            0,
            vec![],
        );

        tv.validate_tx_in_isolation(&valid_tx).unwrap();

        let mut tx: Transaction = valid_tx.clone();
        tx.subnetwork_id = SubnetworkId::from_byte(10); // bytes 3-9 are AI subnetworks
        assert_match!(tv.validate_tx_in_isolation(&tx), Err(TxRuleError::SubnetworksDisabled(_)));

        let mut tx = valid_tx.clone();
        tx.inputs = vec![];
        assert_match!(tv.validate_tx_in_isolation(&tx), Err(TxRuleError::NoTxInputs));

        let mut tx = valid_tx.clone();
        tx.inputs = (0..params.max_tx_inputs + 1).map(|_| valid_tx.inputs[0].clone()).collect();
        assert_match!(tv.validate_tx_in_isolation(&tx), Err(TxRuleError::TooManyInputs(_, _)));

        let mut tx = valid_tx.clone();
        tx.inputs[0].signature_script = vec![0; params.max_signature_script_len().upper_bound() + 1];
        assert_match!(tv.validate_tx_in_isolation(&tx), Err(TxRuleError::TooBigSignatureScript(_, _)));

        let mut forked_params = params.clone();
        forked_params.toccata_activation = ForkActivation::new(100);
        let forked_tv = TransactionValidator::new_for_tests(
            forked_params.max_tx_inputs,
            forked_params.max_tx_outputs,
            forked_params.max_signature_script_len(),
            forked_params.max_script_public_key_len,
            forked_params.coinbase_payload_script_public_key_max_len,
            forked_params.coinbase_maturity(),
            forked_params.ghostdag_k(),
            Default::default(),
        );
        let mut tx = valid_tx.clone();
        tx.inputs[0].signature_script = vec![0; forked_params.prior_max_signature_script_len + 1];
        assert_match!(forked_tv.validate_tx_in_isolation(&tx), Ok(()));
        assert_match!(
            forked_tv.validate_tx_in_header_context(&tx, LockTimeArg::Finalized, 99),
            Err(TxRuleError::TooBigSignatureScript(_, _))
        );
        assert_match!(forked_tv.validate_tx_in_header_context(&tx, LockTimeArg::Finalized, 100), Ok(()));

        let mut tx = valid_tx.clone();
        tx.outputs = (0..params.max_tx_outputs + 1).map(|_| valid_tx.outputs[0].clone()).collect();
        assert_match!(tv.validate_tx_in_isolation(&tx), Err(TxRuleError::TooManyOutputs(_, _)));

        let mut tx = valid_tx.clone();
        tx.outputs[0].script_public_key = ScriptPublicKey::new(0, scriptvec![0u8; params.max_script_public_key_len + 1]);
        assert_match!(tv.validate_tx_in_isolation(&tx), Err(TxRuleError::TooBigScriptPublicKey(_, _)));

        let mut tx = valid_tx.clone();
        tx.inputs.push(tx.inputs[0].clone());
        assert_match!(tv.validate_tx_in_isolation(&tx), Err(TxRuleError::TxDuplicateInputs));

        let mut tx = valid_tx.clone();
        tx.gas = 1;
        assert_match!(tv.validate_tx_in_isolation(&tx), Err(TxRuleError::TxHasGas(_)));

        let mut tx = valid_tx.clone();
        tx.payload = vec![0];
        assert_match!(tv.validate_tx_in_isolation(&tx), Ok(()));

        let mut tx = valid_tx.clone();
        tx.version = 1;
        tx.inputs[0].compute_commit = ComputeCommit::SigopCount(1.into());
        assert_match!(tv.validate_tx_in_isolation(&tx), Err(TxRuleError::SigopCountInV1(_, _)));

        let mut tx = valid_tx.clone();
        tx.version = 0;
        tx.inputs[0].compute_commit = ComputeCommit::ComputeBudget(1.into());
        assert_match!(tv.validate_tx_in_isolation(&tx), Err(TxRuleError::ComputeBudgetInV0(_, _)));

        let mut tx = valid_tx.clone();
        tx.version = TX_VERSION_TOCCATA + 1;
        assert_match!(tv.validate_tx_in_isolation(&tx), Err(TxRuleError::UnknownTxVersion(_)));

        // Test prev version upper bound in header context
        // TODO(post-toccata): turn back into pure in-isolation test
        let mut tx = valid_tx;
        tx.version = TX_VERSION + 1;
        assert_match!(tv.validate_tx_in_header_context(&tx, LockTimeArg::Finalized, 0), Err(TxRuleError::UnknownTxVersion(_)));
    }

    #[test]
    fn only_known_system_subnetworks_are_accepted() {
        // Native, coinbase, AiRequest, AiResponse, AiChallenge, AiOpening, AiRequestPart, KRX rate
        // and reward grid.
        const ACCEPTED: [u8; 9] = [0, 1, 3, 4, 5, 6, 7, 8, 9];
        for version in [TX_VERSION, TX_VERSION_TOCCATA] {
            for byte in 0..=u8::MAX {
                let mut tx = Transaction::new(version, vec![], vec![], 0, SubnetworkId::from_byte(byte), 0, vec![]);
                assert_eq!(super::check_transaction_subnetwork(&tx).is_ok(), ACCEPTED.contains(&byte), "byte {byte} version {version}");
                tx.gas = 1;
                assert_match!(super::check_gas(&tx), Err(TxRuleError::TxHasGas(_)));
            }
        }
    }

    #[test]
    fn check_transaction_subnetwork_shape() {
        use keryx_consensus_core::subnets::{SUBNETWORK_ID_SIZE, SUBNETWORK_NAMESPACE_LEN, SUBNETWORK_ZERO_TAIL_LEN, SubnetworkId};
        use keryx_consensus_core::tx::TransactionOutpoint;

        fn sid(namespace: [u8; SUBNETWORK_NAMESPACE_LEN], tail: [u8; SUBNETWORK_ZERO_TAIL_LEN]) -> SubnetworkId {
            let mut bytes = [0u8; SUBNETWORK_ID_SIZE];
            bytes[..SUBNETWORK_NAMESPACE_LEN].copy_from_slice(&namespace);
            bytes[SUBNETWORK_NAMESPACE_LEN..].copy_from_slice(&tail);
            SubnetworkId::from_bytes(bytes)
        }

        fn tx_with(subnetwork_id: SubnetworkId, version: u16) -> Transaction {
            // Minimal tx: one input + one output so only the subnetwork check is exercised here.
            let input = TransactionInput {
                previous_outpoint: TransactionOutpoint { transaction_id: TransactionId::from_slice(&[0u8; 32]), index: 0 },
                signature_script: vec![],
                sequence: 0,
                compute_commit: ComputeCommit::SigopCount(0.into()),
            };
            let output = TransactionOutput { value: 1, script_public_key: ScriptPublicKey::new(0, scriptvec!(0u8)), covenant: None };
            Transaction::new(version, vec![input], vec![output], 0, subnetwork_id, 0, vec![])
        }

        // Reserved IDs (19-byte zero suffix): native/coinbase only, allowed at any version.
        for version in [TX_VERSION, TX_VERSION_TOCCATA] {
            super::check_transaction_subnetwork(&tx_with(SUBNETWORK_ID_NATIVE, version)).unwrap();
            super::check_transaction_subnetwork(&tx_with(SUBNETWORK_ID_COINBASE, version)).unwrap();
        }

        // [x, 0×19] for any x ∉ {NATIVE, COINBASE, the AI subnetworks} → rejected at every version.
        // The 19-suffix shape is reserved for system use; only the two system
        // first bytes are valid. A namespace of `[x, 0, 0, 0]` must NOT sneak
        // through to the user-lane arm.
        for byte in [0x02u8, 0x0a, 0xff] {
            let reserved_shape = SubnetworkId::from_byte(byte);
            for version in [TX_VERSION, TX_VERSION_TOCCATA] {
                assert_match!(
                    super::check_transaction_subnetwork(&tx_with(reserved_shape, version)),
                    Err(TxRuleError::SubnetworksDisabled(_))
                );
            }
        }

        // User lane [namespace, 0×16] with a non-zero byte in bytes[1..4]
        // — any first byte (including native/coinbase) is accepted post-cov-HF.
        for namespace in [[0x11, 0x22, 0x33, 0x44], [0x00, 0x00, 0x00, 0x01], [0xde, 0xad, 0xbe, 0xef], [0x07, 0x01, 0, 0]] {
            let lane = sid(namespace, [0; SUBNETWORK_ZERO_TAIL_LEN]);
            super::check_transaction_subnetwork(&tx_with(lane, TX_VERSION_TOCCATA)).unwrap();
            // Pre-HF: user lanes are forbidden.
            assert_match!(super::check_transaction_subnetwork(&tx_with(lane, TX_VERSION)), Err(TxRuleError::SubnetworksDisabled(_)));
        }

        // Non-zero tail → rejected even post-HF.
        let mut dirty_tail = [0u8; SUBNETWORK_ZERO_TAIL_LEN];
        dirty_tail[0] = 1;
        let tail_byte_set = sid([0x11, 0, 0, 0], dirty_tail);
        assert_match!(
            super::check_transaction_subnetwork(&tx_with(tail_byte_set, TX_VERSION_TOCCATA)),
            Err(TxRuleError::SubnetworksDisabled(_))
        );
        let mut dirty_tail_last = [0u8; SUBNETWORK_ZERO_TAIL_LEN];
        *dirty_tail_last.last_mut().unwrap() = 0xff;
        let tail_last_set = sid([0, 0, 0, 1], dirty_tail_last);
        assert_match!(
            super::check_transaction_subnetwork(&tx_with(tail_last_set, TX_VERSION_TOCCATA)),
            Err(TxRuleError::SubnetworksDisabled(_))
        );

        let user_lane = sid([0, 0, 0, 1], [0; SUBNETWORK_ZERO_TAIL_LEN]);
        let reserved_shape = SubnetworkId::from_byte(2);
        for (subnetwork_id, version, gas_allowed) in [
            (SUBNETWORK_ID_NATIVE, TX_VERSION_TOCCATA, false),
            (SUBNETWORK_ID_COINBASE, TX_VERSION_TOCCATA, false),
            (reserved_shape, TX_VERSION_TOCCATA, false),
            (user_lane, TX_VERSION, false),
            (user_lane, TX_VERSION_TOCCATA, true),
        ] {
            let mut tx = tx_with(subnetwork_id, version);
            tx.gas = 1;
            assert_match!((super::check_gas(&tx), gas_allowed), (Ok(()), true) | (Err(TxRuleError::TxHasGas(_)), false));
        }
    }
}
