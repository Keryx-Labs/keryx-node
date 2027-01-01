//! Private-inference era rules for AI transactions, shared by the block body check (validity)
//! and mempool admission (the same rule evaluated at the virtual score).

use keryx_consensus_core::{
    collateral::{SERVICE_DRAW_ROUNDS, SERVICE_LEDGER_HORIZON_DAA, private_cohort_seed},
    config::params::{ForkActivation, Lineup, MAX_SPLIT_PROMPT_LEN_IGNITION, max_split_prompt_len_h19},
    tx::Transaction,
};
use keryx_inference::{
    AI_RESPONSE_PAYLOAD_V2_LEN, AiKeyRelease, AiRequestPart, AiRequestPayload, AiResponsePayload, MAX_AI_REQUEST_PAYLOAD_LEN, MAX_AI_REQUEST_PRIVATE_PAYLOAD_LEN,
    MAX_AI_RESPONSE_PRIVATE_BODY_LEN_H15, PrivateRequestEnvelope,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrivateEraViolation {
    /// An AiRequest longer than the historical maximum before the gate.
    RequestTooLongBeforeActivation(usize),
    /// An AiRequest longer than the H14 maximum before H19.
    RequestTooLongBeforeH19(usize),
    /// An AiResponse carrying an inline body before the gate.
    ResponseBodyBeforeActivation(usize),
    /// An AiResponse body longer than the H15 maximum before H19.
    ResponseBodyTooLongBeforeH19(usize),
    /// An AiRequest whose prompt is not a well-formed envelope after the gate.
    RequestNotPrivate(String),
    /// An AiResponse without an inline body once the transition window is over.
    ResponseWithoutBody,
    /// A request part before H19, or one that does not decode or carries anything but its payload.
    BadRequestPart(&'static str),
    /// A KRX rate publication before H19.
    RateBeforeH19,
}

impl std::fmt::Display for PrivateEraViolation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RequestTooLongBeforeActivation(len) => {
                write!(f, "AiRequest payload of {len} bytes exceeds {MAX_AI_REQUEST_PAYLOAD_LEN} before the private-inference activation")
            }
            Self::RequestTooLongBeforeH19(len) => {
                write!(f, "AiRequest payload of {len} bytes exceeds {MAX_AI_REQUEST_PRIVATE_PAYLOAD_LEN} before the H19 activation")
            }
            Self::ResponseBodyBeforeActivation(len) => {
                write!(f, "AiResponse payload of {len} bytes carries an inline body before the private-inference activation")
            }
            Self::ResponseBodyTooLongBeforeH19(len) => {
                write!(f, "AiResponse body of {len} bytes exceeds {MAX_AI_RESPONSE_PRIVATE_BODY_LEN_H15} before the H19 activation")
            }
            Self::RequestNotPrivate(e) => write!(f, "AiRequest prompt is not a private-inference envelope: {e}"),
            Self::ResponseWithoutBody => write!(f, "AiResponse carries no inline private body"),
            Self::BadRequestPart(e) => write!(f, "AiRequestPart {e}"),
            Self::RateBeforeH19 => write!(f, "KRX rate before the H19 activation"),
        }
    }
}

/// Checks one transaction against the private-inference era at `daa_score`.
///
/// Before the gate: an AiRequest stays within the historical maximum and an AiResponse carries no
/// inline body. From the gate on: every AiRequest prompt is a well-formed envelope. From the gate
/// plus the ledger horizon on: every AiResponse carries an inline body. An AiRequest grows past the
/// H14 maximum, or sends its prompt in parts, from H19 only.
pub fn check_private_inference_era_in(tx: &Transaction, daa_score: u64, activation: ForkActivation, h19_activation: ForkActivation, key_release_activation: ForkActivation, ignition_activation: ForkActivation) -> Result<(), PrivateEraViolation> {
    if tx.is_krx_rate() && !h19_activation.is_active(daa_score) {
        return Err(PrivateEraViolation::RateBeforeH19);
    }
    if tx.is_ai_request_part() {
        if !h19_activation.is_active(daa_score) {
            return Err(PrivateEraViolation::BadRequestPart("before the H19 activation"));
        }
        if tx.version != 0 || !tx.inputs.is_empty() || !tx.outputs.is_empty() || tx.lock_time != 0 || tx.gas != 0 {
            return Err(PrivateEraViolation::BadRequestPart("carries inputs, outputs, a lock time, gas or a version other than zero"));
        }
        if key_release_activation.is_active(daa_score) && AiKeyRelease::is_release(&tx.payload) {
            let valid = AiKeyRelease::deserialize(&tx.payload).is_some_and(|r| r.context.round <= SERVICE_DRAW_ROUNDS);
            return if valid { Ok(()) } else { Err(PrivateEraViolation::BadRequestPart("does not decode")) };
        }
        return match AiRequestPart::deserialize(&tx.payload) {
            Some(_) => Ok(()),
            None => Err(PrivateEraViolation::BadRequestPart("does not decode")),
        };
    }
    if !activation.is_active(daa_score) {
        if tx.is_ai_request() && tx.payload.len() > MAX_AI_REQUEST_PAYLOAD_LEN {
            return Err(PrivateEraViolation::RequestTooLongBeforeActivation(tx.payload.len()));
        }
        if tx.is_ai_response() && tx.payload.len() > AI_RESPONSE_PAYLOAD_V2_LEN {
            return Err(PrivateEraViolation::ResponseBodyBeforeActivation(tx.payload.len()));
        }
        return Ok(());
    }
    if tx.is_ai_request() && tx.payload.len() > MAX_AI_REQUEST_PRIVATE_PAYLOAD_LEN && !h19_activation.is_active(daa_score) {
        return Err(PrivateEraViolation::RequestTooLongBeforeH19(tx.payload.len()));
    }
    if tx.is_ai_request() {
        let req = AiRequestPayload::deserialize(&tx.payload)
            .ok_or_else(|| PrivateEraViolation::RequestNotPrivate("undecodable payload".to_string()))?;
        let envelope = PrivateRequestEnvelope::parse(&req.prompt).map_err(|e| PrivateEraViolation::RequestNotPrivate(e.to_string()))?;
        if envelope.prompt_tokens.is_some() && !h19_activation.is_active(daa_score) {
            return Err(PrivateEraViolation::RequestNotPrivate("sized before the H19 activation".to_string()));
        }
        if envelope.keyless.is_some() != key_release_activation.is_active(daa_score) {
            return Err(PrivateEraViolation::RequestNotPrivate("envelope of another era".to_string()));
        }
        if envelope.keyless.is_some() {
            let outpoint = tx.inputs.first().map(|input| private_cohort_seed(&input.previous_outpoint));
            if !outpoint.is_some_and(|outpoint| envelope.verify_owner(&req, &outpoint).is_ok()) {
                return Err(PrivateEraViolation::RequestNotPrivate("bad owner proof".to_string()));
            }
        }
        if envelope.split.is_some() {
            let max = if ignition_activation.is_active(daa_score) {
                MAX_SPLIT_PROMPT_LEN_IGNITION
            } else {
                max_split_prompt_len_h19(&req.model_id, Lineup::H19).unwrap_or(0)
            };
            if envelope.sealed_len() > max {
                return Err(PrivateEraViolation::RequestNotPrivate(format!("sealed prompt of {} bytes exceeds {max}", envelope.sealed_len())));
            }
        }
    }
    if tx.is_ai_response() && !h19_activation.is_active(daa_score) {
        let body = AiResponsePayload::deserialize(&tx.payload).and_then(|r| r.private_body).map_or(0, |b| b.len());
        if body > MAX_AI_RESPONSE_PRIVATE_BODY_LEN_H15 {
            return Err(PrivateEraViolation::ResponseBodyTooLongBeforeH19(body));
        }
    }
    if tx.is_ai_response() && daa_score >= activation.daa_score().saturating_add(SERVICE_LEDGER_HORIZON_DAA) {
        let has_body = AiResponsePayload::deserialize(&tx.payload).is_some_and(|r| r.private_body.is_some());
        if !has_body {
            return Err(PrivateEraViolation::ResponseWithoutBody);
        }
    }
    Ok(())
}

#[cfg(test)]
fn check_private_inference_era(tx: &Transaction, daa_score: u64, activation: ForkActivation, h19_activation: ForkActivation, key_release_activation: ForkActivation) -> Result<(), PrivateEraViolation> {
    check_private_inference_era_in(tx, daa_score, activation, h19_activation, key_release_activation, ForkActivation::never())
}

#[cfg(test)]
mod tests {
    use super::*;
    use keryx_consensus_core::subnets::{SUBNETWORK_ID_AI_REQUEST, SUBNETWORK_ID_AI_REQUEST_PART, SUBNETWORK_ID_AI_RESPONSE};
    use keryx_inference::{AiResponder, escrow_pubkey_of, seal_request, seal_request_in_parts};

    const GATE: u64 = 1_000;
    const NEVER: ForkActivation = ForkActivation::never();

    fn tx(subnet: keryx_consensus_core::subnets::SubnetworkId, payload: Vec<u8>) -> Transaction {
        Transaction::new(0, vec![], vec![], 0, subnet, 0, payload)
    }

    fn plaintext_request() -> Vec<u8> {
        AiRequestPayload::new([5u8; 32], 64, 1, 1, b"plain prompt".to_vec()).serialize()
    }

    fn private_request() -> Vec<u8> {
        let key = escrow_pubkey_of(&[7u8; 32]).unwrap();
        seal_request([5u8; 32], 64, 1, 1, b"sealed prompt", &[key]).unwrap().0.serialize()
    }

    fn response(body: Option<Vec<u8>>) -> Vec<u8> {
        let responder = AiResponder { escrow_pubkey: [0x33u8; 32], signature: [0x44u8; 64] };
        let r = AiResponsePayload::new_v2([7u8; 32], 1, [0x12u8; 34], 1, responder);
        match body {
            Some(b) => r.with_private_body(b).serialize(),
            None => r.serialize(),
        }
    }

    #[test]
    fn before_the_gate_plaintext_is_valid_and_private_extensions_are_not() {
        let gate = ForkActivation::new(GATE);
        let at = GATE - 1;
        assert!(check_private_inference_era(&tx(SUBNETWORK_ID_AI_REQUEST, plaintext_request()), at, gate, NEVER, NEVER).is_ok());
        assert!(check_private_inference_era(&tx(SUBNETWORK_ID_AI_RESPONSE, response(None)), at, gate, NEVER, NEVER).is_ok());
        let long = vec![0u8; MAX_AI_REQUEST_PAYLOAD_LEN + 1];
        assert_eq!(
            check_private_inference_era(&tx(SUBNETWORK_ID_AI_REQUEST, long), at, gate, NEVER, NEVER),
            Err(PrivateEraViolation::RequestTooLongBeforeActivation(MAX_AI_REQUEST_PAYLOAD_LEN + 1))
        );
        assert!(matches!(
            check_private_inference_era(&tx(SUBNETWORK_ID_AI_RESPONSE, response(Some(vec![1u8; 40]))), at, gate, NEVER, NEVER),
            Err(PrivateEraViolation::ResponseBodyBeforeActivation(_))
        ));
        // A dormant gate never activates.
        let never = ForkActivation::never();
        assert!(check_private_inference_era(&tx(SUBNETWORK_ID_AI_REQUEST, plaintext_request()), u64::MAX - 1, never, NEVER, NEVER).is_ok());
    }

    #[test]
    fn from_the_gate_every_request_is_sealed() {
        let gate = ForkActivation::new(GATE);
        assert!(check_private_inference_era(&tx(SUBNETWORK_ID_AI_REQUEST, private_request()), GATE, gate, NEVER, NEVER).is_ok());
        assert!(matches!(
            check_private_inference_era(&tx(SUBNETWORK_ID_AI_REQUEST, plaintext_request()), GATE, gate, NEVER, NEVER),
            Err(PrivateEraViolation::RequestNotPrivate(_))
        ));
        // Wearing the marker is not enough: the envelope must parse.
        let fake = AiRequestPayload::new([5u8; 32], 64, 1, 1, vec![0x00, b'K', b'X', b'P', 1, 2, 3]).serialize();
        assert!(matches!(
            check_private_inference_era(&tx(SUBNETWORK_ID_AI_REQUEST, fake), GATE, gate, NEVER, NEVER),
            Err(PrivateEraViolation::RequestNotPrivate(_))
        ));
    }

    #[test]
    fn requests_are_keyless_from_the_key_release_gate_only() {
        use keryx_consensus_core::tx::{TransactionInput, TransactionOutpoint};
        use keryx_inference::key_release::ReleaseContext;
        let (gate, keys) = (ForkActivation::new(GATE), ForkActivation::new(3 * GATE));
        let check = |tx: &Transaction, daa| check_private_inference_era(tx, daa, gate, ForkActivation::new(2 * GATE), keys);
        let (before, after) = (3 * GATE - 1, 3 * GATE);
        let outpoint = TransactionOutpoint::new(7u64.into(), 2);
        let (payload, _, secret) = keryx_inference::seal_request_keyless([5; 32], 64, 1, 1, b"p", 1, &private_cohort_seed(&outpoint)).unwrap();
        let spending = |outpoint| {
            let mut tx = tx(SUBNETWORK_ID_AI_REQUEST, payload.serialize());
            tx.inputs = vec![TransactionInput::new(outpoint, vec![], 0, 0)];
            tx
        };
        let request = spending(outpoint);
        assert!(check(&request, after).is_ok());
        let old = tx(SUBNETWORK_ID_AI_REQUEST, private_request());
        assert!(check(&old, before).is_ok());
        let elsewhere = spending(TransactionOutpoint::new(8u64.into(), 2));
        for (refused, daa) in [(&request, before), (&old, after), (&elsewhere, after), (&tx(SUBNETWORK_ID_AI_REQUEST, payload.serialize()), after)] {
            assert!(matches!(check(refused, daa), Err(PrivateEraViolation::RequestNotPrivate(_))));
        }

        let release = |round| {
            let context = ReleaseContext { request_txid: [9; 32], round };
            let release = secret.release_key(&context, &[escrow_pubkey_of(&[7u8; 32]).unwrap()]).unwrap();
            tx(SUBNETWORK_ID_AI_REQUEST_PART, AiKeyRelease { context, release }.serialize())
        };
        assert!(check(&release(1), after).is_ok());
        let mut cut = release(1);
        cut.payload.pop();
        for (refused, daa) in [(&release(1), before), (&release(SERVICE_DRAW_ROUNDS + 1), after), (&cut, after)] {
            assert!(matches!(check(refused, daa), Err(PrivateEraViolation::BadRequestPart(_))));
        }
    }

    #[test]
    fn a_request_grows_past_the_h14_maximum_from_h19_only() {
        let (gate, h19) = (ForkActivation::new(GATE), ForkActivation::new(2 * GATE));
        let key = escrow_pubkey_of(&[7u8; 32]).unwrap();
        let request = |len| {
            let prompt = vec![b'p'; len];
            tx(SUBNETWORK_ID_AI_REQUEST, seal_request([5; 32], 64, 1, 1, &prompt, &[key]).unwrap().0.serialize())
        };
        let (old, new) = (keryx_inference::max_private_prompt_len(1), keryx_inference::max_private_prompt_len_h19(1));
        assert!(check_private_inference_era(&request(old), 2 * GATE - 1, gate, h19, NEVER).is_ok());
        assert_eq!(
            check_private_inference_era(&request(old + 1), 2 * GATE - 1, gate, h19, NEVER),
            Err(PrivateEraViolation::RequestTooLongBeforeH19(MAX_AI_REQUEST_PRIVATE_PAYLOAD_LEN + 1))
        );
        assert!(check_private_inference_era(&request(new), 2 * GATE, gate, h19, NEVER).is_ok());
    }

    #[test]
    fn a_prompt_is_sent_in_parts_from_h19_only() {
        use keryx_consensus_core::config::params::KEV_4B_MODEL_ID;
        let (gate, h19) = (ForkActivation::new(GATE), ForkActivation::new(2 * GATE));
        let key = escrow_pubkey_of(&[7u8; 32]).unwrap();
        let check = |tx: &Transaction, daa| check_private_inference_era(tx, daa, gate, h19, NEVER);
        let request = |model, len| {
            let (payload, parts, _) = seal_request_in_parts(model, 0, 1, 1, &vec![b'p'; len], 1, &[key]).unwrap();
            (tx(SUBNETWORK_ID_AI_REQUEST, payload.serialize()), parts)
        };
        let max = max_split_prompt_len_h19(&KEV_4B_MODEL_ID, Lineup::H19).unwrap() - keryx_inference::private::PRIVATE_TAG_LEN;
        let (fits, parts) = request(KEV_4B_MODEL_ID, max);
        assert!(check(&fits, 2 * GATE).is_ok());
        for (refused, daa) in [(&fits, 2 * GATE - 1), (&request(KEV_4B_MODEL_ID, max + 1).0, 2 * GATE), (&request([5; 32], 10).0, 2 * GATE)] {
            assert!(matches!(check(refused, daa), Err(PrivateEraViolation::RequestNotPrivate(_))));
        }

        let ignition = |tx: &Transaction| check_private_inference_era_in(tx, 2 * GATE, gate, h19, NEVER, ForkActivation::new(2 * GATE));
        for model in [KEV_4B_MODEL_ID, [5; 32]] {
            assert!(ignition(&request(model, max).0).is_ok());
            assert!(ignition(&request(model, max + 1).0).is_err());
        }

        let sized = keryx_inference::seal_request_h19([5; 32], 0, 1, 1, b"p", 1, &[key]).unwrap().0.serialize();
        let sized = tx(SUBNETWORK_ID_AI_REQUEST, sized);
        assert!(check(&sized, 2 * GATE).is_ok());
        assert!(matches!(check(&sized, 2 * GATE - 1), Err(PrivateEraViolation::RequestNotPrivate(_))));

        let payload = |index| AiRequestPart { request_txid: fits.id().as_bytes(), index, data: parts[0].clone() }.serialize();
        let part = tx(SUBNETWORK_ID_AI_REQUEST_PART, payload(0));
        assert!(check(&part, 2 * GATE).is_ok());
        let mut gas = part.clone();
        gas.gas = 1;
        let bad_index = tx(SUBNETWORK_ID_AI_REQUEST_PART, payload(keryx_inference::MAX_PROMPT_PARTS as u8));
        for (refused, daa) in [(&part, 2 * GATE - 1), (&part, 0), (&gas, 2 * GATE), (&bad_index, 2 * GATE)] {
            assert!(matches!(check(refused, daa), Err(PrivateEraViolation::BadRequestPart(_))));
        }
    }

    #[test]
    fn an_answer_grows_past_the_h15_maximum_from_h19_only() {
        let (gate, h19) = (ForkActivation::new(GATE), ForkActivation::new(2 * GATE));
        let answer = |len| tx(SUBNETWORK_ID_AI_RESPONSE, response(Some(vec![1u8; len])));
        let (old, new) = (MAX_AI_RESPONSE_PRIVATE_BODY_LEN_H15, keryx_inference::MAX_AI_RESPONSE_PRIVATE_BODY_LEN);
        assert!(check_private_inference_era(&answer(old), 2 * GATE - 1, gate, h19, NEVER).is_ok());
        assert_eq!(
            check_private_inference_era(&answer(old + 1), 2 * GATE - 1, gate, h19, NEVER),
            Err(PrivateEraViolation::ResponseBodyTooLongBeforeH19(old + 1))
        );
        assert!(check_private_inference_era(&answer(new), 2 * GATE, gate, h19, NEVER).is_ok());
    }

    #[test]
    fn bodyless_responses_last_one_ledger_horizon_past_the_gate() {
        let gate = ForkActivation::new(GATE);
        let end = GATE + SERVICE_LEDGER_HORIZON_DAA;
        let bodyless = || tx(SUBNETWORK_ID_AI_RESPONSE, response(None));
        assert!(check_private_inference_era(&bodyless(), GATE, gate, NEVER, NEVER).is_ok());
        assert!(check_private_inference_era(&bodyless(), end - 1, gate, NEVER, NEVER).is_ok());
        assert_eq!(check_private_inference_era(&bodyless(), end, gate, NEVER, NEVER), Err(PrivateEraViolation::ResponseWithoutBody));
        let v1 = tx(SUBNETWORK_ID_AI_RESPONSE, AiResponsePayload::new([7u8; 32], 1, [0x12u8; 34], 1).serialize());
        assert_eq!(check_private_inference_era(&v1, end, gate, NEVER, NEVER), Err(PrivateEraViolation::ResponseWithoutBody));
        assert!(check_private_inference_era(&tx(SUBNETWORK_ID_AI_RESPONSE, response(Some(vec![1u8; 40]))), end, gate, NEVER, NEVER).is_ok());
    }
}
