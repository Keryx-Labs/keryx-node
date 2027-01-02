use keryx_hashes::{Hash, Hasher, TransactionHash};
use keryx_utils::mem_size::MemSizeEstimator;
use serde::{Deserialize, Serialize};

use crate::config::params::Lineup;
use crate::tx::ScriptPublicKey;

/// Fraction of each accepted block subsidy held in escrow as miner collateral (basis points).
/// 2 000 BPS = 20 %.
pub const COLLATERAL_RATE_BPS: u64 = 2_000;

/// Number of blocks during which an OPoI result may be challenged after its block is accepted.
/// At 10 BPS, 36 000 blocks ≈ 1 hour.
pub const CHALLENGE_WINDOW_BLOCKS: u64 = 36_000;

/// DAA window during which a claim stays burnable (~10 h at 10 BPS): a disposable identity
/// leaves this much production on the table. Bounded by the cold-refold reach — the vault must
/// be rebuildable from the chain a pruned node retains (see the boot assert).
pub const SERVICE_BURNABLE_WINDOW_DAA: u64 = 360_000;

/// Escrow CSV lock at/after the service-bond gate: burnable window (360 000) + finality depth
/// (432 000), ≈ 22 h at 10 BPS. A claim created at C is burnable by misses up to
/// C + SERVICE_BURNABLE_WINDOW_DAA, enforceable at most finality later — this lock guarantees
/// the burn is always in force before the claim unlocks.
pub const SERVICE_BOND_CSV_WINDOW_BLOCKS: u64 = 792_000;

/// Per-miner collateral balance tracked on-chain.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct CollateralEntry {
    pub accumulated_sompi: u64,
}

impl MemSizeEstimator for CollateralEntry {
    fn estimate_mem_bytes(&self) -> usize {
        size_of::<Self>()
    }
}

/// Returns a stable 32-byte store key derived from a miner's ScriptPublicKey.
///
/// Encodes `[version_le (2 bytes), script…]` and hashes with TransactionHash (blake2b).
/// This must remain stable across node restarts — never change the encoding.
pub fn miner_key(spk: &ScriptPublicKey) -> Hash {
    let mut data = Vec::with_capacity(2 + spk.script().len());
    data.extend_from_slice(&spk.version().to_le_bytes());
    data.extend_from_slice(spk.script());
    TransactionHash::hash(data)
}

/// Key of the strike record of `identity` on `tier`, from the per-tier strike rule.
pub fn strike_key(identity: &Hash, tier: u8) -> Hash {
    let mut data = Vec::with_capacity(6 + 32 + 1);
    data.extend_from_slice(b"strike");
    data.extend_from_slice(&identity.as_bytes());
    data.push(tier);
    TransactionHash::hash(data)
}

/// Store key of an announced escrow pubkey, verbatim. The escrow key is the HOT key: it signs
/// V2 AiResponses and spends the CSV escrow outputs. The service-ledger identity that takes the
/// penalties is [`miner_key`] of the payout SPK — the escrow key is only bound to it through a
/// delegation cert.
pub fn escrow_miner_key(pubkey: &[u8; 32]) -> Hash {
    Hash::from_bytes(*pubkey)
}

/// Marker of the escrow announcement in the coinbase extra_data:
/// `/escrow:<64 hex chars of the 32-byte x-only schnorr pubkey>`.
pub const ESCROW_MARKER: &[u8] = b"/escrow:";
/// Marker of the escrow delegation cert in the coinbase extra_data:
/// `/esig:<128 hex chars of the 64-byte schnorr signature>`.
pub const ESIG_MARKER: &[u8] = b"/esig:";

/// Domain separator of the escrow delegation signature.
pub const ESCROW_DELEGATION_DOMAIN: &[u8] = b"KeryxEscrowDelegationV1";

fn parse_hex_after_marker<const N: usize>(extra_data: &[u8], marker: &[u8]) -> Option<[u8; N]> {
    let pos = extra_data.windows(marker.len()).position(|w| w == marker)?;
    let hex_start = pos + marker.len();
    if hex_start + N * 2 > extra_data.len() {
        return None;
    }
    let mut out = [0u8; N];
    for (i, byte) in out.iter_mut().enumerate() {
        let hi = std::str::from_utf8(&extra_data[hex_start + i * 2..hex_start + i * 2 + 2]).ok()?;
        *byte = u8::from_str_radix(hi, 16).ok()?;
    }
    Some(out)
}

/// The announced escrow pubkey in a coinbase extra_data, if any.
pub fn parse_escrow_pubkey(extra_data: &[u8]) -> Option<[u8; 32]> {
    parse_hex_after_marker::<32>(extra_data, ESCROW_MARKER)
}

/// Whether an announced escrow key is a valid x-only public key.
pub fn is_valid_escrow_pubkey(escrow_pubkey: &[u8; 32]) -> bool {
    secp256k1::XOnlyPublicKey::from_slice(escrow_pubkey).is_ok()
}

/// The escrow delegation signature in a coinbase extra_data, if any.
pub fn parse_escrow_esig(extra_data: &[u8]) -> Option<[u8; 64]> {
    parse_hex_after_marker::<64>(extra_data, ESIG_MARKER)
}


/// The message a payout key signs (once, offline) to delegate service duty to an escrow key.
pub fn escrow_delegation_message(escrow_pubkey: &[u8; 32]) -> [u8; 32] {
    let mut hasher = blake2b_simd::Params::new().hash_length(32).to_state();
    hasher.update(ESCROW_DELEGATION_DOMAIN);
    hasher.update(escrow_pubkey);
    let mut msg = [0u8; 32];
    msg.copy_from_slice(hasher.finalize().as_bytes());
    msg
}

/// Verifies an escrow delegation: `sig` must be a schnorr signature over
/// [`escrow_delegation_message`] by the x-only key inside the standard schnorr P2PK payout
/// script (`0x20 <key32> OP_CHECKSIG`, version 0). Any other payout script form cannot carry a
/// delegation and fails.
pub fn verify_escrow_delegation(payout_version: u16, payout_script: &[u8], escrow_pubkey: &[u8; 32], sig: &[u8; 64]) -> bool {
    if payout_version != 0 || payout_script.len() != 34 || payout_script[0] != 0x20 || payout_script[33] != 0xac {
        return false;
    }
    let Ok(payout_key) = secp256k1::XOnlyPublicKey::from_slice(&payout_script[1..33]) else {
        return false;
    };
    let msg = secp256k1::Message::from_digest(escrow_delegation_message(escrow_pubkey));
    let Ok(signature) = secp256k1::schnorr::Signature::from_slice(sig) else {
        return false;
    };
    secp256k1::SECP256K1.verify_schnorr(&signature, &msg, &payout_key).is_ok()
}

/// Domain separator of the V2 AiResponse responder signature.
pub const RESPONDER_SIG_DOMAIN: &[u8] = b"KeryxServiceResponderV1";

/// The message a V2 responder signs: the domain-tagged blake2b-256 of the payload's signed
/// bytes (`AiResponsePayload::signed_bytes`).
pub fn responder_signature_message(signed_bytes: &[u8]) -> [u8; 32] {
    let mut hasher = blake2b_simd::Params::new().hash_length(32).to_state();
    hasher.update(RESPONDER_SIG_DOMAIN);
    hasher.update(signed_bytes);
    let mut msg = [0u8; 32];
    msg.copy_from_slice(hasher.finalize().as_bytes());
    msg
}

/// Verifies a V2 responder signature: schnorr by `escrow_pubkey` over
/// [`responder_signature_message`] of the payload's signed bytes.
pub fn verify_responder_signature(escrow_pubkey: &[u8; 32], signature: &[u8; 64], signed_bytes: &[u8]) -> bool {
    let msg = responder_signature_message(signed_bytes);
    let Ok(pk) = secp256k1::XOnlyPublicKey::from_slice(escrow_pubkey) else {
        return false;
    };
    let Ok(sig) = secp256k1::schnorr::Signature::from_slice(signature) else {
        return false;
    };
    secp256k1::SECP256K1.verify_schnorr(&sig, &secp256k1::Message::from_digest(msg), &pk).is_ok()
}

/// Delay between a traced response's acceptance and the chain block whose hash seeds its draw.
pub const TRACE_SEED_DELAY_DAA: u64 = 100;
/// Domain separator of the trace draw seed.
pub const TRACE_DRAW_DOMAIN: &[u8] = b"KeryxTraceDrawV1";
/// Base of the window to open the next phase of an attention opening.
pub const ATTN_PHASE_BASE_DAA: u64 = 3_000;
/// Prompt positions counted in the window of an attention phase, at most.
pub const ATTN_PHASE_MAX_PROMPT: u32 = 131_072;

/// Generations of a response its first opening takes to replay, at most, from `h19_activation`.
const FIRST_OPENING_GENERATIONS: u64 = 3;
/// The same for each attention phase.
const PHASE_GENERATIONS: u64 = 2;

/// Window to open the next phase of an attention opening once its child is drawn: a base plus
/// the replay of the response, its prompt at a floor of 100 positions per second and each
/// generated position at the generation floor of its tier.
pub fn attn_phase_window_daa(tier: u8, max_tokens: u32, n_prompt: u32, n_pos: u32, lineup: Lineup) -> u64 {
    let generated = n_pos.saturating_sub(n_prompt).min(max_tokens);
    let replay = if lineup.from_h19() {
        PHASE_GENERATIONS * generation_daa(tier, generated, lineup)
    } else {
        let per_token: u64 = match tier {
            0..=2 => 2,
            3 => 3,
            _ => 4,
        };
        generated.min(max_tokens_cap(tier, lineup)) as u64 * per_token
    };
    ATTN_PHASE_BASE_DAA + n_prompt.min(ATTN_PHASE_MAX_PROMPT) as u64 / 10 + replay
}

/// Window of the first opening of a response, its prompt not counted.
fn first_opening_window_daa(tier: u8, max_tokens: u32, generated: u32, v2: bool, lineup: Lineup) -> u64 {
    if lineup.from_h19() {
        SERVICE_WINDOW_BASE_DAA_V2 + FIRST_OPENING_GENERATIONS * generation_daa(tier, generated.min(max_tokens), lineup)
    } else {
        service_window_daa_at(tier, max_tokens, v2)
    }
}
/// Replays of the prompt the first opening of an attention audit takes, at most.
pub const ATTN_FIRST_PROMPT_REPLAYS: u64 = 3;

/// Window the first opening of an attention audit adds for its prompt: its replays at a floor of
/// 100 positions per second.
pub fn attn_first_prompt_daa(n_prompt: u32) -> u64 {
    ATTN_FIRST_PROMPT_REPLAYS * (n_prompt.min(ATTN_PHASE_MAX_PROMPT) as u64 / 10)
}
/// Domain separator of the child drawn after an attention phase.
pub const ATTN_CHILD_DOMAIN: &[u8] = b"KeryxAttnChildV1";

/// A signed response carrying a trace commitment, accepted in a chain block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceResponseEvent {
    pub response_txid: [u8; 32],
    pub request_hash: [u8; 32],
    pub responder: Hash,
    pub escrow_pubkey: [u8; 32],
    pub trace_root: [u8; 32],
    pub n_prompt: u32,
    pub n_pos: u32,
    /// Plaintext length of the sealed answer.
    pub answer_len: u32,
    pub stage: u8,
    pub tokens: bool,
    /// Root of the generated tokens, or of the answer of a decision response.
    pub tokens_root: Option<[u8; 32]>,
}

/// An opening the ledger awaits: who signs it, its seed, its deadline, the pieces still owed and
/// the attention path of the next phase.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AwaitedOpening {
    pub response_txid: [u8; 32],
    pub escrow_pubkey: [u8; 32],
    pub seed: [u8; 32],
    pub deadline_daa: u64,
    pub accepted_daa: u64,
    pub pieces: u8,
    pub attention_path: Vec<u64>,
}

/// A part of a long prompt accepted in a chain block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptPartEvent {
    pub request_hash: [u8; 32],
    pub index: u8,
    /// Hash of the carried bytes, as the request commits to them.
    pub part_hash: [u8; 32],
    /// Block that carries the part.
    pub block: Hash,
}

/// Key point commitment of a keyless request: its ephemeral key and commitment, compressed.
pub type KeyCommitmentBytes = [u8; 66];

/// A well-formed key release accepted in a chain block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyReleaseEvent {
    pub request_hash: [u8; 32],
    pub round: u8,
    /// Escrow keys it is sealed to, ascending.
    pub escrows: Vec<Hash>,
    /// Block that carries the release.
    pub block: Hash,
}

/// What a valid key release is worth to a node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyReleaseUse {
    /// The ledger awaits it.
    Awaited,
    /// The ledger may await it once the next round of its request is drawn.
    Early,
}

/// The miners a keyless request awaits its key for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AwaitedKey {
    pub round: u8,
    /// Escrow keys to seal the key to, ascending.
    pub escrows: Vec<Hash>,
    pub deadline_daa: u64,
}

/// The key of a pending keyless request, as far as it was released.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RequestKeyInfo {
    pub awaited: Option<AwaitedKey>,
    /// Round of the last accepted release; zero before.
    pub released_round: u8,
    /// Payload of that release.
    pub release: Vec<u8>,
}

/// The sealed prompt of a pending request sent in parts, as far as it was accepted.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RequestPrompt {
    pub parts_total: u32,
    pub parts_accepted: u32,
    /// The joined parts; empty until all are accepted.
    pub sealed: Vec<u8>,
}

/// An opening accepted in a chain block whose signature verifies under `escrow_pubkey`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceOpeningEvent {
    pub response_txid: [u8; 32],
    pub escrow_pubkey: [u8; 32],
    pub body: Vec<u8>,
}

/// Trace inputs of one chain block.
pub struct TraceInputs<'a> {
    pub chain_hash: Hash,
    pub responses: &'a [TraceResponseEvent],
    pub openings: &'a [TraceOpeningEvent],
    /// Audit rules of a tier for a response accepted at a DAA score.
    pub tier: &'a dyn Fn(u8, u64) -> Option<crate::config::params::TraceRules>,
    /// Plaintext prompt length of the block's accepted requests, by request hash.
    pub prompt_lens: &'a [([u8; 32], u32)],
    /// Whether the shape rule is active at this block.
    pub shape: bool,
    /// Whether the sanction rule is active at this block: a missing opening strikes without the
    /// interval guard, and a response under the audit rule resets the streak at its opening.
    pub sanction: bool,
    /// Whether the context rule is active at this block: a silent cohort member is excused on a
    /// prompt that may exceed the tier context floor unless a member's traced response proved
    /// it fit.
    pub context: bool,
    /// Whether the draw rule is active at this block: the reward of a routed request goes to a
    /// draw among the members credited within its draw window.
    pub draw: bool,
    /// Whether the v3 window is active at this block: an audit armed here is judged on the
    /// measured work of the request and the queue of each member.
    pub window_v3: bool,
    /// Whether a response accepted more than once by this block is judged once by the shape
    /// and root rules.
    pub dedup: bool,
    /// Untraced-response rule.
    pub untraced_silence: bool,
    /// Whether a traced answer is judged on its own shape when that window is longer.
    pub own_shape: bool,
    /// Whether a request strikes an identity at most once, whichever path misses first.
    pub one_miss: bool,
    /// Whether every miss path escalates through the same ladder, at most once per strike interval.
    pub uniform_strikes: bool,
    /// Whether arming an audit pushes the open audits of its escrow key by its work.
    pub audit_queue: bool,
    /// Whether an opening naming its seed block is judged only against an audit drawn from that
    /// block, and passed over otherwise.
    pub seed_bind: bool,
    /// Service draw rule: the `(identity, escrow key, blocks produced)` of the miners eligible at
    /// this block for a tier. A request accepted by this block is answered by drawn miners.
    pub service_draw: Option<&'a dyn Fn(u8) -> Vec<(Hash, Hash, u64)>>,
    /// Control requests accepted by this block: the whole cohort answers them, without a draw.
    pub control: &'a [[u8; 32]],
    /// Part hashes of the accepted requests that send their prompt in parts.
    pub split_prompts: &'a [([u8; 32], Vec<[u8; 32]>)],
    /// Request parts accepted by this block.
    pub prompt_parts: &'a [PromptPartEvent],
    /// Most tokens a responder reads of the prompt of the accepted requests that announce it.
    pub prompt_tokens: &'a [([u8; 32], u32)],
    /// Key commitments of the accepted keyless requests.
    pub key_requests: &'a [([u8; 32], KeyCommitmentBytes)],
    /// Escrow keys (ascending) the accepted keyless requests already gave their key to, and the
    /// block that carried each.
    pub named: &'a [([u8; 32], Vec<Hash>, Hash)],
    /// Key releases accepted by this block.
    pub key_releases: &'a [KeyReleaseEvent],
    /// Whether the release at an index of `key_releases` holds the key a commitment commits to.
    pub key_release_valid: &'a dyn Fn(&KeyCommitmentBytes, usize) -> bool,
}

const TRACE_TIER_UNKNOWN: u8 = u8::MAX;

/// The committed shape of a traced response whose request is not pending yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TraceShape {
    n_prompt: u32,
    n_pos: u32,
    /// Text length of the sealed answer.
    answer_len: u32,
}

/// The trace fields of a response accepted before its request, audited once it is admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EarlyTrace {
    response_txid: [u8; 32],
    escrow_pubkey: [u8; 32],
    trace_root: [u8; 32],
    stage: u8,
    tokens: bool,
    /// `tokens_root` of the response, kept from the H18 lineup.
    answer_root: Option<[u8; 32]>,
}

fn trace_shape_ok(req: &PendingRequest, shape: &TraceShape, rules: Option<&crate::config::params::TraceRules>, lineup: Lineup) -> bool {
    use keryx_verifiable_inference::shape::{MAX_TRACE_POSITIONS, MAX_TRACE_POSITIONS_H19, PROMPT_BYTES_PER_POSITION};
    let fits = match rules.and_then(|r| r.decision) {
        Some(_) => keryx_verifiable_inference::decision::shape_ok_within,
        None => keryx_verifiable_inference::shape::shape_ok_within,
    };
    let max_positions = if lineup.from_h19() { MAX_TRACE_POSITIONS_H19 } else { MAX_TRACE_POSITIONS };
    let (prompt_len, sized_ok) = match req.prompt_tokens {
        0 => (req.prompt_len, true),
        t => (
            req.prompt_len.min(t.saturating_mul(PROMPT_BYTES_PER_POSITION)),
            shape.n_prompt <= t.saturating_add(crate::config::params::CONTEXT_OVERHEAD_TOKENS),
        ),
    };
    sized_ok
        && fits(max_positions, prompt_len, shape.answer_len, req.max_tokens, shape.n_prompt, shape.n_pos)
        && rules.and_then(|r| r.prefix.as_ref()).is_none_or(|p| keryx_verifiable_inference::prefix::fits(shape.n_prompt, p.offset))
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TraceAudit {
    request_hash: [u8; 32],
    responder: Hash,
    escrow_pubkey: [u8; 32],
    trace_root: [u8; 32],
    n_prompt: u32,
    n_pos: u32,
    accepted_daa: u64,
    tier: u8,
    max_tokens: u32,
    identities: Vec<Hash>,
    seed: Option<[u8; 32]>,
    deadline_daa: u64,
    /// Pieces already proven when the audit needs several ([`PIECE_TRACE`], [`PIECE_ATTN`],
    /// [`PIECE_RECUR`], [`PIECE_RESID`]).
    pieces: u8,
    /// Progress of an attention opening of several phases.
    attn: Option<AttnProgress>,
    /// Parts of a stage-2 trace piece already proven: bit `2i` for the weight rows of drawn point
    /// `i`, bit `2i + 1` for the link of its input, bit `2 * POINTS` for the prefix point.
    trace_parts: u8,
    /// Halves of a selection piece already proven: bit 0 the selected pools, bit 1 the others.
    sel_parts: u8,
    /// Deadline on its escrow key's chain before the network backlog; 0 when unset.
    chain_start: u64,
    /// `tokens_root` of the response, kept from the H18 lineup.
    answer_root: Option<[u8; 32]>,
}

/// Accepted phases of an attention opening still short of its last.
#[derive(Clone, Debug, PartialEq, Eq)]
struct AttnProgress {
    /// Child drawn after each accepted phase.
    path: Vec<u64>,
    /// Partials root and child count the last accepted phase committed.
    root: [u8; 32],
    n: u64,
    /// DAA of the chain block that accepted the last phase.
    accepted_daa: u64,
    /// Whether the child of the last accepted phase is drawn.
    drawn: bool,
    /// Draw weights of the `n` children.
    weights: Vec<u16>,
}

impl AttnProgress {
    /// Path of the phase the audit awaits, `None` until the child of the last accepted phase is
    /// drawn.
    fn awaited(&self) -> Option<&[u64]> {
        self.drawn.then_some(&self.path[..])
    }
}

/// Seed of the child drawn after attention phase `phase` of a response.
pub fn attn_child_seed(chain_hash: &Hash, response_txid: &[u8; 32], phase: u8) -> [u8; 32] {
    let mut hasher = blake2b_simd::Params::new().hash_length(32).to_state();
    hasher.update(ATTN_CHILD_DOMAIN);
    hasher.update(&chain_hash.as_bytes());
    hasher.update(response_txid);
    hasher.update(&[phase]);
    let mut seed = [0u8; 32];
    seed.copy_from_slice(hasher.finalize().as_bytes());
    seed
}

/// The trace opening of a several-piece audit is proven.
const PIECE_TRACE: u8 = 1;
/// The attention opening of a several-piece audit is proven.
const PIECE_ATTN: u8 = 2;
/// The recurrent opening of a several-piece audit is proven.
const PIECE_RECUR: u8 = 4;
/// The residual opening of a stage-2 audit is proven.
const PIECE_RESID: u8 = 8;
/// The decision opening of a decision response is proven.
const PIECE_DECISION: u8 = 16;
/// The selection opening of a sparse attention tier is proven.
const PIECE_SEL: u8 = 32;
/// The compressed row opening of a compressed attention tier is proven.
const PIECE_COMP: u8 = 64;
/// The n-gram lookup opening of a tier with n-gram lookups is proven.
const PIECE_ENGRAM: u8 = 128;
const PIECE_ALL: u8 = PIECE_TRACE | PIECE_ATTN | PIECE_RECUR | PIECE_RESID | PIECE_DECISION | PIECE_SEL | PIECE_COMP | PIECE_ENGRAM;

/// Pieces an audit under `rules` needs.
pub fn required_pieces(rules: Option<&crate::config::params::TraceRules>) -> u8 {
    let Some(r) = rules else { return PIECE_TRACE };
    let resid = if r.chain.is_some() { PIECE_RESID } else { 0 };
    let decision = if r.chain.is_some() && r.decision.is_some() { PIECE_DECISION } else { 0 };
    if r.attention {
        let sel = if r.chain.as_ref().is_some_and(|c| c.n_sel > 0) { PIECE_SEL } else { 0 };
        let comp = if r.chain.as_ref().is_some_and(|c| c.n_comp > 0) { PIECE_COMP } else { 0 };
        let engram = if r.chain.as_ref().is_some_and(|c| c.n_engram > 0) { PIECE_ENGRAM } else { 0 };
        PIECE_TRACE | PIECE_ATTN | resid | decision | sel | comp | engram | if r.chain.as_ref().is_some_and(|c| c.n_recur > 0) { PIECE_RECUR } else { 0 }
    } else {
        PIECE_TRACE | resid | decision
    }
}

/// Draw seed of a traced response.
pub fn trace_seed(chain_hash: &Hash, response_txid: &[u8; 32]) -> [u8; 32] {
    let mut hasher = blake2b_simd::Params::new().hash_length(32).to_state();
    hasher.update(TRACE_DRAW_DOMAIN);
    hasher.update(&chain_hash.as_bytes());
    hasher.update(response_txid);
    let mut seed = [0u8; 32];
    seed.copy_from_slice(hasher.finalize().as_bytes());
    seed
}

/// Checks that an opening body proves every drawn point of `audit` under `seed`, the prefix
/// point included when the rules carry a prefix context; `Err` names the failing check.
fn trace_opening_valid(
    rules: &crate::config::params::TraceRules,
    audit: &TraceAudit,
    seed: &[u8; 32],
    txid: &[u8; 32],
    body: &[u8],
) -> Result<(), &'static str> {
    use keryx_verifiable_inference::{chain, draw::POINTS, opening::Opening, prefix, verify};
    let Some(opening) = Opening::decode(body) else { return Err("malformed body") };
    if &opening.response_txid != txid {
        return Err("response id mismatch");
    }
    if opening.points.len() != POINTS as usize {
        return Err("point count");
    }
    let mut resp = verify::ResponseCtx { trace_root: audit.trace_root, n_prompt: audit.n_prompt, n_pos: audit.n_pos };
    if let Some(cc) = &rules.chain {
        let (Some(pc), Some(pp)) = (&rules.prefix, &opening.prefix) else { return Err("stage-2 part missing") };
        if opening.resid.is_some() {
            return Err("residual point in the trace piece");
        }
        resp.trace_root = split_trace_root(rules, audit, &opening.roots)?;
        if opening.links.len() != opening.points.len() || opening.experts.len() != opening.points.len() {
            return Err("link count");
        }
        for (i, (p, (tok, link))) in opening.points.iter().zip(&opening.links).enumerate() {
            let ids = opening.experts.get(i).and_then(Option::as_ref);
            if chain::verify_chain_point(&rules.ctx, cc, &resp, seed, i as u32, p, *tok, link, ids).is_err() {
                return Err(if i == 0 { "point 0" } else { "point 1" });
            }
        }
        return chain::verify_chain_prefix_point(&rules.ctx, cc, pc, &resp, seed, &audit.request_hash, pp).map(|_| ()).map_err(|_| "prefix point");
    }
    if opening.resid.is_some() {
        return Err("stage-2 opening before its rule");
    }
    for (i, p) in opening.points.iter().enumerate() {
        if verify::verify_point(&rules.ctx, &resp, seed, i as u32, p).is_err() {
            return Err(if i == 0 { "point 0" } else { "point 1" });
        }
    }
    match (&rules.prefix, &opening.prefix) {
        (None, _) => Ok(()),
        (Some(_), None) => Err("prefix point missing"),
        (Some(pc), Some(p)) => {
            prefix::verify_prefix_point(&rules.ctx, pc, &resp, seed, &audit.request_hash, p).map(|_| ()).map_err(|_| "prefix point")
        }
    }
}

/// Whether `body`, seeded or not, is a stage-2 trace part.
fn is_chain_part(body: &[u8]) -> bool {
    keryx_verifiable_inference::opening::inner_body(body).and_then(|b| b.first().copied()) == Some(keryx_verifiable_inference::opening::VERSION_CHAIN_PART)
}

/// Bits of the stage-2 trace parts a trace part body proves; `None` for another body or a part
/// with a duplicate or out-of-range point index.
pub fn chain_part_bits(body: &[u8]) -> Option<u8> {
    use keryx_verifiable_inference::{
        draw::POINTS,
        opening::{inner_body, ChainPart, HALF_LINK, HALF_PRODUCT, HALF_WHOLE},
    };
    let part = ChainPart::decode(&inner_body(body)?)?;
    let mut bits = 0u8;
    for p in &part.points {
        if p.index as u32 >= POINTS {
            return None;
        }
        let b = match p.half {
            HALF_WHOLE => 0b11,
            HALF_PRODUCT => 0b01,
            HALF_LINK => 0b10,
            _ => return None,
        } << (2 * p.index);
        if bits & b != 0 {
            return None;
        }
        bits |= b;
    }
    if part.prefix.is_some() {
        bits |= 1 << (2 * POINTS);
    }
    (bits != 0).then_some(bits)
}

/// Bits of the selection half a selection part body proves; `None` for another body.
pub fn sel_part_bits(body: &[u8]) -> Option<u8> {
    use keryx_verifiable_inference::opening::{inner_body, SelOpeningPoint, VERSION_SEL_PART};
    let b = inner_body(body)?;
    if b.first() != Some(&VERSION_SEL_PART) {
        return None;
    }
    SelOpeningPoint::decode(&b).map(|op| op.part)
}

/// Bits of a complete selection piece sent in halves.
const SEL_PARTS_ALL: u8 = 0b11;

/// Bits of a complete stage-2 trace piece.
const TRACE_PARTS_ALL: u8 = (1 << (2 * keryx_verifiable_inference::draw::POINTS + 1)) - 1;

/// Checks that a trace part body proves its drawn points, and the prefix point when it carries it,
/// of `audit` under `seed`.
fn trace_part_valid(
    rules: &crate::config::params::TraceRules,
    audit: &TraceAudit,
    seed: &[u8; 32],
    txid: &[u8; 32],
    body: &[u8],
) -> Result<(), &'static str> {
    use keryx_verifiable_inference::{chain, opening::{inner_body, ChainPart}, verify};
    let (Some(cc), Some(pc), true) = (&rules.chain, &rules.prefix, rules.chain_parts) else { return Err("trace part before its rule") };
    let Some(part) = inner_body(body).and_then(|b| ChainPart::decode(&b)) else { return Err("malformed body") };
    if &part.response_txid != txid {
        return Err("response id mismatch");
    }
    let trace_root = split_trace_root(rules, audit, &part.roots)?;
    let resp = verify::ResponseCtx { trace_root, n_prompt: audit.n_prompt, n_pos: audit.n_pos };
    for p in &part.points {
        if chain::verify_chain_point_half(&rules.ctx, cc, &resp, seed, p.index as u32, &p.point, p.tok, &p.link, p.experts.as_ref(), p.half).is_err() {
            return Err(if p.index == 0 { "point 0" } else { "point 1" });
        }
    }
    match &part.prefix {
        Some(pp) => chain::verify_chain_prefix_point(&rules.ctx, cc, pc, &resp, seed, &audit.request_hash, pp).map(|_| ()).map_err(|_| "prefix point"),
        None => Ok(()),
    }
}

/// The piece an opening body, seeded or not, proves.
/// Piece an opening body proves.
pub fn opening_body_piece(body: &[u8]) -> u8 {
    use keryx_verifiable_inference::opening::{VERSION_ATTN, VERSION_DECISION, VERSION_RECUR, VERSION_RESID, VERSION_SEL, VERSION_SEL_PART, VERSION_COMP, VERSION_ATTN_COMP, VERSION_COMP_SEL, VERSION_ENGRAM, inner_body};
    match inner_body(body).and_then(|b| b.first().copied()) {
        Some(VERSION_ATTN | VERSION_ATTN_COMP) => PIECE_ATTN,
        Some(VERSION_RECUR) => PIECE_RECUR,
        Some(VERSION_RESID) => PIECE_RESID,
        Some(VERSION_DECISION) => PIECE_DECISION,
        Some(VERSION_SEL | VERSION_SEL_PART | VERSION_COMP_SEL) => PIECE_SEL,
        Some(VERSION_COMP) => PIECE_COMP,
        Some(VERSION_ENGRAM) => PIECE_ENGRAM,
        _ => PIECE_TRACE,
    }
}

/// Position root a stage-2 piece is checked against: the split position root under the attention
/// rule, the trace root otherwise.
fn split_trace_root(
    rules: &crate::config::params::TraceRules,
    audit: &TraceAudit,
    roots: &Option<([u8; 32], [u8; 32])>,
) -> Result<[u8; 32], &'static str> {
    match (rules.attention, roots) {
        (true, Some((pos_root, seq_root))) => {
            if keryx_verifiable_inference::seq::trace_root(pos_root, seq_root) != audit.trace_root {
                return Err("trace root split");
            }
            Ok(*pos_root)
        }
        (true, None) => Err("sequence root missing"),
        (false, Some(_)) => Err("sequence root before its rule"),
        (false, None) => Ok(audit.trace_root),
    }
}

/// Checks that a residual opening body proves the residual point of `audit` under `seed`.
fn resid_opening_valid(
    rules: &crate::config::params::TraceRules,
    audit: &TraceAudit,
    seed: &[u8; 32],
    txid: &[u8; 32],
    body: &[u8],
) -> Result<(), &'static str> {
    use keryx_verifiable_inference::{chain, opening::{ResidOpening, inner_body}, verify};
    let op = inner_body(body).as_deref().and_then(ResidOpening::decode).ok_or("malformed residual body")?;
    if &op.response_txid != txid {
        return Err("response id mismatch");
    }
    let cc = rules.chain.as_ref().ok_or("residual piece before its rule")?;
    let trace_root = split_trace_root(rules, audit, &op.roots)?;
    let resp = verify::ResponseCtx { trace_root, n_prompt: audit.n_prompt, n_pos: audit.n_pos };
    chain::verify_resid_opening(&rules.ctx, cc, &resp, seed, &op).map_err(|_| "residual point")
}

/// Checks that a recurrent opening body proves the recurrent point of `audit` under `seed`.
fn recur_opening_valid(
    rules: &crate::config::params::TraceRules,
    audit: &TraceAudit,
    seed: &[u8; 32],
    txid: &[u8; 32],
    body: &[u8],
) -> Result<(), &'static str> {
    use keryx_verifiable_inference::{opening::{RecurOpening, inner_body}, recur, verify};
    let op = inner_body(body).as_deref().and_then(RecurOpening::decode).ok_or("malformed recurrent body")?;
    if &op.response_txid != txid {
        return Err("response id mismatch");
    }
    let cc = rules.chain.as_ref().ok_or("recurrence without stage-2 rules")?;
    let resp = verify::ResponseCtx { trace_root: audit.trace_root, n_prompt: audit.n_prompt, n_pos: audit.n_pos };
    recur::verify_recur_point(&rules.ctx, cc, &resp, seed, &op).map_err(|_| "recurrent point")
}

/// Checks that a decision opening body proves the answer `audit` committed and its drawn score.
fn decision_opening_valid(
    rules: &crate::config::params::TraceRules,
    audit: &TraceAudit,
    seed: &[u8; 32],
    txid: &[u8; 32],
    body: &[u8],
) -> Result<(), &'static str> {
    use keryx_verifiable_inference::{decision, opening::{DecisionOpening, inner_body}, verify};
    let op = inner_body(body).as_deref().and_then(DecisionOpening::decode).ok_or("malformed decision body")?;
    if &op.response_txid != txid {
        return Err("response id mismatch");
    }
    let (Some(cc), Some(dc)) = (rules.chain.as_ref(), rules.decision.as_ref()) else { return Err("decision without its rules") };
    let answer_root = audit.answer_root.ok_or("no committed answer")?;
    let trace_root = split_trace_root(rules, audit, &op.roots)?;
    let resp = verify::ResponseCtx { trace_root, n_prompt: audit.n_prompt, n_pos: audit.n_pos };
    decision::verify_decision_opening(&rules.ctx, cc, dc, &resp, seed, &answer_root, &op).map_err(|_| "decision point")
}

/// Checks that a selection opening body proves the selection point of `audit` under `seed`.
fn sel_opening_valid(
    rules: &crate::config::params::TraceRules,
    audit: &TraceAudit,
    seed: &[u8; 32],
    txid: &[u8; 32],
    body: &[u8],
) -> Result<(), &'static str> {
    use keryx_verifiable_inference::{dsa, dsv41, opening::{CompSelOpening, SelOpeningPoint, inner_body}, verify};
    let inner = inner_body(body).ok_or("malformed selection body")?;
    let cc = rules.chain.as_ref().ok_or("selection without its rules")?;
    let resp = verify::ResponseCtx { trace_root: audit.trace_root, n_prompt: audit.n_prompt, n_pos: audit.n_pos };
    if let Some(op) = CompSelOpening::decode(&inner) {
        if &op.response_txid != txid {
            return Err("response id mismatch");
        }
        return dsv41::verify_comp_sel_point(&rules.ctx, cc, &resp, seed, &op).map_err(|_| "selection point");
    }
    let op = SelOpeningPoint::decode(&inner).ok_or("malformed selection body")?;
    if &op.response_txid != txid {
        return Err("response id mismatch");
    }
    dsa::verify_sel_point(&rules.ctx, cc, &resp, seed, &op).map_err(|_| "selection point")
}

/// Checks that a compressed row opening body proves the compressed row point of `audit` under `seed`.
fn comp_opening_valid(
    rules: &crate::config::params::TraceRules,
    audit: &TraceAudit,
    seed: &[u8; 32],
    txid: &[u8; 32],
    body: &[u8],
) -> Result<(), &'static str> {
    use keryx_verifiable_inference::{dsv41, opening::{CompOpeningPoint, inner_body}, verify};
    let op = inner_body(body).as_deref().and_then(CompOpeningPoint::decode).ok_or("malformed compressed row body")?;
    if &op.response_txid != txid {
        return Err("response id mismatch");
    }
    let cc = rules.chain.as_ref().ok_or("compressed row without its rules")?;
    let resp = verify::ResponseCtx { trace_root: audit.trace_root, n_prompt: audit.n_prompt, n_pos: audit.n_pos };
    dsv41::verify_comp_point(&rules.ctx, cc, &resp, seed, &op).map_err(|_| "compressed row point")
}

/// Checks that an n-gram lookup opening body proves the lookup point of `audit` under `seed`.
fn engram_opening_valid(
    rules: &crate::config::params::TraceRules,
    audit: &TraceAudit,
    seed: &[u8; 32],
    txid: &[u8; 32],
    body: &[u8],
) -> Result<(), &'static str> {
    use keryx_verifiable_inference::{engram, opening::{EngramOpening, inner_body}, verify};
    let op = inner_body(body).as_deref().and_then(EngramOpening::decode).ok_or("malformed n-gram lookup body")?;
    if &op.response_txid != txid {
        return Err("response id mismatch");
    }
    let cc = rules.chain.as_ref().ok_or("n-gram lookup without its rules")?;
    let resp = verify::ResponseCtx { trace_root: audit.trace_root, n_prompt: audit.n_prompt, n_pos: audit.n_pos };
    engram::verify_engram_point(&rules.ctx, cc, &resp, seed, &op).map_err(|_| "n-gram lookup point")
}

/// Checks that an attention opening body proves the phase `audit` awaits of its attention point
/// under `seed`.
fn attn_opening_valid(
    rules: &crate::config::params::TraceRules,
    audit: &TraceAudit,
    seed: &[u8; 32],
    txid: &[u8; 32],
    body: &[u8],
) -> Result<keryx_verifiable_inference::chain::AttnStep, &'static str> {
    use keryx_verifiable_inference::{chain, dsv41, opening::{AttnOpening, CompAttnOpening, inner_body}, verify};
    let inner = inner_body(body).ok_or("malformed attention body")?;
    let (path, root) = match &audit.attn {
        Some(p) => (&p.path[..], Some(&p.root)),
        None => (&[][..], None),
    };
    if let Some(op) = CompAttnOpening::decode(&inner) {
        if &op.response_txid != txid {
            return Err("response id mismatch");
        }
        let cc = rules.chain.as_ref().ok_or("attention without stage-2 rules")?;
        let resp = verify::ResponseCtx { trace_root: audit.trace_root, n_prompt: audit.n_prompt, n_pos: audit.n_pos };
        return dsv41::verify_comp_attn_phase(&rules.ctx, cc, &resp, seed, path, root, &op).map_err(|_| "attention point");
    }
    let op = AttnOpening::decode(&inner).ok_or("malformed attention body")?;
    if &op.response_txid != txid {
        return Err("response id mismatch");
    }
    #[cfg(test)]
    if let Some(r) = ATTN_ORACLE.with(|o| o.borrow().as_ref().map(|f| f(path, root, &op))) {
        return r;
    }
    let cc = rules.chain.as_ref().ok_or("attention without stage-2 rules")?;
    let resp = verify::ResponseCtx { trace_root: audit.trace_root, n_prompt: audit.n_prompt, n_pos: audit.n_pos };
    chain::verify_attn_phase(&rules.ctx, cc, &resp, seed, path, root, &op).map_err(|_| "attention point")
}

/// Verdict of an attention phase from its path, the previous partials root and the opening.
#[cfg(test)]
type AttnOracle = Box<dyn Fn(&[u64], Option<&[u8; 32]>, &keryx_verifiable_inference::opening::AttnOpening) -> Result<keryx_verifiable_inference::chain::AttnStep, &'static str>>;

#[cfg(test)]
thread_local! {
    /// Stands in for the attention verifier in the ledger tests of the calling thread.
    static ATTN_ORACLE: std::cell::RefCell<Option<AttnOracle>> = const { std::cell::RefCell::new(None) };
}

/// Domain separator of the trace opening signature.
pub const OPENING_SIG_DOMAIN: &[u8] = b"KeryxTraceOpeningV1";

/// The message an opening is signed over: the domain-tagged blake2b-256 of its body.
pub fn opening_signature_message(body: &[u8]) -> [u8; 32] {
    let mut hasher = blake2b_simd::Params::new().hash_length(32).to_state();
    hasher.update(OPENING_SIG_DOMAIN);
    hasher.update(body);
    let mut msg = [0u8; 32];
    msg.copy_from_slice(hasher.finalize().as_bytes());
    msg
}

/// Verifies an opening signature: schnorr by `escrow_pubkey` over [`opening_signature_message`].
pub fn verify_opening_signature(escrow_pubkey: &[u8; 32], signature: &[u8; 64], body: &[u8]) -> bool {
    let msg = opening_signature_message(body);
    let Ok(pk) = secp256k1::XOnlyPublicKey::from_slice(escrow_pubkey) else {
        return false;
    };
    let Ok(sig) = secp256k1::schnorr::Signature::from_slice(signature) else {
        return false;
    };
    secp256k1::SECP256K1.verify_schnorr(&sig, &secp256k1::Message::from_digest(msg), &pk).is_ok()
}

/// Deterministically select one index in `0..n` from a 32-byte seed (a block hash chosen after
/// the request). Assigns the single responsible miner for an inference request from the eligible
/// (recently-active tier) set. `None` for an empty set.
pub fn assign_index(seed: &[u8; 32], n: usize) -> Option<usize> {
    if n == 0 {
        return None;
    }
    let x = u64::from_le_bytes(seed[..8].try_into().unwrap());
    Some((x % n as u64) as usize)
}

/// Number of escrow claims burned at the first consecutive missed assignment.
pub const STRIKE_1_BURN_CLAIMS: u32 = 5;
/// From H19 the first miss burns this share of the pending escrow claims, in percent.
pub const STRIKE_1_BURN_PERCENT_H19: usize = 10;
/// Escrow claims the first miss burns from H19, at least.
pub const STRIKE_1_BURN_MIN_H19: usize = 20;

/// Escrow claims the first miss burns from H19 out of `pending` ones, before the cap to `pending`.
pub fn first_strike_claims_h19(pending: usize) -> u32 {
    (pending * STRIKE_1_BURN_PERCENT_H19).div_ceil(100).max(STRIKE_1_BURN_MIN_H19) as u32
}

/// Minimum DAA between two consecutive strikes on the same miner (~1 h). Any further miss inside
/// this interval is a no-op: it neither escalates the strike count nor burns escrow.
pub const SERVICE_STRIKE_INTERVAL_DAA: u64 = 36_000;

/// Production suspension applied at the third consecutive strike (24 h). Enforced finality-deep
/// (like escrow burns): a miner suspended at miss daa `T` has his miner cut burned — his blocks
/// are still valid and merged, he is simply paid nothing — over
/// `[T + finality, T + finality + SERVICE_SUSPENSION_DAA]`, so the full 24 h bites after the
/// reorg-immune finality delay. (Blocks are NOT rejected: rejecting a suspended producer's blue
/// would strand the honest miner that merges it — see `coinbase.rs` zero-output guard.)
pub const SERVICE_SUSPENSION_DAA: u64 = 864_000;

/// DAA window, ending at the assignment seed block, in which a miner must have produced a proven
/// tier block to be service-eligible. ~10 minutes at 10 BPS.
pub const SERVICE_ELIGIBILITY_WINDOW_DAA: u64 = 6_000;

/// Service-eligibility window once `service_bond_v2_activation` is live (~5 minutes at 10 BPS):
/// an identity leaves every cohort this long after its last proven block.
pub const SERVICE_ELIGIBILITY_WINDOW_DAA_V2: u64 = 3_000;

/// Widest window a service-providers query may cover (~1 hour at 10 BPS).
pub const MAX_SERVICE_PROVIDERS_WINDOW_DAA: u64 = 36_000;

/// Cohort members a private request may leave out and still be served: miners that entered the
/// cohort between sealing and arming.
pub fn private_cohort_tolerance(cohort_len: usize) -> usize {
    cohort_len.div_ceil(4).max(3)
}

/// Largest cohort a private request is sealed to in full; a larger one is sealed to its
/// [`private_target_cohort`]. Must equal the envelope's recipient cap.
pub const PRIVATE_COHORT_TARGET: usize = 128;

/// Seed of a private request's target cohort: the outpoint its first input spends
/// (`txid ‖ index u32 LE`).
pub type PrivateCohortSeed = [u8; 36];

/// The [`PrivateCohortSeed`] of a request whose first input spends `outpoint`.
pub fn private_cohort_seed(outpoint: &crate::tx::TransactionOutpoint) -> PrivateCohortSeed {
    let mut seed = [0u8; 36];
    seed[..32].copy_from_slice(&outpoint.transaction_id.as_bytes());
    seed[32..].copy_from_slice(&outpoint.index.to_le_bytes());
    seed
}

/// Rank of escrow key `key` in the target cohort drawn from `seed`; lower ranks are kept.
pub fn private_cohort_rank(seed: &PrivateCohortSeed, key: &[u8; 32]) -> [u8; 32] {
    let mut state = blake2b_simd::Params::new().hash_length(32).to_state();
    state.update(b"KeryxPrivateCohortV1");
    state.update(seed);
    state.update(key);
    let mut rank = [0u8; 32];
    rank.copy_from_slice(state.finalize().as_bytes());
    rank
}

/// The escrow keys a private request seeded with `seed` must cover among `cohort`: all of them
/// up to [`PRIVATE_COHORT_TARGET`], else the [`PRIVATE_COHORT_TARGET`] of lowest rank. Sorted,
/// deduplicated.
pub fn private_target_cohort(seed: &PrivateCohortSeed, cohort: &[Hash]) -> Vec<Hash> {
    let mut keys: Vec<Hash> = cohort.to_vec();
    keys.sort_unstable();
    keys.dedup();
    if keys.len() > PRIVATE_COHORT_TARGET {
        keys.sort_by_cached_key(|k| (private_cohort_rank(seed, &k.as_bytes()), *k));
        keys.truncate(PRIVATE_COHORT_TARGET);
        keys.sort_unstable();
    }
    keys
}

/// The escrow keys of the [`private_target_cohort`] a request is sealed to.
pub fn sealable_private_cohort(seed: &PrivateCohortSeed, cohort: &[Hash]) -> Vec<Hash> {
    let target = private_target_cohort(seed, cohort);
    let sealable: Vec<Hash> = target.iter().copied().filter(|k| is_valid_escrow_pubkey(&k.as_bytes())).collect();
    if target.len() - sealable.len() > private_cohort_tolerance(target.len()) { target } else { sealable }
}

/// Standing evaluation lag AND probation length (~14 h at 10 BPS): an identity is in standing at
/// POV `p` iff, looking only at events with daa ≤ `p − LAG`, it has been sighted (first certified
/// block) and its strike count reads zero. The lag is finality + the ledger horizon, so every
/// event the evaluation may read is finality-flushed on every node long before any POV that reads
/// it — standing is a pure function of reorg-immune data, identical live, on catch-up and on
/// refold. The probation is the lag itself: a fresh identity earns the floor tier rate for ~14 h.
pub const SERVICE_STANDING_LAG_DAA: u64 = 504_000;

/// Fixed part of the service window: assignment detection, propagation and inclusion. 30 s.
pub const SERVICE_WINDOW_BASE_DAA: u64 = 300;

/// Window base once `service_bond_v2_activation` is live (~5 minutes at 10 BPS): every cohort
/// member gets at least this long to see and serve a request, a restarting rig included.
pub const SERVICE_WINDOW_BASE_DAA_V2: u64 = 3_000;

/// Hard cap on an AiRequest's `max_tokens` at/after the service-bond gate — matches the web
/// interface maximum. Bounds the service window any single request can demand and rejects
/// nonsense values.
pub const AI_REQUEST_MAX_TOKENS_CAP: u32 = 4_096;
/// The same from `h19_activation`, for each tier.
pub const AI_REQUEST_MAX_TOKENS_CAPS_H19: &[u32] = &[AI_REQUEST_MAX_TOKENS_CAP; crate::config::params::H19_TIER_COUNT];

/// Most tokens a request to `tier` may ask for.
pub fn max_tokens_cap(tier: u8, lineup: Lineup) -> u32 {
    let caps: &[u32] = if lineup.from_h19() { AI_REQUEST_MAX_TOKENS_CAPS_H19 } else { &[] };
    caps.get(tier as usize).copied().unwrap_or(AI_REQUEST_MAX_TOKENS_CAP)
}

/// [`max_tokens_cap`] of the tier `model_id` serves.
pub fn model_max_tokens_cap(model_id: &[u8; 32], lineup: Lineup) -> u32 {
    let tier = lineup.tiers().iter().position(|t| t.model_id == *model_id);
    tier.map_or(AI_REQUEST_MAX_TOKENS_CAP, |t| max_tokens_cap(t as u8, lineup))
}

/// DAA window an assigned miner has, from his assignment seed block, for the request to be served
/// before it counts as a miss: a fixed base plus a per-requested-token allowance floored at the
/// generation speed of the tier's model class (measured medians ~7-10 tok/s, ×2 margin).
pub fn service_window_daa(tier: u8, max_tokens: u32) -> u64 {
    service_window_daa_at(tier, max_tokens, false)
}

/// [`service_window_daa`] with the base selected by whether `service_bond_v2_activation` is
/// active at the daa the audit arms.
pub fn service_window_daa_at(tier: u8, max_tokens: u32, v2: bool) -> u64 {
    let per_token_daa: u64 = match tier {
        0..=2 => 2, // 0.2 s/token — 5 tok/s floor
        3 => 3,     // 0.3 s/token
        _ => 4,     // 0.4 s/token — 2.5 tok/s floor
    };
    let base = if v2 { SERVICE_WINDOW_BASE_DAA_V2 } else { SERVICE_WINDOW_BASE_DAA };
    base + max_tokens.min(AI_REQUEST_MAX_TOKENS_CAP) as u64 * per_token_daa
}

/// Window base once `service_window_v3_activation` is live.
pub const SERVICE_WINDOW_BASE_DAA_V3: u64 = 150;

/// Per-tier generation allowance of the v3 window, in hundredths of a DAA per generated token.
pub const SERVICE_WINDOW_RATE_V3: [u64; 5] = [90, 180, 85, 70, 35];

/// The same allowance for each `POM_TIERS_H18` tier.
pub const SERVICE_WINDOW_RATE_H18: &[u64] = &[90, 208, 85, 70, 70, 35, 35, 35];

/// The same allowance for each `POM_TIERS_H19` tier.
pub const SERVICE_WINDOW_RATE_H19: &[u64] = &[90, 208, 85, 70, 70, 70, 70, 70, 70];

const _: () = assert!(
    SERVICE_WINDOW_RATE_H18.len() == crate::config::params::POM_TIERS_H18.len()
        && SERVICE_WINDOW_RATE_H19.len() == crate::config::params::H19_TIER_COUNT
);

/// Reading allowance of the v3 window, in DAA per hundred prompt tokens.
const SERVICE_PROMPT_RATE: u64 = 2;
/// The same allowance from `h19_activation`.
const SERVICE_PROMPT_RATE_H19: u64 = 5;
/// Prompt tokens a sealed byte may stand for from `h19_activation`.
const SEALED_BYTE_TOKENS_H19: u32 = 10;

/// Most prompt tokens the window of a request of `tier` counts for `prompt_len` sealed bytes.
pub(crate) fn prompt_tokens_bound(tier: u8, prompt_len: u32, lineup: Lineup) -> u32 {
    if !lineup.from_h19() {
        return prompt_len;
    }
    let floor = crate::config::params::context_floor(tier, lineup).unwrap_or(u32::MAX);
    prompt_len.saturating_mul(SEALED_BYTE_TOKENS_H19).min(floor)
}

/// Requests queued ahead of a request at one responder beyond which no lateness is imputed to
/// it on that request. Must equal the miner's request queue size.
pub const SERVICE_QUEUE_CAP: usize = 64;

/// Serving work of one request under the v3 window, in DAA: `n_prompt` prompt tokens (or
/// sealed bytes, which bound them) and `generated` generated tokens.
pub fn service_work_daa(tier: u8, n_prompt: u32, generated: u32, lineup: Lineup) -> u64 {
    let prompt_rate = if lineup.from_h19() { SERVICE_PROMPT_RATE_H19 } else { SERVICE_PROMPT_RATE };
    prompt_rate * (n_prompt as u64).div_ceil(100) + generation_daa(tier, generated, lineup)
}

/// Generation allowance of `generated` tokens, in DAA.
fn generation_daa(tier: u8, generated: u32, lineup: Lineup) -> u64 {
    let rates: &[u64] = match lineup {
        Lineup::H14 => &SERVICE_WINDOW_RATE_V3,
        Lineup::H18 => SERVICE_WINDOW_RATE_H18,
        Lineup::H19 | Lineup::Published(_) => SERVICE_WINDOW_RATE_H19,
    };
    let rate = lineup.published_model(tier).map_or(rates[(tier as usize).min(rates.len() - 1)], |m| m.window_rate);
    (rate * generated.min(max_tokens_cap(tier, lineup)) as u64).div_ceil(100)
}

/// Service window of one request under `service_window_v3_activation`, queue excluded.
pub fn service_window_daa_v3(tier: u8, n_prompt: u32, generated: u32, lineup: Lineup) -> u64 {
    SERVICE_WINDOW_BASE_DAA_V3 + service_work_daa(tier, n_prompt, generated, lineup)
}

/// Length of the reward draw of a request: half its v3 window at full budget.
pub fn reward_draw_window_daa(tier: u8, prompt_len: u32, max_tokens: u32, lineup: Lineup) -> u64 {
    service_window_daa_v3(tier, prompt_tokens_bound(tier, prompt_len, lineup), max_tokens, lineup).div_ceil(2)
}

/// Activation daa of the H18 and H19 lineups; `None` = not armed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct LineupGates {
    h18: Option<u64>,
    h19: Option<u64>,
    /// Models published on chain.
    models: Option<&'static crate::model_schedule::ModelSchedule>,
}

/// Lineup of a request accepted at `accepted_daa`.
fn lineup_from(gates: LineupGates, accepted_daa: u64) -> Lineup {
    let active = |gate: Option<u64>| gate.is_some_and(|a| accepted_daa >= a);
    if active(gates.h19) {
        Lineup::H19.published(gates.models, accepted_daa)
    } else if active(gates.h18) {
        Lineup::H18
    } else {
        Lineup::H14
    }
}

/// Domain separator of the reward draw seed.
pub const REWARD_DRAW_DOMAIN: &[u8] = b"KeryxRewardDrawV1";

/// Miners drawn per round to answer a request under the service draw.
pub const SERVICE_DRAW_MINERS: usize = 3;
/// Rounds of a service draw, at most.
pub const SERVICE_DRAW_ROUNDS: u8 = 3;
/// DAA after the acceptance of a request sent in parts by which they must all be accepted.
pub const PROMPT_PARTS_WINDOW_DAA: u64 = 600;
/// DAA after a draw by which the key of a keyless request must be released to the drawn miners.
pub const KEY_RELEASE_WINDOW_DAA: u64 = 600;
/// Escrow keys a release is sealed to, at most.
pub const KEY_RELEASE_MAX_ESCROWS: usize = 128;
/// Delay between a request's acceptance, or that of its last part, and the chain block that seeds
/// its first round.
pub const SERVICE_DRAW_DELAY_DAA: u64 = 10;
/// Unanswered requests from which a miner is only drawn when nobody else is left.
pub const SERVICE_DRAW_BUSY_REQUESTS: usize = 2;
/// Domain separator of the service draw seed.
pub const SERVICE_DRAW_DOMAIN: &[u8] = b"KeryxServiceDrawV1";

/// Seed of pick `pick` of round `round` of the service draw of `request_hash`.
pub fn service_draw_seed(chain_hash: &Hash, request_hash: &[u8; 32], round: u8, pick: u8) -> [u8; 32] {
    let mut hasher = blake2b_simd::Params::new().hash_length(32).to_state();
    hasher.update(SERVICE_DRAW_DOMAIN);
    hasher.update(&chain_hash.as_bytes());
    hasher.update(request_hash);
    hasher.update(&[round, pick]);
    let mut seed = [0u8; 32];
    seed.copy_from_slice(hasher.finalize().as_bytes());
    seed
}

/// Draws up to [`SERVICE_DRAW_MINERS`] identities of `weights` without replacement, each pick in
/// proportion to the weights; those in `busy` are only drawn once the others are exhausted.
/// Sorted.
pub fn draw_service_miners(
    chain_hash: &Hash,
    request_hash: &[u8; 32],
    round: u8,
    weights: &std::collections::BTreeMap<Hash, u64>,
    busy: &std::collections::BTreeSet<Hash>,
) -> Vec<Hash> {
    let (last, first): (Vec<_>, Vec<_>) = weights.iter().map(|(id, w)| (*id, (*w).max(1))).partition(|(id, _)| busy.contains(id));
    let mut drawn = Vec::with_capacity(SERVICE_DRAW_MINERS);
    for mut pool in [first, last] {
        while drawn.len() < SERVICE_DRAW_MINERS && !pool.is_empty() {
            let total: u64 = pool.iter().map(|(_, w)| w).sum();
            let seed = service_draw_seed(chain_hash, request_hash, round, drawn.len() as u8);
            let mut x = u64::from_le_bytes(seed[..8].try_into().unwrap()) % total;
            let i = pool
                .iter()
                .position(|(_, w)| {
                    let hit = x < *w;
                    x = x.saturating_sub(*w);
                    hit
                })
                .unwrap();
            drawn.push(pool.remove(i).0);
        }
    }
    drawn.sort_unstable();
    drawn
}

/// Identities a requester may name, in order of rank, for the cohort may move before acceptance.
pub const NAMED_MINERS_SLACK: usize = 2 * SERVICE_DRAW_MINERS;
/// Domain separator of the rank of the miners a requester names.
pub const NAMED_MINERS_DOMAIN: &[u8] = b"KeryxNamedMinersV1";
/// Domain separator of the rank of the miners given the key of a control request.
const CONTROL_KEY_HOLDERS_DOMAIN: &[u8] = b"KeryxControlKeyHoldersV1";

/// The identities of `pool` by rank for a request seeded with `seed`: each takes the lowest of one
/// hash per block it produced.
pub fn rank_named_miners(seed: &PrivateCohortSeed, pool: &[(Hash, Hash, u64)]) -> Vec<Hash> {
    let mut blocks: std::collections::BTreeMap<Hash, u64> = Default::default();
    for (id, _, n) in pool {
        *blocks.entry(*id).or_default() += n;
    }
    let mut ranked: Vec<([u8; 32], Hash)> = blocks
        .into_iter()
        .map(|(id, n)| {
            let mut prefix = blake2b_simd::Params::new().hash_length(32).to_state();
            prefix.update(NAMED_MINERS_DOMAIN);
            prefix.update(seed);
            prefix.update(&id.as_bytes());
            let ticket = |i: u64| <[u8; 32]>::try_from(prefix.clone().update(&i.to_le_bytes()).finalize().as_bytes()).unwrap();
            ((0..n.max(1)).map(ticket).min().unwrap(), id)
        })
        .collect();
    ranked.sort_unstable();
    ranked.into_iter().map(|(_, id)| id).collect()
}

/// The `(identity, escrow key)` pairs a request seeded with `seed` gives its key to. Sorted.
pub fn named_miners(seed: &PrivateCohortSeed, pool: &[(Hash, Hash, u64)]) -> Vec<(Hash, Hash)> {
    let first: Vec<Hash> = rank_named_miners(seed, pool).into_iter().take(SERVICE_DRAW_MINERS).collect();
    key_holders(pool.iter().filter(|(id, _, _)| first.contains(id)).copied().collect())
}

/// The miners of `pool` the keys `escrows` (ascending) name for a request seeded with `seed`;
/// `None` when they are not miners its requester may name.
fn accepted_named_miners(seed: &PrivateCohortSeed, pool: Vec<(Hash, Hash, u64)>, escrows: &[Hash]) -> Option<Vec<(Hash, Hash)>> {
    let ranked = rank_named_miners(seed, &pool);
    let wanted = ranked.len().min(SERVICE_DRAW_MINERS);
    let named: std::collections::BTreeSet<Hash> =
        pool.iter().filter(|(_, escrow, _)| escrows.binary_search(escrow).is_ok()).map(|(id, _, _)| *id).collect();
    if named.len() > SERVICE_DRAW_MINERS || !named.iter().all(|id| ranked.iter().take(NAMED_MINERS_SLACK).any(|r| r == id)) {
        return None;
    }
    let holders = key_holders(pool.into_iter().filter(|(id, _, _)| named.contains(id)).collect());
    // A miner whose keys are not all named is not bound to answer.
    let kept: Vec<(Hash, Hash)> = holders
        .chunk_by(|a, b| a.0 == b.0)
        .filter(|keys| keys.iter().all(|(_, escrow)| escrows.binary_search(escrow).is_ok()))
        .flatten()
        .copied()
        .collect();
    let identities = kept.chunk_by(|a, b| a.0 == b.0).count();
    (identities > 0 && identities + 1 >= wanted).then_some(kept)
}

/// Seed of the reward draw of `request_hash` closed by the chain block `chain_hash`.
pub fn reward_draw_seed(chain_hash: &Hash, request_hash: &[u8; 32]) -> [u8; 32] {
    let mut hasher = blake2b_simd::Params::new().hash_length(32).to_state();
    hasher.update(REWARD_DRAW_DOMAIN);
    hasher.update(&chain_hash.as_bytes());
    hasher.update(request_hash);
    let mut seed = [0u8; 32];
    seed.copy_from_slice(hasher.finalize().as_bytes());
    seed
}

fn upper_median(mut values: Vec<u32>) -> Option<u32> {
    values.sort_unstable();
    values.get(values.len() / 2).copied()
}

/// DAA horizon beyond which per-request ledger state is forgotten: pending requests expire and
/// vault claims drop out. This bounds the request/vault memory a fold must warm up; strike
/// counts are NOT horizon-bound — they persist in the strike log and only reset on a served
/// response or an executed suspension.
pub const SERVICE_LEDGER_HORIZON_DAA: u64 = 72_000;

/// How long a served request hash stays remembered so a later acceptance of the same hash cannot
/// arm a second audit (~24 h at 10 BPS).
pub const SERVICE_AUDITED_MEMORY_DAA: u64 = 864_000;

/// Ceiling, above a syncee's pruning point, for service rows it cannot re-derive itself: such
/// events come from requests accepted at most an eligibility window above the pruning point
/// (deeper cohort windows cross unretained history), and a request stops generating events one
/// ledger horizon after acceptance. The service-state transfer ships every flushed row at or
/// below `pruning_point + SERVICE_STATE_HANDOFF_DAA`; the syncee re-derives only above it.
pub const SERVICE_STATE_HANDOFF_DAA: u64 = SERVICE_ELIGIBILITY_WINDOW_DAA + SERVICE_LEDGER_HORIZON_DAA;

/// Hard cap on inference-reward mint outputs per coinbase (H8 routing). Wins beyond it, in
/// canonical `(event daa, request hash)` order, stay burned — bounds the coinbase output count.
pub const MAX_REWARD_MINTS_PER_BLOCK: usize = 64;

/// How long an authenticated response is held when its request has not been accepted yet. An
/// AiResponse carries no inputs, so nothing orders its acceptance against its request's: the
/// selected chain can accept it first. Sized on the consensus merge depth
/// (`BPS * MERGE_DEPTH_DURATION`) — past it a block can no longer be merged, so its transactions
/// can no longer be accepted and the inversion is out of reach.
pub const SERVICE_EARLY_RESPONSE_HORIZON_DAA: u64 = 36_000;

/// Ceiling on distinct request hashes held by the above. Eviction takes the oldest first.
const MAX_EARLY_RESPONSE_HASHES: usize = 4_096;
/// Ceiling on the traces of responses accepted before their request; past it new ones are refused.
const MAX_EARLY_TRACES: usize = 16_384;
/// Responders kept per request not accepted yet under the sanction rule: the most keys a private
/// request can be sealed to.
const EARLY_KEYS_PER_REQUEST: usize = 128;

/// Penalty applied to a miner for a missed service assignment, by consecutive-miss count.
/// A successful serve resets the count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServicePenalty {
    None,
    /// Burn `n` escrow claims (n blocks' worth of the miner's accumulated escrow).
    BurnClaims(u32),
    /// Burn the miner's entire still-locked pending escrow.
    SlashAllPending,
    /// Suspend the miner: his miner cut is burned (blocks stay valid and merged, he is paid
    /// nothing, and from H19 his escrow cut burns too) for [`SERVICE_SUSPENSION_DAA`] once the
    /// suspension is finality-deep. Also drains
    /// any escrow re-accumulated past the drain.
    Suspend,
}

/// Penalty for the `consecutive_misses`-th consecutive miss (0 = served, no penalty).
pub fn strike_penalty(consecutive_misses: u32, established: bool) -> ServicePenalty {
    strike_penalty_at(consecutive_misses, established, false)
}

/// [`strike_penalty`] with the first-miss step selected by whether
/// `service_bond_v2_activation` is active at the daa the strike lands.
/// Before the gate, an identity without standing skips the gentle first step;
/// at and after it, the first miss costs the same for every identity.
pub fn strike_penalty_at(consecutive_misses: u32, established: bool, v2: bool) -> ServicePenalty {
    match (consecutive_misses, established || v2) {
        (0, _) => ServicePenalty::None,
        (1, true) => ServicePenalty::BurnClaims(STRIKE_1_BURN_CLAIMS),
        (1, false) | (2, _) => ServicePenalty::SlashAllPending,
        _ => ServicePenalty::Suspend,
    }
}

/// Fold one assignment outcome into a miner's consecutive-miss counter: a miss increments,
/// a served assignment resets to 0. The reset is what keeps an honest miner's occasional
/// miss from ever escalating.
pub fn update_strikes(current: u32, missed: bool) -> u32 {
    if missed {
        current + 1
    } else {
        0
    }
}

/// Eligible responsible-miner set for a request targeting `target_tier`'s model: the distinct
/// `(identity, delegated escrow key)` pairs that produced at least one `target_tier` block in
/// the recent window. Sorted and deduped so every node derives the identical set. `recent` is
/// `(identity, tier, escrow key)` for the recently-active window (order irrelevant).
pub fn eligible_pairs(recent: &[(Hash, u8, Hash)], target_tier: u8) -> Vec<(Hash, Hash)> {
    let mut set: Vec<(Hash, Hash)> = recent.iter().filter(|(_, t, _)| *t == target_tier).map(|(m, _, e)| (*m, *e)).collect();
    set.sort_unstable();
    set.dedup();
    set
}

/// [`eligible_pairs`] with the number of `target_tier` blocks each pair produced.
pub fn weighted_pairs(recent: &[(Hash, u8, Hash)], target_tier: u8) -> Vec<(Hash, Hash, u64)> {
    let mut set: std::collections::BTreeMap<(Hash, Hash), u64> = Default::default();
    for (id, _, escrow) in recent.iter().filter(|(_, t, _)| *t == target_tier) {
        *set.entry((*id, *escrow)).or_default() += 1;
    }
    set.into_iter().map(|((id, escrow), n)| (id, escrow, n)).collect()
}

/// Draws the responsible miner from `eligible`, skipping `excluded` (miners that already missed
/// this request). Falls back to the full set when exclusion empties it, so a lone producer stays
/// drawable — his repeat misses are what escalates.
pub fn draw_assignment(eligible: &[Hash], excluded: &[Hash], seed: &[u8; 32]) -> Option<Hash> {
    let filtered: Vec<Hash> = eligible.iter().copied().filter(|m| !excluded.contains(m)).collect();
    let pool = if filtered.is_empty() { eligible } else { &filtered };
    assign_index(seed, pool.len()).map(|i| pool[i])
}

/// Point-in-time view of the service-bond enforcement state, for RPC monitoring.
#[derive(Clone, Debug, Default)]
pub struct ServiceStrikesSnapshot {
    pub virtual_daa_score: u64,
    /// Live strike entries: (miner, consecutive misses, last strike daa).
    pub strikes: Vec<(Hash, u32, u64)>,
    /// Production suspensions: (miner, suspended-until daa).
    pub suspended: Vec<(Hash, u64)>,
    /// Misses awaiting finality: (miner, miss daa, consecutive misses, burned claims, burned
    /// sompi, missed request hash).
    pub pending_burns: Vec<(Hash, u64, u32, u32, u64, [u8; 32])>,
    /// Strikes taken over the whole retained log: (miner, count). Unlike `strikes`, this never
    /// resets — a served response and an executed suspension both clear the live counter, so it
    /// is the only figure that answers "how often has this miner failed". Display only.
    pub lifetime_strikes: Vec<(Hash, u32)>,
}

/// One service-eligible identity of a tier at the current sink: the miner (payout-SPK key), the
/// escrow key it announces — what a private request is sealed to — and the tier it proved.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ServiceProvider {
    pub tier: u8,
    pub model_id: [u8; 32],
    pub identity: Hash,
    pub escrow_pubkey: [u8; 32],
    /// Blocks of the window announcing this key.
    pub blocks: u64,
}

/// Display snapshot of the currently eligible responders per tier (`getServiceProviders`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ServiceProvidersSnapshot {
    pub virtual_daa_score: u64,
    pub providers: Vec<ServiceProvider>,
}

/// One escrow claim of a miner: a CSV-locked coinbase escrow output he can claim after the lock,
/// unless burned by a service penalty first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EscrowClaim {
    pub outpoint: crate::tx::TransactionOutpoint,
    pub value: u64,
    pub daa: u64,
}

/// A missed service assignment: the request's window closed with no accepted response. `burned`
/// lists the concrete escrow claims the penalty takes, newest first (the freshest claims have the
/// most CSV lock left, so they are the ones guaranteed still unclaimed).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServiceMiss {
    pub request_hash: [u8; 32],
    pub miner: Hash,
    /// Key of the strike record the miss counts on: `miner` before the per-tier strike rule.
    pub strike_id: Hash,
    pub consecutive_misses: u32,
    /// `Suspend` flags a production suspension for `miner`; the enforcement layer turns it into a
    /// finality-deep, reorg-immune deadline from the miss's own daa.
    pub penalty: ServicePenalty,
    pub burned: Vec<EscrowClaim>,
    /// The miss is an audited response left unopened, not a silent cohort member.
    pub opening_missing: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PendingRequest {
    tier: u8,
    max_tokens: u32,
    accepted_daa: u64,
    /// Sompi locked in the request's keyless reward vault (0 for pre-routing-gate requests,
    /// which lock their reward to a designated escrow key instead).
    reward: u64,
    /// First identity credited with an accepted response — the one the reward mints to.
    winner: Option<Hash>,
    audit: Option<Audit>,
    /// Escrow keys that answered between this request's acceptance and its arming — the one-block
    /// gap where no audit exists yet to credit them. Drained into `responded` when the audit arms.
    /// Bounded by the AiResponses of a single chain block's acceptance data, then cleared.
    early_responders: Vec<Hash>,
    /// Private inference: the escrow keys (sorted, deduplicated) the requester sealed the prompt
    /// to; empty for a public request. A private request's audit cohort is the eligible tier set
    /// restricted to these keys, so only a named responder is obligated to answer, credited when
    /// it does, and paid the vault.
    recipients: Vec<Hash>,
    /// Private inference: the seed of the target cohort the recipients must cover; zero for a
    /// public request.
    cohort_seed: PrivateCohortSeed,
    /// Plaintext prompt length; zero before the shape rule.
    prompt_len: u32,
    /// A cohort member's well-formed traced response proved the prompt fits the tier context floor.
    fit_proven: bool,
    /// Open reward draw under the draw rule.
    draw: Option<RewardDraw>,
    /// Present for a request under the service draw rule.
    service_draw: Option<ServiceDraw>,
    /// Present for a request that sends its prompt in parts.
    parts: Option<PromptParts>,
    /// Most tokens a responder reads of the prompt; zero when the request does not announce it.
    prompt_tokens: u32,
    /// Present for a keyless request.
    key: Option<RequestKey>,
}

/// Progress of the key of a keyless request.
#[derive(Clone, Debug, PartialEq, Eq)]
struct RequestKey {
    commitment: KeyCommitmentBytes,
    /// Draws made so far.
    round: u8,
    /// The draw waiting for its release: its DAA score and `(identity, escrow key)` pairs, sorted.
    awaited: Option<(u64, Vec<(Hash, Hash)>)>,
    /// Block that carried the last accepted release.
    block: Option<Hash>,
}

impl RequestKey {
    /// Whether the first miners hold the key from the request itself and only wait to be armed.
    fn is_named(&self) -> bool {
        self.round == 1 && self.awaited.is_some() && self.block.is_some()
    }

    fn awaited_escrows(&self) -> Vec<Hash> {
        let mut escrows: Vec<Hash> = self.awaited.iter().flat_map(|(_, miners)| miners.iter().map(|(_, escrow)| *escrow)).collect();
        escrows.sort_unstable();
        escrows.dedup();
        escrows
    }

    fn awaits(&self, escrow: &Hash) -> bool {
        self.awaited.iter().any(|(_, miners)| miners.iter().any(|(_, e)| e == escrow))
    }
}

/// The escrow keys of `pool` a key is released to: those that produced most, the same number for
/// every identity, [`KEY_RELEASE_MAX_ESCROWS`] in all at most. Sorted.
fn key_holders(mut pool: Vec<(Hash, Hash, u64)>) -> Vec<(Hash, Hash)> {
    pool.sort_unstable_by_key(|(id, escrow, n)| (*id, std::cmp::Reverse(*n), *escrow));
    let identities = pool.chunk_by(|a, b| a.0 == b.0).count().max(1);
    let share = (KEY_RELEASE_MAX_ESCROWS / identities).max(1);
    let mut kept: Vec<(Hash, Hash)> = pool
        .chunk_by(|a, b| a.0 == b.0)
        .take(KEY_RELEASE_MAX_ESCROWS)
        .flat_map(|keys| keys.iter().take(share).map(|(id, escrow, _)| (*id, *escrow)))
        .collect();
    kept.sort_unstable();
    kept
}

/// The escrow keys of `pool` the key of control request `rh` is released to. Above
/// [`KEY_RELEASE_MAX_ESCROWS`] identities, each request ranks them anew.
fn control_key_holders(rh: &[u8; 32], mut pool: Vec<(Hash, Hash, u64)>) -> Vec<(Hash, Hash)> {
    let identities: std::collections::BTreeSet<Hash> = pool.iter().map(|(id, _, _)| *id).collect();
    if identities.len() > KEY_RELEASE_MAX_ESCROWS {
        let rank = |id: &Hash| {
            let mut state = blake2b_simd::Params::new().hash_length(32).to_state();
            state.update(CONTROL_KEY_HOLDERS_DOMAIN).update(rh).update(&id.as_bytes());
            <[u8; 32]>::try_from(state.finalize().as_bytes()).unwrap()
        };
        let mut ranked: Vec<([u8; 32], Hash)> = identities.iter().map(|id| (rank(id), *id)).collect();
        ranked.sort_unstable();
        let kept: std::collections::BTreeSet<Hash> = ranked.into_iter().take(KEY_RELEASE_MAX_ESCROWS).map(|(_, id)| id).collect();
        pool.retain(|(id, _, _)| kept.contains(id));
    }
    key_holders(pool)
}

/// The accepted parts of a long prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PromptParts {
    hashes: Vec<[u8; 32]>,
    /// Block that carried each part, once accepted.
    blocks: Vec<Option<Hash>>,
    /// DAA score the last missing part was accepted at; zero before.
    complete_daa: u64,
}

impl PromptParts {
    fn new(hashes: Vec<[u8; 32]>) -> Self {
        Self { blocks: vec![None; hashes.len()], hashes, complete_daa: 0 }
    }

    fn awaits(&self, index: u8, part_hash: &[u8; 32]) -> bool {
        let i = index as usize;
        self.hashes.get(i) == Some(part_hash) && self.blocks[i].is_none()
    }

    fn is_complete(&self) -> bool {
        self.blocks.iter().all(Option::is_some)
    }

    fn accept(&mut self, part: &PromptPartEvent, daa: u64) {
        if self.awaits(part.index, &part.part_hash) {
            self.blocks[part.index as usize] = Some(part.block);
            if self.is_complete() {
                self.complete_daa = daa;
            }
        }
    }
}

/// Progress of the service draw of a request.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ServiceDraw {
    /// Whether the recipients were checked against the cohort.
    checked: bool,
    /// Rounds drawn so far.
    round: u8,
    /// Identities drawn so far, sorted.
    drawn: Vec<Hash>,
}

/// What a pending request expects from a miner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestAwait {
    /// An answer before `window_end_daa` (zero before the request is armed).
    Awaited { window_end_daa: u64 },
    /// Nothing yet: the miner may be drawn later.
    Undrawn,
    /// Nothing anymore.
    Closed,
}

impl PendingRequest {
    /// Most prompt tokens the windows of the request count.
    fn prompt_bound(&self, lineup: Lineup) -> u32 {
        if !lineup.from_h19() {
            return prompt_tokens_bound(self.tier, self.prompt_len, lineup);
        }
        let tokens = match self.prompt_tokens {
            0 => prompt_tokens_bound(self.tier, self.prompt_len, lineup),
            t => t.saturating_add(crate::config::params::CONTEXT_OVERHEAD_TOKENS),
        };
        // The answer shares the context.
        let floor = crate::config::params::context_floor(self.tier, lineup).unwrap_or(u32::MAX);
        tokens.min(floor.saturating_sub(self.max_tokens))
    }

    /// Whether the prompt may exceed the context floor of the tier.
    fn may_exceed_context(&self, lineup: Lineup) -> bool {
        crate::config::params::safe_prompt_len(self.tier, self.max_tokens, lineup)
            .is_some_and(|safe| if self.prompt_tokens > 0 { self.prompt_tokens > safe } else { self.prompt_len > safe })
    }

    /// `(prompt tokens, generated tokens)` the request is judged on: the upper medians of its
    /// traced member answers, bounded by the sealed prompt length and the budget, else those.
    fn reference_shape(&self, lineup: Lineup) -> (u32, u32) {
        let bound = self.prompt_bound(lineup);
        let shapes: Vec<(u32, u32)> =
            self.audit.as_ref().and_then(|a| a.v3.as_ref()).map(|w| w.answers.iter().filter_map(|(_, _, s)| *s).collect()).unwrap_or_default();
        let p = upper_median(shapes.iter().map(|(p, _)| *p).collect()).map_or(bound, |p| if bound > 0 { p.min(bound) } else { p });
        let g = upper_median(shapes.iter().map(|(_, g)| *g).collect()).map_or(self.max_tokens, |g| g.min(self.max_tokens));
        (p, g)
    }

    fn reference_work(&self, lineup: Lineup) -> u64 {
        let (p, g) = self.reference_shape(lineup);
        service_work_daa(self.tier, p, g, lineup)
    }

    /// DAA score the whole prompt is on chain from; `None` while a part is missing.
    fn ready_daa(&self) -> Option<u64> {
        match &self.parts {
            None => Some(self.accepted_daa),
            Some(p) => p.is_complete().then_some(p.complete_daa),
        }
    }
}

/// A reward draw kept past the end of its request's window while a candidate awaits the verdict
/// of its audit.
#[derive(Clone, Debug, PartialEq, Eq)]
struct HeldDraw {
    draw: RewardDraw,
    reward: u64,
}

/// Opening deadline added per piece still owed by the drawn audits open across the network:
/// the chain carries about one opening every this many DAA.
pub const OPENING_BACKLOG_DAA: u64 = 2;
/// Largest opening deadline extension from the network backlog.
pub const OPENING_BACKLOG_CAP_DAA: u64 = 36_000;
/// Latest opening deadline after the response's acceptance under the sanction rule, phases included.
pub const AUDIT_SPAN_DAA: u64 = 270_000;
/// Attention phases a first deadline leaves room for inside [`AUDIT_SPAN_DAA`].
const ATTN_PHASES_RESERVED: u64 = 3;
/// Replays of its response an open audit costs its responder (first opening and phases), in
/// units of the response's serving work.
const OPEN_AUDIT_WORK_PASSES: u64 = 3;
/// Passes of a newly armed audit's response that push the open audits of its key.
const AUDIT_QUEUE_PASSES: u64 = OPEN_AUDIT_WORK_PASSES + 1;

/// Longest a held draw waits for the audits of its candidates, from its opening.
const HELD_DRAW_HORIZON_DAA: u64 = SERVICE_LEDGER_HORIZON_DAA + OPENING_BACKLOG_CAP_DAA;
/// How long a drawn response is remembered so that accepting it again opens no new audit: past
/// it, its request can no longer be pending.
const TRACE_REPLAY_MEMORY_DAA: u64 = SERVICE_LEDGER_HORIZON_DAA + SERVICE_EARLY_RESPONSE_HORIZON_DAA;

/// Opening deadline extension for `backlog` pieces still owed.
fn backlog_daa(backlog: u64) -> u64 {
    backlog.saturating_mul(OPENING_BACKLOG_DAA).min(OPENING_BACKLOG_CAP_DAA)
}

/// Whether a candidate of the draw of `rh` is in `awaiting`.
fn draw_awaits_audit(awaiting: &std::collections::BTreeSet<([u8; 32], Hash)>, rh: &[u8; 32], draw: &RewardDraw) -> bool {
    draw.candidates.iter().any(|(id, _)| awaiting.contains(&(*rh, *id)))
}

/// The members of the cohort of `req` that answered past their own window.
fn late_answers(req: &PendingRequest, audit: &Audit, lineup: Lineup, own_shape: bool) -> Vec<Hash> {
    let Some(w) = &audit.v3 else { return Vec::new() };
    let (p, g) = req.reference_shape(lineup);
    let bound = req.prompt_bound(lineup);
    let reference = service_window_daa_v3(req.tier, p, g, lineup);
    w.answers
        .iter()
        .filter(|(id, at, shape)| {
            let window = match shape.filter(|_| own_shape) {
                Some((sp, sg)) => {
                    let sp = if bound > 0 { sp.min(bound) } else { sp };
                    reference.max(service_window_daa_v3(req.tier, sp, sg.min(req.max_tokens), lineup))
                }
                None => reference,
            };
            let allowed = w.arm_daa + window;
            audit.cohort.binary_search(id).ok().and_then(|i| w.queue.get(i)).is_some_and(|(queued, capped)| !capped && *at > allowed + queued)
        })
        .map(|(id, _, _)| *id)
        .collect()
}

/// A reward draw: opened by the first credited response, closed `W` DAA later.
#[derive(Clone, Debug, PartialEq, Eq)]
struct RewardDraw {
    open_daa: u64,
    close_daa: u64,
    /// Credited identities and the daa they were credited at, credit order.
    candidates: Vec<(Hash, u64)>,
}

/// One cohort audit: every declared miner of the request's tier must respond before the window
/// closes; the silent ones are struck when it does. `cohort` holds the sorted identities
/// (payout-SPK keys); `delegations` maps each delegated escrow key back to its identities, so
/// a response signed by the hot escrow key credits the right identity.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Audit {
    cohort: Vec<Hash>,
    delegations: Vec<(Hash, Hash)>,
    responded: Vec<Hash>,
    window_end_daa: u64,
    /// Present when armed under the v3 window.
    v3: Option<QueuedWindow>,
}

/// Per-member state of an audit armed under the v3 window.
#[derive(Clone, Debug, PartialEq, Eq)]
struct QueuedWindow {
    arm_daa: u64,
    /// Cohort order: work queued ahead of the request (DAA), and whether the queue exceeded
    /// [`SERVICE_QUEUE_CAP`].
    queue: Vec<(u64, bool)>,
    /// Credited members.
    answers: Vec<Answer>,
}

/// A credited member: identity, credit daa, traced `(n_prompt, generated)`.
type Answer = (Hash, u64, Option<(u32, u32)>);

/// One miner's strike state: consecutive-miss count and the daa of the last actual strike.
/// Also the persisted strike-log record: `{0, 0}` marks a served-response reset, `{0, daa}` an
/// executed suspension (the daa keeps the rate-limit window armed and re-derives the suspension
/// deadline: `daa + finality + SERVICE_SUSPENSION_DAA`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrikeEntry {
    pub count: u32,
    pub last_daa: u64,
}

impl MemSizeEstimator for StrikeEntry {
    fn estimate_mem_bytes(&self) -> usize {
        size_of::<Self>()
    }
}

/// Persisted record of a finality-deep inference-reward win: winner identity, vaulted amount,
/// event daa, and the payout script the mint goes to (`None` leaves the amount burned).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RewardEntry {
    pub winner: Hash,
    pub amount: u64,
    pub daa: u64,
    pub spk: Option<crate::tx::ScriptPublicKey>,
}

impl MemSizeEstimator for RewardEntry {
    fn estimate_mem_bytes(&self) -> usize {
        size_of::<Self>()
    }
}

/// An inference reward won: the first identity credited with an accepted response to a
/// routing-gated request. Minted to `spk` by a coinbase once finality-deep; `None` (identity
/// with no known payout script) leaves the vaulted amount burned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServiceReward {
    pub request_hash: [u8; 32],
    pub winner: Hash,
    pub amount: u64,
    pub spk: Option<crate::tx::ScriptPublicKey>,
}

/// The strike-affecting outcomes of folding one chain block: the misses it closes and the miners
/// whose streak a served response reset. Both are persisted to the strike log once finality-deep.
#[derive(Clone, Debug, Default)]
pub struct FoldOutcome {
    pub misses: Vec<ServiceMiss>,
    /// Openings judged by this fold.
    pub verdicts: Vec<TraceVerdict>,
    /// Inference rewards decided by this fold (first accepted response of a routed request).
    pub rewards: Vec<ServiceReward>,
    /// Served-response streak resets as (identity, preserved last-strike daa). The preserved daa
    /// keeps the strike rate-limit armed across a serve; 0 before the v2 gate.
    pub resets: Vec<(Hash, u64)>,
    /// Identities sighted (first certified block) in this fold, new relative to the baseline.
    pub sightings: Vec<Hash>,
    /// Claims dropped by the burnable-window purge in this fold, in pop order — the undo log
    /// needs them to reverse the block.
    pub expired: Vec<(Hash, EscrowClaim)>,
    /// Silent cohort members left unstruck under the context rule, as (request hash, identity).
    pub excused: Vec<([u8; 32], Hash)>,
    /// Members whose answer came past their v3 deadline, as (request hash, identity).
    pub late: Vec<([u8; 32], Hash)>,
}

/// The judgement of one opening: `cause` is `None` when it closed the audit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceVerdict {
    pub response_txid: [u8; 32],
    pub request_hash: [u8; 32],
    pub responder: Hash,
    pub cause: Option<&'static str>,
}

/// Reorg-restore state of everything but the vault (see [`ServiceLedger::light_snapshot`]).
#[derive(Clone, Debug)]
pub struct LightSnapshot {
    pending: std::collections::BTreeMap<[u8; 32], PendingRequest>,
    early_responses: std::collections::BTreeMap<[u8; 32], (u64, Vec<Hash>)>,
    strikes: std::collections::BTreeMap<Hash, StrikeEntry>,
    first_seen: std::collections::BTreeMap<Hash, u64>,
    base: std::sync::Arc<std::collections::BTreeMap<Hash, StrikeEntry>>,
    first_seen_base: std::sync::Arc<std::collections::BTreeMap<Hash, u64>>,
    producer_spk: std::collections::BTreeMap<Hash, crate::tx::ScriptPublicKey>,
    audited: std::collections::BTreeMap<[u8; 32], u64>,
    trace_audits: std::collections::BTreeMap<[u8; 32], TraceAudit>,
    early_shapes: std::collections::BTreeMap<([u8; 32], Hash), TraceShape>,
    early_traces: std::collections::BTreeMap<([u8; 32], Hash), EarlyTrace>,
    trace_roots: std::collections::BTreeMap<[u8; 32], u64>,
    held_draws: std::collections::BTreeMap<[u8; 32], HeldDraw>,
}

/// Request-lifecycle ledger, folded once per selected-chain block. Deterministic: state is a pure
/// function of the accepted requests/responses stream, the cohort function and the persisted
/// baseline, with BTreeMap ordering. The strike map is a delta over `base` — the persisted
/// records at the fold anchor — and only the request/vault memory is window-bounded.
#[derive(Clone, Debug, Default)]
pub struct ServiceLedger {
    pending: std::collections::BTreeMap<[u8; 32], PendingRequest>,
    /// Authenticated responses whose request is not pending yet, by request hash: the daa they
    /// were first seen at, and the escrow keys that signed them. Drained into the request's
    /// `early_responders` the moment it is accepted.
    early_responses: std::collections::BTreeMap<[u8; 32], (u64, Vec<Hash>)>,
    /// Strike delta folded since the anchor; overlays `base` (delta wins, `count: 0` tombstones).
    strikes: std::collections::BTreeMap<Hash, StrikeEntry>,
    /// Per-miner still-locked escrow claims, chain order (newest at the back).
    vault: std::collections::BTreeMap<Hash, std::collections::VecDeque<EscrowClaim>>,
    /// Finality-anchored strike baseline (the persisted records at the fold anchor). Shared so
    /// per-chain-block snapshots stay cheap to clone.
    base: std::sync::Arc<std::collections::BTreeMap<Hash, StrikeEntry>>,
    /// First-sighting delta folded since the anchor, over the persisted baseline. Only used to
    /// deduplicate sighting events — standing itself reads the lagged persisted state.
    first_seen: std::collections::BTreeMap<Hash, u64>,
    /// Finality-anchored first-sighting baseline.
    first_seen_base: std::sync::Arc<std::collections::BTreeMap<Hash, u64>>,
    /// Activation daa of the v2 service windows; `None` = not armed. Configuration, not folded
    /// state — installed on every fold entry, untouched by snapshots.
    window_v2_activation_daa: Option<u64>,
    /// Configuration, not folded state.
    lineup_gates: LineupGates,
    /// Burnable window override (test networks); `None` = `SERVICE_BURNABLE_WINDOW_DAA`.
    burnable_window_daa: Option<u64>,
    /// Strike interval override (test networks); `None` = `SERVICE_STRIKE_INTERVAL_DAA`.
    strike_interval_daa: Option<u64>,
    /// Activation daa of vault reward routing (requests accepted at or after it mint their
    /// reward to the first accepted responder); `None` = not armed. Configuration, like above.
    reward_routing_daa: Option<u64>,
    /// Request hashes already admitted, with the daa they were admitted at. Gated by
    /// `reward_routing_daa`: past the gate a repeat acceptance of a remembered hash is ignored
    /// instead of arming a second, unanswerable audit.
    audited: std::collections::BTreeMap<[u8; 32], u64>,
    /// Latest coinbase payout script seen per identity, folded from chain-block producers —
    /// resolves a reward winner to a mintable script.
    producer_spk: std::collections::BTreeMap<Hash, crate::tx::ScriptPublicKey>,
    /// Traced responses awaiting their draw or their opening, by response transaction id.
    trace_audits: std::collections::BTreeMap<[u8; 32], TraceAudit>,
    /// Shapes of traced responses whose request was not pending yet, by `(request hash,
    /// responder)`; judged when the request is admitted, dropped with `early_responses`.
    early_shapes: std::collections::BTreeMap<([u8; 32], Hash), TraceShape>,
    /// Trace fields of the same responses under the sanction rule, by `(request hash,
    /// responder)`; audited when the request is admitted, dropped with `early_responses`.
    early_traces: std::collections::BTreeMap<([u8; 32], Hash), EarlyTrace>,
    /// Transaction ids of the drawn traced responses, with the daa of their draw: a response
    /// accepted again is not audited again.
    trace_roots: std::collections::BTreeMap<[u8; 32], u64>,
    held_draws: std::collections::BTreeMap<[u8; 32], HeldDraw>,
}

impl ServiceLedger {
    /// Folds one selected-chain block into the ledger and returns the misses it closes.
    ///
    /// `requests` are the block's accepted AiRequests as `(request_hash, tier, max_tokens)`;
    /// `responses` its accepted AiResponses as `(request_hash, verified responder)`; `escrows` the
    /// escrow claims this block's coinbase creates, keyed by producing miner; `cohort` resolves a
    /// tier to its full declared-miner set at this block. Every cohort member must respond before
    /// the request's window closes; requests are admitted before their block's responses and
    /// responses are applied before expiries, so an answer landing in the opening block or in the
    /// closing one counts just the same.
    pub fn on_chain_block(
        &mut self,
        daa: u64,
        requests: &[([u8; 32], u8, u32)],
        responses: &[([u8; 32], Option<Hash>)],
        escrows: &[(Hash, EscrowClaim)],
        is_established: impl Fn(&Hash) -> bool,
        cohort: impl FnMut(u8) -> Vec<(Hash, Hash)>,
    ) -> FoldOutcome {
        self.fold_inner(daa, requests, &[], &[], responses, escrows, &[], None, None, is_established, cohort)
    }

    /// [`Self::on_chain_block`] with the reward-routing inputs: per-request vaulted amounts and
    /// the block's `(identity, payout script)` producers.
    #[allow(clippy::too_many_arguments)]
    pub fn on_chain_block_with_rewards(
        &mut self,
        daa: u64,
        requests: &[([u8; 32], u8, u32)],
        request_rewards: &[([u8; 32], u64)],
        responses: &[([u8; 32], Option<Hash>)],
        escrows: &[(Hash, EscrowClaim)],
        producers: &[(Hash, crate::tx::ScriptPublicKey)],
        is_established: impl Fn(&Hash) -> bool,
        cohort: impl FnMut(u8) -> Vec<(Hash, Hash)>,
    ) -> FoldOutcome {
        self.fold_inner(daa, requests, request_rewards, &[], responses, escrows, producers, None, None, is_established, cohort)
    }

    /// [`Self::on_chain_block_with_rewards`] with the private-inference input: per-request
    /// recipient sets (sorted escrow keys). A request absent here, or with an empty set, is public.
    #[allow(clippy::too_many_arguments)]
    pub fn on_chain_block_with_recipients(
        &mut self,
        daa: u64,
        requests: &[([u8; 32], u8, u32)],
        request_rewards: &[([u8; 32], u64)],
        request_recipients: &[([u8; 32], PrivateCohortSeed, Vec<Hash>)],
        responses: &[([u8; 32], Option<Hash>)],
        escrows: &[(Hash, EscrowClaim)],
        producers: &[(Hash, crate::tx::ScriptPublicKey)],
        is_established: impl Fn(&Hash) -> bool,
        cohort: impl FnMut(u8) -> Vec<(Hash, Hash)>,
    ) -> FoldOutcome {
        self.fold_inner(daa, requests, request_rewards, request_recipients, responses, escrows, producers, None, None, is_established, cohort)
    }

    /// [`Self::on_chain_block_with_recipients`] with the trace inputs of the block.
    #[allow(clippy::too_many_arguments)]
    pub fn on_chain_block_with_traces(
        &mut self,
        daa: u64,
        requests: &[([u8; 32], u8, u32)],
        request_rewards: &[([u8; 32], u64)],
        request_recipients: &[([u8; 32], PrivateCohortSeed, Vec<Hash>)],
        responses: &[([u8; 32], Option<Hash>)],
        escrows: &[(Hash, EscrowClaim)],
        producers: &[(Hash, crate::tx::ScriptPublicKey)],
        traces: &TraceInputs,
        is_established: impl Fn(&Hash) -> bool,
        cohort: impl FnMut(u8) -> Vec<(Hash, Hash)>,
    ) -> FoldOutcome {
        self.fold_inner(daa, requests, request_rewards, request_recipients, responses, escrows, producers, None, Some(traces), is_established, cohort)
    }

    /// Folds a chain block whose strike events are already persisted (daa at or below the store
    /// frontier): request and vault memory evolve normally, escrow claims already burned are
    /// dropped through `is_burned` (the exact historical truth from the burn store), and the
    /// strike map is left untouched — the baseline already carries those events.
    pub fn on_chain_block_warmup(
        &mut self,
        daa: u64,
        requests: &[([u8; 32], u8, u32)],
        responses: &[([u8; 32], Option<Hash>)],
        escrows: &[(Hash, EscrowClaim)],
        is_burned: &dyn Fn(&crate::tx::TransactionOutpoint) -> bool,
        cohort: impl FnMut(u8) -> Vec<(Hash, Hash)>,
    ) {
        self.fold_inner(daa, requests, &[], &[], responses, escrows, &[], Some(is_burned), None, |_| true, cohort);
    }

    /// [`Self::on_chain_block_warmup`] with the reward-routing inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn on_chain_block_warmup_with_rewards(
        &mut self,
        daa: u64,
        requests: &[([u8; 32], u8, u32)],
        request_rewards: &[([u8; 32], u64)],
        responses: &[([u8; 32], Option<Hash>)],
        escrows: &[(Hash, EscrowClaim)],
        producers: &[(Hash, crate::tx::ScriptPublicKey)],
        is_burned: &dyn Fn(&crate::tx::TransactionOutpoint) -> bool,
        cohort: impl FnMut(u8) -> Vec<(Hash, Hash)>,
    ) {
        self.fold_inner(daa, requests, request_rewards, &[], responses, escrows, producers, Some(is_burned), None, |_| true, cohort);
    }

    /// [`Self::on_chain_block_warmup_with_rewards`] with the private-inference input.
    #[allow(clippy::too_many_arguments)]
    pub fn on_chain_block_warmup_with_recipients(
        &mut self,
        daa: u64,
        requests: &[([u8; 32], u8, u32)],
        request_rewards: &[([u8; 32], u64)],
        request_recipients: &[([u8; 32], PrivateCohortSeed, Vec<Hash>)],
        responses: &[([u8; 32], Option<Hash>)],
        escrows: &[(Hash, EscrowClaim)],
        producers: &[(Hash, crate::tx::ScriptPublicKey)],
        is_burned: &dyn Fn(&crate::tx::TransactionOutpoint) -> bool,
        cohort: impl FnMut(u8) -> Vec<(Hash, Hash)>,
    ) {
        self.fold_inner(daa, requests, request_rewards, request_recipients, responses, escrows, producers, Some(is_burned), None, |_| true, cohort);
    }

    /// [`Self::on_chain_block_warmup_with_recipients`] with the trace inputs of the block.
    #[allow(clippy::too_many_arguments)]
    pub fn on_chain_block_warmup_with_traces(
        &mut self,
        daa: u64,
        requests: &[([u8; 32], u8, u32)],
        request_rewards: &[([u8; 32], u64)],
        request_recipients: &[([u8; 32], PrivateCohortSeed, Vec<Hash>)],
        responses: &[([u8; 32], Option<Hash>)],
        escrows: &[(Hash, EscrowClaim)],
        producers: &[(Hash, crate::tx::ScriptPublicKey)],
        traces: &TraceInputs,
        is_burned: &dyn Fn(&crate::tx::TransactionOutpoint) -> bool,
        cohort: impl FnMut(u8) -> Vec<(Hash, Hash)>,
    ) {
        self.fold_inner(daa, requests, request_rewards, request_recipients, responses, escrows, producers, Some(is_burned), Some(traces), |_| true, cohort);
    }

    #[allow(clippy::too_many_arguments)]
    fn fold_inner(
        &mut self,
        daa: u64,
        requests: &[([u8; 32], u8, u32)],
        request_rewards: &[([u8; 32], u64)],
        request_recipients: &[([u8; 32], PrivateCohortSeed, Vec<Hash>)],
        responses: &[([u8; 32], Option<Hash>)],
        escrows: &[(Hash, EscrowClaim)],
        producers: &[(Hash, crate::tx::ScriptPublicKey)],
        warmup_burned: Option<&dyn Fn(&crate::tx::TransactionOutpoint) -> bool>,
        traces: Option<&TraceInputs>,
        is_established: impl Fn(&Hash) -> bool,
        mut cohort: impl FnMut(u8) -> Vec<(Hash, Hash)>,
    ) -> FoldOutcome {
        let warmup = warmup_burned.is_some();
        for (identity, spk) in producers {
            self.producer_spk.insert(*identity, spk.clone());
        }
        let mut sightings: Vec<Hash> = Vec::new();
        let mut expired: Vec<(Hash, EscrowClaim)> = Vec::new();
        for (miner, claim) in escrows {
            // First certified block of this identity: report it once for persistence. A warmup
            // fold skips — its sightings are already in the baseline.
            if !warmup && !self.first_seen.contains_key(miner) && !self.first_seen_base.contains_key(miner) {
                self.first_seen.insert(*miner, claim.daa);
                sightings.push(*miner);
            }
            if warmup_burned.is_some_and(|is_burned| is_burned(&claim.outpoint)) {
                continue;
            }
            self.vault.entry(*miner).or_default().push_back(*claim);
        }
        let burnable = self.burnable_window_daa.unwrap_or(SERVICE_BURNABLE_WINDOW_DAA);
        for (miner, claims) in self.vault.iter_mut() {
            while claims.front().is_some_and(|c| c.daa + burnable <= daa) {
                expired.push((*miner, claims.pop_front().unwrap()));
            }
        }
        self.vault.retain(|_, claims| !claims.is_empty());

        let mut outcome = FoldOutcome { sightings, expired, ..Default::default() };
        let sanction = traces.is_some_and(|tr| tr.sanction);

        self.pending.retain(|_, r| r.accepted_daa + SERVICE_LEDGER_HORIZON_DAA > daa);
        self.early_responses.retain(|_, (seen, _)| *seen + SERVICE_EARLY_RESPONSE_HORIZON_DAA > daa);
        let early_hashes: std::collections::BTreeSet<[u8; 32]> = self.early_responses.keys().copied().collect();
        let keep_shapes = traces.is_some_and(|tr| tr.context || tr.window_v3);
        let pending = &self.pending;
        self.early_shapes
            .retain(|(rh, _), _| early_hashes.contains(rh) || (keep_shapes && pending.get(rh).is_some_and(|r| r.audit.is_none())));
        self.early_traces.retain(|(rh, _), _| early_hashes.contains(rh));

        // This block's own requests are admitted before its responses are folded: a response
        // accepted in the same chain block as its request must find the request pending, or it is
        // dropped and its author struck for an answer he did give. Arming still waits for the next
        // block (`daa > accepted_daa` below), so the cohort is unchanged.
        let gated = self.reward_routing_daa.is_some_and(|a| daa >= a);
        let draw_rule = traces.is_some_and(|tr| tr.draw);
        let window_v3 = traces.is_some_and(|tr| tr.window_v3);
        if gated {
            self.audited.retain(|_, seen| *seen + SERVICE_AUDITED_MEMORY_DAA > daa);
        }
        let mut parked: Vec<TraceResponseEvent> = Vec::new();
        for (rh, tier, max_tokens) in requests {
            // Past the gate, a hash already admitted never opens a second audit: the responders
            // that served it cannot serve it again (same dedup key, same response transaction),
            // so the repeat would strike a whole cohort for an unanswerable assignment.
            if gated && self.audited.contains_key(rh) {
                continue;
            }
            if gated {
                self.audited.insert(*rh, daa);
            }
            let mut early = self.early_responses.remove(rh).map(|(_, keys)| keys).unwrap_or_default();
            let lo = (*rh, Hash::from_bytes([0u8; 32]));
            let hi = (*rh, Hash::from_bytes([0xffu8; 32]));
            let early_traces: Vec<(Hash, EarlyTrace, Option<TraceShape>)> = self
                .early_traces
                .range(lo..=hi)
                .map(|((_, key), t)| (*key, *t, self.early_shapes.get(&(*rh, *key)).copied()))
                .collect();
            self.early_traces.retain(|(h, _), _| h != rh);
            let prompt_len =
                traces.filter(|tr| tr.shape).and_then(|tr| tr.prompt_lens.iter().find(|(h, _)| h == rh).map(|(_, l)| *l)).unwrap_or(0);
            // A re-accepted hash keeps its running audit.
            let entry = self.pending.entry(*rh).or_insert(PendingRequest {
                tier: *tier,
                max_tokens: *max_tokens,
                accepted_daa: daa,
                reward: request_rewards.iter().find(|(h, _)| h == rh).map(|(_, v)| *v).unwrap_or(0),
                winner: None,
                audit: None,
                early_responders: Vec::new(),
                recipients: request_recipients.iter().find(|(h, _, _)| h == rh).map(|(_, _, r)| r.clone()).unwrap_or_default(),
                cohort_seed: request_recipients.iter().find(|(h, _, _)| h == rh).map(|(_, s, _)| *s).unwrap_or([0u8; 36]),
                prompt_len,
                fit_proven: false,
                draw: None,
                service_draw: traces
                    .filter(|tr| tr.service_draw.is_some() && !tr.control.contains(rh))
                    .map(|_| ServiceDraw::default()),
                parts: traces
                    .and_then(|tr| tr.split_prompts.iter().find(|(h, _)| h == rh))
                    .map(|(_, hashes)| PromptParts::new(hashes.clone())),
                prompt_tokens: traces.and_then(|tr| tr.prompt_tokens.iter().find(|(h, _)| h == rh)).map(|(_, t)| *t).unwrap_or(0),
                key: traces
                    .and_then(|tr| tr.key_requests.iter().find(|(h, _)| h == rh))
                    .map(|(_, commitment)| RequestKey { commitment: *commitment, round: 0, awaited: None, block: None }),
            });
            if let Some(tr) = traces.filter(|tr| tr.shape) {
                let rules = (tr.tier)(entry.tier, daa);
                let shapes: Vec<(Hash, TraceShape)> = self
                    .early_shapes
                    .range((*rh, Hash::from_bytes([0u8; 32]))..=(*rh, Hash::from_bytes([0xffu8; 32])))
                    .map(|((_, key), shape)| (*key, *shape))
                    .collect();
                early.retain(|key| shapes.iter().find(|(k, _)| k == key).is_none_or(|(_, shape)| trace_shape_ok(entry, shape, rules.as_ref(), lineup_from(self.lineup_gates, entry.accepted_daa))));
                // Under the context rule and the v3 window the well-formed early shapes wait for
                // the arming, where cohort membership is known.
                let keep = tr.context || tr.window_v3;
                self.early_shapes.retain(|(h, key), _| h != rh || (keep && early.contains(key)));
            }
            if sanction && !entry.recipients.is_empty() {
                early.retain(|key| entry.recipients.contains(key));
            }
            if let Some(tr) = traces.filter(|tr| tr.sanction && entry.audit.is_none()) {
                let rules = (tr.tier)(entry.tier, daa);
                for (key, t, shape) in early_traces {
                    let stage_ok = rules.as_ref().is_none_or(|r| r.chain.is_none() || (t.stage == keryx_verifiable_inference::chain::STAGE_CHAIN && t.tokens));
                    match shape {
                        Some(shape) if stage_ok && early.contains(&key) => parked.push(TraceResponseEvent {
                            response_txid: t.response_txid,
                            request_hash: *rh,
                            responder: key,
                            escrow_pubkey: t.escrow_pubkey,
                            trace_root: t.trace_root,
                            n_prompt: shape.n_prompt,
                            n_pos: shape.n_pos,
                            answer_len: shape.answer_len,
                            stage: t.stage,
                            tokens: t.tokens,
                            tokens_root: t.answer_root,
                        }),
                        _ => early.retain(|k| *k != key),
                    }
                }
            }
            // Answers that beat their own request to acceptance.
            if entry.audit.is_none() {
                for key in early {
                    if !entry.early_responders.contains(&key) {
                        entry.early_responders.push(key);
                    }
                }
            }
        }

        for part in traces.map(|tr| tr.prompt_parts).unwrap_or_default() {
            if let Some(parts) = self.pending.get_mut(&part.request_hash).and_then(|req| req.parts.as_mut()) {
                parts.accept(part, daa);
            }
        }

        let mut released: std::collections::BTreeSet<[u8; 32]> = Default::default();
        if let Some(tr) = traces {
            for (rh, escrows, block) in tr.named {
                self.take_named_miners(rh, escrows, *block, tr, daa);
            }
            for (i, ev) in tr.key_releases.iter().enumerate() {
                if self.key_release_awaited(&ev.request_hash, ev.round, &ev.escrows) != Some(true) || released.contains(&ev.request_hash) {
                    continue;
                }
                let key = self.pending.get_mut(&ev.request_hash).and_then(|req| req.key.as_mut()).unwrap();
                if (tr.key_release_valid)(&key.commitment, i) {
                    key.block = Some(ev.block);
                    released.insert(ev.request_hash);
                }
            }
        }

        // A traced response whose commitment does not fit the sealed sizes of its request and
        // answer is not an answer: neither credited nor audited.
        let mut misshaped: Vec<([u8; 32], Hash)> = Vec::new();
        // An input-less response can be accepted more than once by one chain block.
        let mut seen_txids = std::collections::BTreeSet::new();
        let trace_responses: Vec<&TraceResponseEvent> = traces
            .map(|tr| tr.responses.iter().filter(|ev| !tr.dedup || seen_txids.insert(ev.response_txid)).collect())
            .unwrap_or_default();
        let h18_now = self.lineup_at(daa) != Lineup::H14;
        if let Some(tr) = traces.filter(|tr| tr.shape) {
            for ev in trace_responses.iter() {
                let answer_len = if ev.tokens {
                    let accepted_daa = self.pending.get(&ev.request_hash).map_or(daa, |req| req.accepted_daa);
                    let unsized_len = if self.lineup_at(accepted_daa).from_h19() { 0 } else { u32::MAX };
                    keryx_verifiable_inference::answer::text_len(ev.answer_len, ev.n_pos.saturating_sub(ev.n_prompt)).unwrap_or(unsized_len)
                } else {
                    ev.answer_len
                };
                let shape = TraceShape { n_prompt: ev.n_prompt, n_pos: ev.n_pos, answer_len };
                match self.pending.get(&ev.request_hash) {
                    Some(req) => {
                        let rules = (tr.tier)(req.tier, daa);
                        let stage_ok = rules.as_ref().is_none_or(|r| r.chain.is_none() || (ev.stage == keryx_verifiable_inference::chain::STAGE_CHAIN && ev.tokens));
                        if !stage_ok || !trace_shape_ok(req, &shape, rules.as_ref(), lineup_from(self.lineup_gates, req.accepted_daa)) {
                            misshaped.push((ev.request_hash, ev.responder));
                        } else if (tr.context || tr.window_v3)
                            && req.audit.is_none()
                            && req.key.as_ref().is_none_or(|key| key.awaits(&ev.responder))
                        {
                            self.early_shapes.insert((ev.request_hash, ev.responder), shape);
                        }
                    }
                    None => {
                        let lo = (ev.request_hash, Hash::from_bytes([0u8; 32]));
                        let hi = (ev.request_hash, Hash::from_bytes([0xffu8; 32]));
                        let known = self.early_shapes.contains_key(&(ev.request_hash, ev.responder));
                        if !tr.sanction {
                            self.early_shapes.insert((ev.request_hash, ev.responder), shape);
                        } else if !known
                            && self.early_traces.len() < MAX_EARLY_TRACES
                            && self.early_shapes.range(lo..=hi).count() < EARLY_KEYS_PER_REQUEST
                        {
                            self.early_shapes.insert((ev.request_hash, ev.responder), shape);
                            {
                                let t = EarlyTrace {
                                    response_txid: ev.response_txid,
                                    escrow_pubkey: ev.escrow_pubkey,
                                    trace_root: ev.trace_root,
                                    stage: ev.stage,
                                    tokens: ev.tokens,
                                    answer_root: ev.tokens_root.filter(|_| h18_now),
                                };
                                self.early_traces.insert((ev.request_hash, ev.responder), t);
                            }
                        }
                    }
                }
            }
        }

        self.trace_roots.retain(|_, seen| *seen + TRACE_REPLAY_MEMORY_DAA > daa);

        // An authenticated response (signed by a delegated escrow key) marks every cohort
        // identity that delegated to it as having served this audit and resets their streak.
        // Anyone else's response is ignored by the ledger. A response landing before the audit
        // arms is parked on the request and credited when it does.
        let gates = self.lineup_gates;
        for (rh, responder) in responses {
            let Some(r) = responder else { continue };
            if misshaped.contains(&(*rh, *r)) {
                continue;
            }
            let mut served: Vec<Hash> = Vec::new();
            let req_tier: u8;
            let req_accepted: u64;
            {
                let Some(req) = self.pending.get_mut(rh) else {
                    let entry = self.early_responses.entry(*rh).or_insert((daa, Vec::new()));
                    if !entry.1.contains(r) && !(sanction && entry.1.len() >= EARLY_KEYS_PER_REQUEST) {
                        entry.1.push(*r);
                    }
                    continue;
                };
                if sanction && !req.recipients.is_empty() && !req.recipients.contains(r) {
                    continue;
                }
                req_tier = req.tier;
                let req_max_tokens = req.max_tokens;
                req_accepted = req.accepted_daa;
                let Some(audit) = req.audit.as_mut() else {
                    if req.key.as_ref().is_some_and(|key| !key.awaits(r)) {
                        continue;
                    }
                    if !req.early_responders.contains(r) {
                        req.early_responders.push(*r);
                    }
                    continue;
                };
                if sanction
                    && traces.is_some_and(|tr| {
                        tr.untraced_silence
                            && (tr.tier)(req_tier, req_accepted).is_some_and(|rules| rules.audit_all)
                            && !tr.responses.iter().any(|ev| ev.request_hash == *rh && ev.responder == *r)
                    })
                {
                    continue;
                }
                let matched: Vec<Hash> = audit.delegations.iter().filter(|(e, _)| e == r).map(|(_, id)| *id).collect();
                for identity in matched {
                    if audit.cohort.binary_search(&identity).is_ok() && !audit.responded.contains(&identity) {
                        audit.responded.push(identity);
                        served.push(identity);
                    }
                }
                if let Some(w) = audit.v3.as_mut() {
                    let shape = traces
                        .and_then(|tr| tr.responses.iter().find(|ev| ev.request_hash == *rh && ev.responder == *r))
                        .map(|ev| (ev.n_prompt, ev.n_pos.saturating_sub(ev.n_prompt)));
                    for identity in served.iter() {
                        w.answers.push((*identity, daa, shape));
                    }
                }
                if !served.is_empty()
                    && traces.is_some_and(|tr| {
                        tr.context
                            && tr.responses.iter().any(|ev| {
                                ev.request_hash == *rh
                                    && ev.responder == *r
                                    && crate::config::params::prompt_fits_floor(
                                        req_tier,
                                        ev.n_prompt,
                                        req_max_tokens,
                                        lineup_from(gates, req_accepted),
                                    )
                            })
                    })
                {
                    req.fit_proven = true;
                }
            }
            let untraced = traces.is_some_and(|tr| {
                (tr.tier)(req_tier, req_accepted).is_some_and(|rules| rules.audit_all)
                    && !tr.responses.iter().any(|ev| ev.request_hash == *rh && ev.responder == *r)
            });
            self.credit_reward(rh, if untraced { &[] } else { &served }, daa, draw_rule, warmup, &mut outcome);
            // Under the sanction rule a response on an audited tier resets the streak at its
            // accepted opening, not here.
            let reset_at_opening = self.reset_waits_for_opening(traces, rh, r, req_tier, daa);
            for identity in served {
                let sid = self.strike_id(&identity, req_tier, daa);
                // A warmup fold leaves strikes alone: the baseline already carries this reset.
                if !warmup && !reset_at_opening && !(sanction && self.struck_at(&sid, daa)) && self.strike_state(&sid).is_some_and(|e| e.count > 0) {
                    let preserved = self.reset_preserved_last_daa(&sid, daa);
                    self.strikes.insert(sid, StrikeEntry { count: 0, last_daa: preserved });
                    outcome.resets.push((sid, preserved));
                }
            }
        }

        while self.early_responses.len() > MAX_EARLY_RESPONSE_HASHES {
            let victim =
                self.early_responses.iter().min_by_key(|(hash, (seen, _))| (*seen, **hash)).map(|(hash, _)| *hash).unwrap();
            self.early_responses.remove(&victim);
            self.early_shapes.retain(|(rh, _), _| *rh != victim);
            self.early_traces.retain(|(rh, _), _| *rh != victim);
        }

        let mut awaiting = std::collections::BTreeSet::new();
        if let Some(tr) = traces {
            self.fold_traces(daa, tr, &parked, &misshaped, warmup, &is_established, &mut outcome);
            self.resolve_trace_audits(tr.one_miss);
            awaiting = self.audits_awaiting();
            let closing: Vec<[u8; 32]> = self
                .pending
                .iter()
                .filter(|(h, r)| {
                    r.draw.as_ref().is_some_and(|d| daa >= d.close_daa && !draw_awaits_audit(&awaiting, h, d))
                        && !r.audit.as_ref().is_some_and(|a| a.v3.is_some())
                })
                .map(|(h, _)| *h)
                .collect();
            for rh in closing {
                self.close_draw(&rh, &tr.chain_hash, warmup, &mut outcome);
            }
            let held_lineup = self.lineup_at(daa);
            let held_horizon = if tr.sanction { SERVICE_LEDGER_HORIZON_DAA + AUDIT_SPAN_DAA } else { HELD_DRAW_HORIZON_DAA };
            let released: Vec<[u8; 32]> = self
                .held_draws
                .iter()
                .filter(|(rh, h)| {
                    daa >= h.draw.open_daa + held_horizon
                        || (!draw_awaits_audit(&awaiting, rh, &h.draw) && (daa >= h.draw.close_daa || !matches!(held_lineup, crate::config::params::Lineup::Published(_))))
                })
                .map(|(rh, _)| *rh)
                .collect();
            for rh in released {
                let HeldDraw { mut draw, reward } = self.held_draws.remove(&rh).unwrap();
                let judged: Vec<Hash> = draw.candidates.iter().map(|(id, _)| *id).filter(|id| !awaiting.contains(&(rh, *id))).collect();
                draw.candidates.retain(|(id, _)| judged.contains(id));
                self.award_draw(&rh, &draw, reward, &tr.chain_hash, warmup, &mut outcome);
            }
        }

        let hashes: Vec<[u8; 32]> = self.pending.keys().copied().collect();
        let mut served_at_arm: Vec<(Hash, u8)> = Vec::new();
        let mut armed_v3: Vec<[u8; 32]> = Vec::new();
        for rh in hashes {
            let req = self.pending.get(&rh).unwrap();
            let miss_tier = req.tier;
            // A request whose tier serves another model past the gate cannot be served there: it
            // is dropped, armed or not, and nobody is struck.
            if daa > req.accepted_daa
                && crate::config::params::lineup_tier_replaced(req.tier, self.lineup_at(req.accepted_daa), self.lineup_at(daa))
            {
                let dropped = self.pending.remove(&rh).unwrap();
                // Its answers stay paid once a published model takes over.
                if matches!(self.lineup_at(daa), crate::config::params::Lineup::Published(_))
                    && let Some(mut draw) = dropped.draw.clone()
                {
                    if let Some(audit) = &dropped.audit {
                        let lineup = lineup_from(self.lineup_gates, dropped.accepted_daa);
                        let late = late_answers(&dropped, audit, lineup, traces.is_some_and(|tr| tr.own_shape));
                        draw.candidates.retain(|(id, _)| !late.contains(id));
                    }
                    self.held_draws.insert(rh, HeldDraw { draw, reward: dropped.reward });
                }
                self.early_shapes.retain(|(h, _), _| *h != rh);
                continue;
            }
            let Some(ready_daa) = req.ready_daa() else {
                if daa > req.accepted_daa + PROMPT_PARTS_WINDOW_DAA {
                    self.pending.remove(&rh);
                    self.early_shapes.retain(|(h, _), _| *h != rh);
                }
                continue;
            };
            match &req.audit {
                Some(a) if daa > a.window_end_daa => {
                    let audit = a.clone();
                    let late = late_answers(req, &audit, lineup_from(self.lineup_gates, req.accepted_daa), traces.is_some_and(|tr| tr.own_shape));
                    let excused = traces.is_some_and(|tr| tr.context)
                        && !req.fit_proven
                        && req.may_exceed_context(lineup_from(self.lineup_gates, req.accepted_daa));
                    let relay = req.service_draw.as_ref().is_some_and(|d| d.round < SERVICE_DRAW_ROUNDS)
                        && !audit.cohort.iter().any(|m| audit.responded.contains(m));
                    self.drop_draw_candidates(&rh, &late);
                    if let Some(tr) = traces.filter(|_| !relay) {
                        self.close_or_hold_draw(&rh, &tr.chain_hash, &awaiting, warmup, &mut outcome);
                    }
                    let one_miss = traces.is_some_and(|tr| tr.one_miss);
                    for miner in audit.cohort.iter().filter(|m| !audit.responded.contains(m) || late.contains(m)) {
                        let is_late = late.contains(miner);
                        let spared = excused && !is_late;
                        if one_miss {
                            if spared {
                                if !warmup {
                                    outcome.excused.push((rh, *miner));
                                }
                                continue;
                            }
                            self.forget_struck(&rh, miner);
                        }
                        if warmup {
                            // The miss is already persisted: its burns came in through `is_burned`
                            // and its strike lives in the baseline.
                            continue;
                        }
                        if spared {
                            outcome.excused.push((rh, *miner));
                            continue;
                        }
                        if is_late {
                            outcome.late.push((rh, *miner));
                        }
                        let sid = self.strike_id(miner, miss_tier, daa);
                        if self.within_strike_interval(&sid, daa) {
                            continue;
                        }
                        let count = self.consecutive_misses(&sid) + 1;
                        self.strikes.insert(sid, StrikeEntry { count, last_daa: daa });
                        let penalty = self.strike_penalty_of(miner, count, is_established(miner), daa);
                        let burned = self.burn(miner, penalty);
                        if penalty == ServicePenalty::Suspend {
                            // The third strike executes the full drain and the suspension; the
                            // streak restarts so a later miss escalates from one instead of
                            // re-suspending forever. The strike daa keeps the rate-limit armed.
                            self.strikes.insert(sid, StrikeEntry { count: 0, last_daa: daa });
                        }
                        outcome.misses.push(ServiceMiss {
                            request_hash: rh,
                            miner: *miner,
                            strike_id: sid,
                            consecutive_misses: count,
                            penalty,
                            burned,
                            opening_missing: false,
                        });
                    }
                    if relay {
                        let req = self.pending.get_mut(&rh).unwrap();
                        req.audit = None;
                        req.draw = None;
                    } else {
                        self.pending.remove(&rh);
                    }
                }
                Some(_) => {}
                None if daa > ready_daa => {
                    let awaited = req.key.as_ref().and_then(|key| key.awaited.as_ref());
                    if let Some((since, _)) = awaited
                        && !released.contains(&rh)
                        && !req.key.as_ref().is_some_and(RequestKey::is_named)
                    {
                        if daa > since + KEY_RELEASE_WINDOW_DAA {
                            self.pending.remove(&rh);
                            self.early_shapes.retain(|(h, _), _| *h != rh);
                        }
                        continue;
                    }
                    let keyed = awaited.map(|(_, miners)| miners.clone());
                    let drawn = if keyed.is_some() { keyed } else { match traces.and_then(|tr| tr.service_draw.filter(|_| req.service_draw.is_some()).map(|pool| (tr, pool))) {
                        Some((tr, pool)) => {
                            let waits = req.service_draw.as_ref().is_some_and(|d| d.checked && d.round == 0);
                            if waits && daa < ready_daa + SERVICE_DRAW_DELAY_DAA {
                                continue;
                            }
                            let pool = pool(req.tier);
                            let attention = (tr.tier)(req.tier, req.accepted_daa).is_some_and(|rules| rules.attention);
                            match self.draw_service_round(&rh, &tr.chain_hash, daa, pool, attention) {
                                Some(set) => Some(set),
                                None => continue,
                            }
                        }
                        None => None,
                    }};
                    let key = self.pending.get_mut(&rh).unwrap().key.as_mut();
                    let drawn = match key {
                        Some(key) => {
                            let named = key.is_named() && !released.contains(&rh);
                            if key.awaited.take().is_some() {
                                if named {
                                    key.block = None;
                                }
                                drawn
                            } else {
                                // A control request awaits its key for the whole cohort.
                                let set = drawn.unwrap_or_else(|| {
                                    control_key_holders(&rh, traces.and_then(|tr| tr.service_draw).map(|pool| pool(miss_tier)).unwrap_or_default())
                                });
                                if !set.is_empty() {
                                    key.round += 1;
                                    key.awaited = Some((daa, set));
                                    continue;
                                }
                                Some(set)
                            }
                        }
                        None => drawn,
                    };
                    let req = self.pending.get(&rh).unwrap();
                    let is_drawn = drawn.is_some();
                    let mut set = drawn.unwrap_or_else(|| cohort(req.tier));
                    // A private request is sealed to its target cohort. One that leaves out more
                    // than the tolerance is unservable. Otherwise it obligates (and pays) only
                    // the members it was sealed to: the others cannot read it, so they are
                    // neither audited for it nor able to claim its vault.
                    if !is_drawn && !req.recipients.is_empty() {
                        let escrows: Vec<Hash> = set.iter().map(|(_, escrow)| *escrow).collect();
                        let target = private_target_cohort(&req.cohort_seed, &escrows);
                        let uncovered = target.iter().filter(|e| req.recipients.binary_search(e).is_err()).count();
                        if uncovered > private_cohort_tolerance(target.len()) {
                            set.clear();
                        } else {
                            set.retain(|(_, escrow)| req.recipients.binary_search(escrow).is_ok());
                        }
                    }
                    if set.is_empty() {
                        self.pending.remove(&rh);
                        self.early_shapes.retain(|(h, _), _| *h != rh);
                    } else {
                        let mut ids: Vec<Hash> = set.iter().map(|(id, _)| *id).collect();
                        ids.sort_unstable();
                        ids.dedup();
                        let mut delegations: Vec<(Hash, Hash)> = set.iter().map(|(id, esc)| (*esc, *id)).collect();
                        delegations.sort_unstable();
                        delegations.dedup();
                        let window =
                            service_window_daa_at(req.tier, req.max_tokens, self.v2_at(daa));
                        // Credit whoever answered before the audit existed: same membership test
                        // as the live path, so an early answer and a late one are worth the same.
                        let req_tier = req.tier;
                        let req_max_tokens = req.max_tokens;
                        let req_lineup = lineup_from(self.lineup_gates, req.accepted_daa);
                        let audit_rule = traces.is_some_and(|tr| (tr.tier)(req_tier, req.accepted_daa).is_some_and(|rules| rules.audit_all));
                        let early = std::mem::take(&mut self.pending.get_mut(&rh).unwrap().early_responders);
                        let mut drawable: Vec<Hash> = Vec::new();
                        let mut responded: Vec<Hash> = Vec::new();
                        let mut answers: Vec<Answer> = Vec::new();
                        let mut fit = false;
                        for key in early.iter() {
                            let waits = self.reset_waits_for_opening(traces, &rh, key, req_tier, daa);
                            let shape = self.early_shapes.get(&(rh, *key)).map(|s| (s.n_prompt, s.n_pos.saturating_sub(s.n_prompt)));
                            let audited = self.trace_audits.values().any(|a| a.request_hash == rh && a.responder == *key);
                            // Under the audit rule an answer without an audited trace is not credited.
                            if audit_rule && sanction && !audited {
                                continue;
                            }
                            let mut member = false;
                            for identity in delegations.iter().filter(|(e, _)| e == key).map(|(_, id)| id) {
                                if ids.binary_search(identity).is_ok() && !responded.contains(identity) {
                                    responded.push(*identity);
                                    answers.push((*identity, daa, shape));
                                    if !audit_rule || shape.is_some() {
                                        drawable.push(*identity);
                                    }
                                    member = true;
                                    if !waits {
                                        served_at_arm.push((*identity, req_tier));
                                    }
                                }
                            }
                            if member
                                && self.early_shapes.get(&(rh, *key)).is_some_and(|s| {
                                    crate::config::params::prompt_fits_floor(req_tier, s.n_prompt, req_max_tokens, req_lineup)
                                })
                            {
                                fit = true;
                            }
                        }
                        self.early_shapes.retain(|(h, _), _| *h != rh);
                        let req = self.pending.get_mut(&rh).unwrap();
                        if fit && traces.is_some_and(|tr| tr.context) {
                            req.fit_proven = true;
                        }
                        let v3 = window_v3.then(|| {
                            armed_v3.push(rh);
                            QueuedWindow { arm_daa: daa, queue: Vec::new(), answers }
                        });
                        req.audit = Some(Audit { cohort: ids, delegations, responded, window_end_daa: daa + window, v3 });
                        self.credit_reward(&rh, &drawable, daa, draw_rule, warmup, &mut outcome);
                    }
                }
                None => {}
            }
        }

        for rh in armed_v3 {
            let whole = self.set_queued_window(&rh, daa);
            if !whole
                && self.pending.get(&rh).is_some_and(|r| {
                    r.service_draw.as_ref().is_some_and(|d| d.round > 1) && r.audit.as_ref().is_some_and(|a| a.responded.is_empty())
                })
            {
                self.pending.remove(&rh);
            }
        }

        for (identity, tier) in served_at_arm {
            let sid = self.strike_id(&identity, tier, daa);
            // A warmup fold leaves strikes alone: the baseline already carries this reset.
            if !warmup && !(sanction && self.struck_at(&sid, daa)) && self.strike_state(&sid).is_some_and(|e| e.count > 0) {
                let preserved = self.reset_preserved_last_daa(&sid, daa);
                self.strikes.insert(sid, StrikeEntry { count: 0, last_daa: preserved });
                outcome.resets.push((sid, preserved));
            }
        }

        outcome
    }

    /// Key of the strike record of `identity` for a judgement on `tier` at `daa`: per tier from
    /// the H19 gate, the identity alone before.
    pub fn strike_id(&self, identity: &Hash, tier: u8, daa: u64) -> Hash {
        if lineup_from(self.lineup_gates, daa).from_h19() {
            strike_key(identity, tier)
        } else {
            *identity
        }
    }

    /// Whether a strike on `miner` at `daa` falls inside the interval of its last strike.
    fn within_strike_interval(&self, miner: &Hash, daa: u64) -> bool {
        let interval = self.strike_interval_daa.unwrap_or(SERVICE_STRIKE_INTERVAL_DAA);
        self.strike_state(miner).is_some_and(|e| e.last_daa > 0 && daa < e.last_daa + interval)
    }

    /// Takes `identity` out of every other judgement of `request_hash`: its trace audits and its
    /// cohort (with the matching queue entry).
    fn forget_struck(&mut self, request_hash: &[u8; 32], identity: &Hash) {
        for a in self.trace_audits.values_mut().filter(|a| &a.request_hash == request_hash) {
            a.identities.retain(|id| id != identity);
        }
        if let Some(audit) = self.pending.get_mut(request_hash).and_then(|r| r.audit.as_mut())
            && let Ok(i) = audit.cohort.binary_search(identity)
        {
            audit.cohort.remove(i);
            if let Some(w) = audit.v3.as_mut()
                && i < w.queue.len()
            {
                w.queue.remove(i);
            }
        }
    }

    /// Fills the tier, token budget and sanctioned identities of a trace audit from its request,
    /// once that request's audit is armed.
    fn resolve_trace_audit(&self, a: &mut TraceAudit, one_miss: bool) {
        if !a.identities.is_empty() || (one_miss && a.tier != TRACE_TIER_UNKNOWN) {
            return;
        }
        let Some(req) = self.pending.get(&a.request_hash) else { return };
        let Some(audit) = req.audit.as_ref() else { return };
        a.tier = req.tier;
        a.max_tokens = req.max_tokens;
        a.identities = audit
            .delegations
            .iter()
            .filter(|(e, id)| *e == a.responder && audit.cohort.binary_search(id).is_ok())
            .map(|(_, id)| *id)
            .collect();
    }

    /// Records the block's traced responses, draws the ripe ones, judges the openings and closes
    /// the audits whose deadline passed.
    fn fold_traces(
        &mut self,
        daa: u64,
        tr: &TraceInputs,
        parked: &[TraceResponseEvent],
        misshaped: &[([u8; 32], Hash)],
        warmup: bool,
        is_established: &dyn Fn(&Hash) -> bool,
        outcome: &mut FoldOutcome,
    ) {
        let mut audited: std::collections::HashSet<([u8; 32], Hash)> =
            if tr.sanction { self.trace_audits.values().map(|a| (a.request_hash, a.responder)).collect() } else { Default::default() };
        let h18_now = self.lineup_at(daa) != Lineup::H14;
        for ev in tr.responses.iter().chain(parked) {
            if self.trace_audits.contains_key(&ev.response_txid)
                || self.trace_roots.contains_key(&ev.response_txid)
                || misshaped.contains(&(ev.request_hash, ev.responder))
                || (tr.sanction && !self.trace_response_known(ev))
                || (tr.sanction && !audited.insert((ev.request_hash, ev.responder)))
            {
                continue;
            }
            let mut a = TraceAudit {
                request_hash: ev.request_hash,
                responder: ev.responder,
                escrow_pubkey: ev.escrow_pubkey,
                trace_root: ev.trace_root,
                n_prompt: ev.n_prompt,
                n_pos: ev.n_pos,
                accepted_daa: daa,
                tier: TRACE_TIER_UNKNOWN,
                max_tokens: 0,
                identities: Vec::new(),
                seed: None,
                deadline_daa: 0,
                pieces: 0,
                attn: None,
                trace_parts: 0,
                sel_parts: 0,
                chain_start: 0,
                answer_root: ev.tokens_root.filter(|_| h18_now),
            };
            self.resolve_trace_audit(&mut a, tr.one_miss);
            self.trace_audits.insert(ev.response_txid, a);
        }

        let ripe: Vec<[u8; 32]> = self
            .trace_audits
            .iter()
            .filter(|(_, a)| a.seed.is_none() && daa >= a.accepted_daa + TRACE_SEED_DELAY_DAA)
            .map(|(k, _)| *k)
            .collect();
        let owed = |a: &TraceAudit| (required_pieces((tr.tier)(a.tier, a.accepted_daa).as_ref()) & !a.pieces).count_ones() as u64;
        let mut backlog: u64 = self.trace_audits.values().filter(|a| a.seed.is_some()).map(owed).sum();
        let mut chain_end: std::collections::BTreeMap<[u8; 32], u64> = std::collections::BTreeMap::new();
        for a in self.trace_audits.values().filter(|a| a.seed.is_some()) {
            let end = chain_end.entry(a.escrow_pubkey).or_insert(0);
            *end = (*end).max(if tr.sanction && a.chain_start != 0 { a.chain_start } else { a.deadline_daa });
        }
        for txid in ripe {
            let mut a = self.trace_audits.remove(&txid).unwrap();
            self.resolve_trace_audit(&mut a, tr.one_miss);
            if tr.sanction && a.identities.is_empty() && self.pending.get(&a.request_hash).is_some_and(|r| r.audit.is_none()) {
                self.trace_audits.insert(txid, a);
                continue;
            }
            let seed = trace_seed(&tr.chain_hash, &txid);
            let rules = if a.tier != TRACE_TIER_UNKNOWN && !a.identities.is_empty() { (tr.tier)(a.tier, a.accepted_daa) } else { None };
            if rules.as_ref().is_some_and(|r| r.audit_all || keryx_verifiable_inference::draw::audited(&seed)) {
                let prompt = if rules.as_ref().is_some_and(|r| r.attention) { attn_first_prompt_daa(a.n_prompt) } else { 0 };
                let lineup = self.lineup_at(a.accepted_daa);
                let generated = a.n_pos.saturating_sub(a.n_prompt);
                let own = daa + first_opening_window_daa(a.tier, a.max_tokens, generated, self.v2_at(daa), lineup) + prompt;
                let work = OPEN_AUDIT_WORK_PASSES
                    * service_work_daa(a.tier, a.n_prompt, a.n_pos.saturating_sub(a.n_prompt), self.lineup_at(a.accepted_daa));
                let start = chain_end.get(&a.escrow_pubkey).map_or(own, |&end| own.max(end + work));
                self.trace_roots.insert(txid, daa);
                if tr.sanction {
                    a.seed = Some(seed);
                    let phases = if rules.as_ref().is_some_and(|r| r.attention) {
                        ATTN_PHASES_RESERVED
                            * (TRACE_SEED_DELAY_DAA + attn_phase_window_daa(a.tier, a.max_tokens, a.n_prompt, a.n_pos, lineup) + backlog_daa(backlog))
                    } else {
                        0
                    };
                    if start + backlog_daa(backlog) + phases > a.accepted_daa + AUDIT_SPAN_DAA {
                        // Judged at once as an opening past its deadline.
                        a.deadline_daa = daa.saturating_sub(1);
                        self.trace_audits.insert(txid, a);
                        continue;
                    }
                    a.deadline_daa = start + backlog_daa(backlog);
                    a.chain_start = start;
                    chain_end.insert(a.escrow_pubkey, start);
                    if tr.audit_queue {
                        self.push_open_audits(&a, daa);
                    }
                } else {
                    if start - own > OPENING_BACKLOG_CAP_DAA {
                        self.drop_draw_candidates(&a.request_hash, &a.identities);
                        continue;
                    }
                    a.deadline_daa = start + backlog_daa(backlog);
                    a.seed = Some(seed);
                    chain_end.insert(a.escrow_pubkey, a.deadline_daa);
                }
                backlog += owed(&a);
                self.trace_audits.insert(txid, a);
            }
        }

        for (txid, a) in self.trace_audits.iter_mut() {
            if let Some(p) = a.attn.as_mut().filter(|p| !p.drawn && daa >= p.accepted_daa + TRACE_SEED_DELAY_DAA) {
                let child = attn_child_seed(&tr.chain_hash, txid, p.path.len() as u8);
                p.path.push(keryx_verifiable_inference::attn_blocks::draw_weighted_child(&child, &p.weights));
                p.drawn = true;
            }
        }

        for op in tr.openings {
            let Some(a) = self.trace_audits.get(&op.response_txid) else { continue };
            let Some(seed) = a.seed else { continue };
            if op.escrow_pubkey != a.escrow_pubkey {
                continue;
            }
            if let Some(block) = keryx_verifiable_inference::opening::seed_block(&op.body)
                && (!tr.seed_bind || trace_seed(&Hash::from_bytes(block), &op.response_txid) != seed)
            {
                continue;
            }
            let rules = (tr.tier)(a.tier, a.accepted_daa);
            let required = required_pieces(rules.as_ref());
            let piece = opening_body_piece(&op.body);
            if piece & required == 0 || a.pieces & piece != 0 {
                continue;
            }
            let is_part = piece == PIECE_TRACE && is_chain_part(&op.body);
            let part_bits = if is_part { chain_part_bits(&op.body) } else { None };
            if is_part && (!rules.as_ref().is_some_and(|r| r.chain_parts) || part_bits.is_some_and(|b| a.trace_parts & b != 0)) {
                continue;
            }
            let sel_bits = if piece == PIECE_SEL { sel_part_bits(&op.body) } else { None };
            if sel_bits.is_some_and(|b| a.sel_parts & b != 0 || !rules.as_ref().is_some_and(|r| r.chain_parts)) {
                continue;
            }
            if piece == PIECE_ATTN
                && let Some(path) = keryx_verifiable_inference::opening::attn_path(&op.body)
                && Some(&path[..]) != a.attn.as_ref().map_or(Some(&[][..]), AttnProgress::awaited)
            {
                continue;
            }
            let mut a = self.trace_audits.remove(&op.response_txid).unwrap();
            let mut next = None;
            let verdict = match &rules {
                Some(r) if piece == PIECE_ATTN => attn_opening_valid(r, &a, &seed, &op.response_txid, &op.body).map(|step| {
                    if let keryx_verifiable_inference::chain::AttnStep::Next { root, n, weights } = step {
                        next = Some((root, n, weights));
                    }
                }),
                Some(r) if piece == PIECE_RECUR => recur_opening_valid(r, &a, &seed, &op.response_txid, &op.body),
                Some(r) if piece == PIECE_RESID => resid_opening_valid(r, &a, &seed, &op.response_txid, &op.body),
                Some(r) if piece == PIECE_DECISION => decision_opening_valid(r, &a, &seed, &op.response_txid, &op.body),
                Some(r) if piece == PIECE_SEL => sel_opening_valid(r, &a, &seed, &op.response_txid, &op.body),
                Some(r) if piece == PIECE_COMP => comp_opening_valid(r, &a, &seed, &op.response_txid, &op.body),
                Some(r) if piece == PIECE_ENGRAM => engram_opening_valid(r, &a, &seed, &op.response_txid, &op.body),
                Some(_) if is_part && part_bits.is_none() => Err("trace part indices"),
                Some(r) if is_part => trace_part_valid(r, &a, &seed, &op.response_txid, &op.body),
                Some(r) => trace_opening_valid(r, &a, &seed, &op.response_txid, &op.body),
                None => Err("no rules"),
            };
            if let Some((root, n, weights)) = next {
                let path = a.attn.take().map(|p| p.path).unwrap_or_default();
                a.attn = Some(AttnProgress { path, root, n, accepted_daa: daa, drawn: false, weights });
                let window = attn_phase_window_daa(a.tier, a.max_tokens, a.n_prompt, a.n_pos, self.lineup_at(a.accepted_daa));
                a.deadline_daa = a.deadline_daa.max(daa + TRACE_SEED_DELAY_DAA + window + backlog_daa(backlog));
                if tr.sanction {
                    a.deadline_daa = a.deadline_daa.min(a.accepted_daa + AUDIT_SPAN_DAA);
                }
                self.trace_audits.insert(op.response_txid, a);
                continue;
            }
            if let Some(bits) = part_bits
                && verdict.is_ok()
                && (a.trace_parts | bits) != TRACE_PARTS_ALL
            {
                a.trace_parts |= bits;
                self.trace_audits.insert(op.response_txid, a);
                continue;
            }
            if let Some(bits) = sel_bits
                && verdict.is_ok()
                && (a.sel_parts | bits) != SEL_PARTS_ALL
            {
                a.sel_parts |= bits;
                self.trace_audits.insert(op.response_txid, a);
                continue;
            }
            if verdict.is_ok() && a.pieces | piece != required {
                a.pieces |= piece;
                if piece == PIECE_ATTN {
                    a.attn = None;
                }
                self.trace_audits.insert(op.response_txid, a);
                continue;
            }
            outcome.verdicts.push(TraceVerdict {
                response_txid: op.response_txid,
                request_hash: a.request_hash,
                responder: a.responder,
                cause: verdict.err(),
            });
            if verdict.is_ok() && tr.sanction && !warmup {
                for miner in a.identities.iter() {
                    let sid = self.strike_id(miner, a.tier, daa);
                    if !self.struck_at(&sid, daa) && self.strike_state(&sid).is_some_and(|e| e.count > 0) {
                        let preserved = self.reset_preserved_last_daa(&sid, daa);
                        self.strikes.insert(sid, StrikeEntry { count: 0, last_daa: preserved });
                        outcome.resets.push((sid, preserved));
                    }
                }
            }
            if verdict.is_err() {
                self.drop_draw_candidates(&a.request_hash, &a.identities);
                for miner in a.identities.iter() {
                    if tr.one_miss {
                        self.forget_struck(&a.request_hash, miner);
                    }
                    let sid = self.strike_id(miner, a.tier, daa);
                    if warmup || (tr.sanction && self.struck_at(&sid, daa)) || (tr.uniform_strikes && self.within_strike_interval(&sid, daa)) {
                        continue;
                    }
                    let count = if tr.uniform_strikes { self.consecutive_misses(&sid) + 1 } else { (self.consecutive_misses(&sid) + 1).max(2) };
                    let penalty = self.strike_penalty_of(miner, count, is_established(miner), daa);
                    self.strikes.insert(sid, StrikeEntry { count, last_daa: daa });
                    let burned = self.burn(miner, penalty);
                    if penalty == ServicePenalty::Suspend {
                        self.strikes.insert(sid, StrikeEntry { count: 0, last_daa: daa });
                    }
                    outcome.misses.push(ServiceMiss {
                        request_hash: a.request_hash,
                        miner: *miner,
                        strike_id: sid,
                        consecutive_misses: count,
                        penalty,
                        burned,
                        opening_missing: false,
                    });
                }
            }
        }

        let late: Vec<[u8; 32]> =
            self.trace_audits.iter().filter(|(_, a)| a.seed.is_some() && daa > a.deadline_daa).map(|(k, _)| *k).collect();
        for txid in late {
            let a = self.trace_audits.remove(&txid).unwrap();
            self.drop_draw_candidates(&a.request_hash, &a.identities);
            for miner in a.identities.iter() {
                if tr.one_miss {
                    self.forget_struck(&a.request_hash, miner);
                }
                if warmup {
                    continue;
                }
                let sid = self.strike_id(miner, a.tier, daa);
                let skip = if tr.sanction && !tr.uniform_strikes { self.struck_at(&sid, daa) } else { self.within_strike_interval(&sid, daa) };
                if skip {
                    continue;
                }
                let count = self.consecutive_misses(&sid) + 1;
                self.strikes.insert(sid, StrikeEntry { count, last_daa: daa });
                let penalty = self.strike_penalty_of(miner, count, is_established(miner), daa);
                let burned = self.burn(miner, penalty);
                if penalty == ServicePenalty::Suspend {
                    self.strikes.insert(sid, StrikeEntry { count: 0, last_daa: daa });
                }
                outcome.misses.push(ServiceMiss {
                    request_hash: a.request_hash,
                    miner: *miner,
                    strike_id: sid,
                    consecutive_misses: count,
                    penalty,
                    burned,
                    opening_missing: true,
                });
            }
        }

        self.trace_audits.retain(|_, a| a.seed.is_some() || a.accepted_daa + SERVICE_LEDGER_HORIZON_DAA > daa);
    }

    /// Last-strike daa a served-response reset carries forward, so a serve no longer disarms
    /// the strike rate-limit. 0 (the disarming legacy value) before the v2 gate.
    fn reset_preserved_last_daa(&self, identity: &Hash, daa: u64) -> u64 {
        if self.v2_at(daa) {
            self.strike_state(identity).map(|e| e.last_daa).unwrap_or(0)
        } else {
            0
        }
    }

    /// Penalty of the `count`-th consecutive miss of `miner` at `daa`.
    fn strike_penalty_of(&self, miner: &Hash, count: u32, established: bool, daa: u64) -> ServicePenalty {
        match strike_penalty_at(count, established, self.v2_at(daa)) {
            ServicePenalty::BurnClaims(_) if lineup_from(self.lineup_gates, daa).from_h19() => {
                ServicePenalty::BurnClaims(first_strike_claims_h19(self.vault.get(miner).map_or(0, |c| c.len())))
            }
            penalty => penalty,
        }
    }

    /// Takes the escrow claims a penalty burns out of the miner's vault: the `n` newest for
    /// `BurnClaims(n)`, everything still locked for `SlashAllPending` — and for `Suspend` too, so
    /// claims re-accumulated past the second strike stay burnable while the streak lasts.
    fn burn(&mut self, miner: &Hash, penalty: ServicePenalty) -> Vec<EscrowClaim> {
        let Some(claims) = self.vault.get_mut(miner) else {
            return Vec::new();
        };
        let take = match penalty {
            ServicePenalty::None => 0,
            ServicePenalty::BurnClaims(n) => (n as usize).min(claims.len()),
            ServicePenalty::SlashAllPending | ServicePenalty::Suspend => claims.len(),
        };
        let burned: Vec<EscrowClaim> = (0..take).map(|_| claims.pop_back().unwrap()).collect();
        if claims.is_empty() {
            self.vault.remove(miner);
        }
        burned
    }

    /// Drops the vault claims `is_burned` selects by owner and outpoint.
    pub fn drop_burned_claims(&mut self, is_burned: impl Fn(&Hash, &crate::tx::TransactionOutpoint) -> bool) {
        for (miner, claims) in self.vault.iter_mut() {
            claims.retain(|c| !is_burned(miner, &c.outpoint));
        }
        self.vault.retain(|_, claims| !claims.is_empty());
    }

    /// The miner's still-locked escrow claims, chain order (newest last).
    pub fn vault_claims(&self, miner: &Hash) -> Vec<EscrowClaim> {
        self.vault.get(miner).map(|claims| claims.iter().copied().collect()).unwrap_or_default()
    }

    /// The private-inference recipients of a pending request: `Some(sorted escrow keys)` while
    /// the request is pending and was sealed to named responders; `None` when it is unknown,
    /// expired or public. Mempool admission reads it to accept an inline response body only
    /// from a named responder of a live private request.
    /// Escrow key expected to sign the opening of a drawn response still awaiting it.
    pub fn awaited_opening_key(&self, response_txid: &[u8; 32]) -> Option<[u8; 32]> {
        self.trace_audits.get(response_txid).filter(|a| a.seed.is_some()).map(|a| a.escrow_pubkey)
    }

    /// Draw seed of a drawn response still awaiting its opening.
    pub fn awaited_opening_seed(&self, response_txid: &[u8; 32]) -> Option<[u8; 32]> {
        self.trace_audits.get(response_txid).and_then(|a| a.seed)
    }

    /// Window end of the armed audit of `request_hash` while a cohort identity delegating to
    /// `escrow_pubkey` has not responded yet.
    pub fn awaited_response_deadline(&self, request_hash: &[u8; 32], escrow_pubkey: &[u8; 32]) -> Option<u64> {
        let audit = self.pending.get(request_hash)?.audit.as_ref()?;
        let escrow = escrow_miner_key(escrow_pubkey);
        audit
            .delegations
            .iter()
            .any(|(e, id)| *e == escrow && audit.cohort.binary_search(id).is_ok() && !audit.responded.contains(id))
            .then_some(audit.window_end_daa)
    }

    /// What `request_hash` expects from the identity of `escrow_pubkey`; `None` when the request
    /// is not pending.
    pub fn request_await_status(&self, request_hash: &[u8; 32], escrow_pubkey: &[u8; 32]) -> Option<RequestAwait> {
        let req = self.pending.get(request_hash)?;
        if let Some(window_end_daa) = self.awaited_response_deadline(request_hash, escrow_pubkey) {
            return Some(RequestAwait::Awaited { window_end_daa });
        }
        let Some(draw) = &req.service_draw else {
            return Some(if req.audit.is_none() { RequestAwait::Awaited { window_end_daa: 0 } } else { RequestAwait::Closed });
        };
        let escrow = escrow_miner_key(escrow_pubkey);
        let sealed = req.recipients.is_empty() || req.recipients.binary_search(&escrow).is_ok();
        let relayed = match &req.audit {
            None => true,
            Some(a) => {
                draw.round < SERVICE_DRAW_ROUNDS
                    && !a.delegations.iter().any(|(e, _)| *e == escrow)
                    && !a.cohort.iter().any(|m| a.responded.contains(m))
            }
        };
        Some(if sealed && relayed { RequestAwait::Undrawn } else { RequestAwait::Closed })
    }

    /// Whether `request_hash` still misses its part `index`, committed to as `part_hash`; `None`
    /// when the request is not pending.
    pub fn prompt_part_awaited(&self, request_hash: &[u8; 32], index: u8, part_hash: &[u8; 32]) -> Option<bool> {
        Some(self.pending.get(request_hash)?.parts.as_ref().is_some_and(|p| p.awaits(index, part_hash)))
    }

    /// Blocks that carried the parts of `request_hash`, in order; `None` when the request is not
    /// pending or does not send its prompt in parts.
    pub fn prompt_part_blocks(&self, request_hash: &[u8; 32]) -> Option<Vec<Option<Hash>>> {
        Some(self.pending.get(request_hash)?.parts.as_ref()?.blocks.clone())
    }

    /// Whether `request_hash` awaits the release of its key in `round` to exactly `escrows`
    /// (ascending); `None` when the request is not pending.
    pub fn key_release_awaited(&self, request_hash: &[u8; 32], round: u8, escrows: &[Hash]) -> Option<bool> {
        let key = self.pending.get(request_hash)?.key.as_ref();
        Some(key.is_some_and(|key| key.awaited.is_some() && !key.is_named() && key.round == round && key.awaited_escrows() == escrows))
    }

    /// The release a pending keyless request awaits, if any.
    pub fn awaited_key(&self, request_hash: &[u8; 32]) -> Option<AwaitedKey> {
        let key = self.pending.get(request_hash)?.key.as_ref()?;
        let (since, _) = key.awaited.as_ref().filter(|_| !key.is_named())?;
        Some(AwaitedKey { round: key.round, escrows: key.awaited_escrows(), deadline_daa: since + KEY_RELEASE_WINDOW_DAA })
    }

    /// The round a pending keyless request draws next, while it awaits no release and may draw.
    pub fn next_key_round(&self, request_hash: &[u8; 32]) -> Option<u8> {
        let key = self.pending.get(request_hash)?.key.as_ref()?;
        (key.awaited.is_none() && key.round < SERVICE_DRAW_ROUNDS).then_some(key.round + 1)
    }

    /// Key commitment of a pending keyless request.
    pub fn key_commitment(&self, request_hash: &[u8; 32]) -> Option<KeyCommitmentBytes> {
        Some(self.pending.get(request_hash)?.key.as_ref()?.commitment)
    }

    /// Round and carrying block of the last key release accepted for a pending request.
    pub fn key_release_block(&self, request_hash: &[u8; 32]) -> Option<(u8, Hash)> {
        let key = self.pending.get(request_hash)?.key.as_ref().filter(|key| !key.is_named())?;
        let round = if key.awaited.is_some() { key.round - 1 } else { key.round };
        key.block.map(|block| (round, block))
    }

    /// Whether `request_hash` is pending under the service draw rule.
    pub fn request_is_drawn(&self, request_hash: &[u8; 32]) -> bool {
        self.pending.get(request_hash).is_some_and(|r| r.service_draw.is_some())
    }

    /// Whether a response to `request_hash` signed by `escrow_pubkey` can still count: the
    /// request awaits that responder, or is pending and not armed yet outside the draw rule.
    pub fn response_admissible(&self, request_hash: &[u8; 32], escrow_pubkey: &[u8; 32]) -> bool {
        self.pending.get(request_hash).is_some_and(|r| r.audit.is_none() && r.service_draw.is_none())
            || self.awaited_response_deadline(request_hash, escrow_pubkey).is_some()
    }

    /// Opening deadline of a drawn response still awaiting its opening.
    pub fn awaited_opening_deadline(&self, response_txid: &[u8; 32]) -> Option<u64> {
        self.trace_audits.get(response_txid).filter(|a| a.seed.is_some()).map(|a| a.deadline_daa)
    }

    /// The acceptance DAA a drawn response is audited at.
    pub fn awaited_opening_accepted_daa(&self, response_txid: &[u8; 32]) -> Option<u64> {
        self.trace_audits.get(response_txid).filter(|a| a.seed.is_some()).map(|a| a.accepted_daa)
    }

    /// Pieces a drawn response still owes, `required` giving the pieces of a tier at an
    /// acceptance DAA.
    pub fn awaited_opening_pieces(&self, response_txid: &[u8; 32], required: impl Fn(u8, u64) -> u8) -> Option<u8> {
        let a = self.trace_audits.get(response_txid).filter(|a| a.seed.is_some())?;
        Some(required(a.tier, a.accepted_daa) & !a.pieces)
    }

    /// Path of the attention phase a drawn response awaits; `None` while a child is still to
    /// draw or when no attention opening is awaited.
    /// Stage-2 trace parts already proven of a drawn audit whose trace piece is still owed.
    pub fn awaited_trace_parts(&self, response_txid: &[u8; 32]) -> Option<u8> {
        self.trace_audits.get(response_txid).filter(|a| a.seed.is_some() && a.pieces & PIECE_TRACE == 0).map(|a| a.trace_parts)
    }

    /// Selection halves already proven of a drawn audit whose selection piece is still owed.
    pub fn awaited_sel_parts(&self, response_txid: &[u8; 32]) -> Option<u8> {
        self.trace_audits.get(response_txid).filter(|a| a.seed.is_some() && a.pieces & PIECE_SEL == 0).map(|a| a.sel_parts)
    }

    pub fn awaited_attention_path(&self, response_txid: &[u8; 32]) -> Option<Vec<u64>> {
        let a = self.trace_audits.get(response_txid).filter(|a| a.seed.is_some() && a.pieces & PIECE_ATTN == 0)?;
        match &a.attn {
            None => Some(Vec::new()),
            Some(p) => p.awaited().map(<[u64]>::to_vec),
        }
    }

    pub fn private_recipients(&self, request_hash: &[u8; 32]) -> Option<&[Hash]> {
        self.pending.get(request_hash).filter(|r| !r.recipients.is_empty()).map(|r| r.recipients.as_slice())
    }

    /// The armed audit cohort (sorted identities) of a pending request, if armed. Diagnostics.
    pub fn audit_cohort(&self, request_hash: &[u8; 32]) -> Option<Vec<Hash>> {
        self.pending.get(request_hash).and_then(|r| r.audit.as_ref()).map(|a| a.cohort.clone())
    }

    /// Installs the persisted strike baseline the delta folds over (the store content at the
    /// fold anchor).
    pub fn set_base(&mut self, base: std::sync::Arc<std::collections::BTreeMap<Hash, StrikeEntry>>) {
        self.base = base;
    }

    /// Installs the persisted first-sighting baseline (dedup source for sighting events).
    pub fn set_first_seen_base(&mut self, base: std::sync::Arc<std::collections::BTreeMap<Hash, u64>>) {
        self.first_seen_base = base;
    }

    /// Drops the folded strike and first-sighting deltas and installs the persisted baselines.
    pub fn set_persisted_baselines(
        &mut self,
        base: std::sync::Arc<std::collections::BTreeMap<Hash, StrikeEntry>>,
        first_seen_base: std::sync::Arc<std::collections::BTreeMap<Hash, u64>>,
    ) {
        self.strikes.clear();
        self.first_seen.clear();
        self.base = base;
        self.first_seen_base = first_seen_base;
    }

    /// Whether `service_bond_v2_activation` is live at `daa`.
    /// Under the sanction rule a response on an audited tier resets the streak only at an
    /// accepted opening, not when it is credited.
    fn reset_waits_for_opening(&self, traces: Option<&TraceInputs>, request_hash: &[u8; 32], responder: &Hash, tier: u8, daa: u64) -> bool {
        let Some(tr) = traces.filter(|tr| tr.sanction) else { return false };
        let audited = |at: u64| (tr.tier)(tier, at).is_some_and(|rules| rules.audit_all);
        audited(daa)
            || self.trace_audits.values().any(|a| a.request_hash == *request_hash && a.responder == *responder && audited(a.accepted_daa))
    }

    fn v2_at(&self, daa: u64) -> bool {
        self.window_v2_activation_daa.is_some_and(|a| daa >= a)
    }

    /// Installs the `service_bond_v2_activation` daa the arming path reads.
    pub fn set_window_v2_activation(&mut self, daa: u64) {
        self.window_v2_activation_daa = Some(daa);
    }

    /// Installs the network's burnable window.
    pub fn set_burnable_window(&mut self, daa: u64) {
        self.burnable_window_daa = Some(daa);
    }

    /// Installs the network's minimum daa between two strikes.
    pub fn set_strike_interval(&mut self, daa: u64) {
        self.strike_interval_daa = Some(daa);
    }

    /// Installs the reward-routing activation daa.
    pub fn set_reward_routing_activation(&mut self, daa: u64) {
        self.reward_routing_daa = Some(daa);
    }

    /// Installs the H18 lineup activation daa.
    pub fn set_h18_activation(&mut self, daa: u64) {
        self.lineup_gates.h18 = Some(daa);
    }

    /// Installs the H19 activation daa.
    pub fn set_h19_activation(&mut self, daa: u64) {
        self.lineup_gates.h19 = Some(daa);
    }

    /// Installs the models published on chain.
    pub fn set_models(&mut self, models: Option<&'static crate::model_schedule::ModelSchedule>) {
        self.lineup_gates.models = models;
    }

    /// Lineup of a request accepted at `accepted_daa`.
    fn lineup_at(&self, accepted_daa: u64) -> Lineup {
        lineup_from(self.lineup_gates, accepted_daa)
    }

    /// Awards `rh` to `identity` if the request is routed, unawarded, and carries a reward.
    /// A warmup fold sets the winner without emitting — the reward row is already persisted.
    fn maybe_award(&mut self, rh: &[u8; 32], identity: Hash, warmup: bool, outcome: &mut FoldOutcome) {
        if self.reward_routing_daa.is_none() {
            return;
        }
        let spk = self.producer_spk.get(&identity).cloned();
        let routed_from = self.reward_routing_daa.unwrap();
        let Some(req) = self.pending.get_mut(rh) else { return };
        if req.accepted_daa < routed_from || req.winner.is_some() || req.reward == 0 {
            return;
        }
        req.winner = Some(identity);
        if !warmup {
            outcome.rewards.push(ServiceReward { request_hash: *rh, winner: identity, amount: req.reward, spk });
        }
    }

    /// Credits `served` on the reward of `rh`. An open draw takes them as candidates until it
    /// closes; otherwise the first credit opens a draw under the draw rule, or wins outright.
    fn credit_reward(&mut self, rh: &[u8; 32], served: &[Hash], daa: u64, draw_rule: bool, warmup: bool, outcome: &mut FoldOutcome) {
        let gates = self.lineup_gates;
        let Some(&first) = served.first() else { return };
        let Some(routed_from) = self.reward_routing_daa else { return };
        let Some(req) = self.pending.get_mut(rh) else { return };
        if let Some(draw) = req.draw.as_mut() {
            if daa <= draw.close_daa {
                for identity in served {
                    if !draw.candidates.iter().any(|(c, _)| c == identity) {
                        draw.candidates.push((*identity, daa));
                    }
                }
            }
            return;
        }
        if req.accepted_daa < routed_from || req.winner.is_some() || req.reward == 0 {
            return;
        }
        if draw_rule {
            let lineup = lineup_from(gates, req.accepted_daa);
            let close_daa = daa + service_window_daa_v3(req.tier, req.prompt_bound(lineup), req.max_tokens, lineup).div_ceil(2);
            req.draw = Some(RewardDraw { open_daa: daa, close_daa, candidates: served.iter().map(|id| (*id, daa)).collect() });
            return;
        }
        self.maybe_award(rh, first, warmup, outcome);
    }

    /// Binds every trace audit whose request is now armed to the cohort identities it serves.
    fn resolve_trace_audits(&mut self, one_miss: bool) {
        let unresolved: Vec<[u8; 32]> = self.trace_audits.iter().filter(|(_, a)| a.identities.is_empty()).map(|(k, _)| *k).collect();
        for k in unresolved {
            let mut a = self.trace_audits.remove(&k).unwrap();
            self.resolve_trace_audit(&mut a, one_miss);
            self.trace_audits.insert(k, a);
        }
    }

    /// `(request hash, identity)` of every identity still awaiting the verdict of a trace audit.
    fn audits_awaiting(&self) -> std::collections::BTreeSet<([u8; 32], Hash)> {
        self.trace_audits.values().flat_map(|a| a.identities.iter().map(move |id| (a.request_hash, *id))).collect()
    }

    /// Removes identities the audit sanctioned on `rh` from its open or held draw.
    fn drop_draw_candidates(&mut self, rh: &[u8; 32], identities: &[Hash]) {
        if identities.is_empty() {
            return;
        }
        if let Some(draw) = self.pending.get_mut(rh).and_then(|r| r.draw.as_mut()) {
            draw.candidates.retain(|(id, _)| !identities.contains(id));
        }
        if let Some(h) = self.held_draws.get_mut(rh) {
            h.draw.candidates.retain(|(id, _)| !identities.contains(id));
        }
    }

    /// Closes the draw of `rh` at the end of its request's window, or holds it while a
    /// candidate awaits the verdict of its audit.
    fn close_or_hold_draw(
        &mut self,
        rh: &[u8; 32],
        chain_hash: &Hash,
        awaiting: &std::collections::BTreeSet<([u8; 32], Hash)>,
        warmup: bool,
        outcome: &mut FoldOutcome,
    ) {
        let held = self.pending.get(rh).and_then(|r| r.draw.as_ref()).is_some_and(|d| draw_awaits_audit(awaiting, rh, d));
        if !held {
            self.close_draw(rh, chain_hash, warmup, outcome);
            return;
        }
        let req = self.pending.get_mut(rh).unwrap();
        let draw = req.draw.take().unwrap();
        self.held_draws.insert(*rh, HeldDraw { draw, reward: req.reward });
    }

    /// Draws the winner of `rh` among its remaining candidates, seeded by the closing chain
    /// block; with none left the reward stays burned.
    fn close_draw(&mut self, rh: &[u8; 32], chain_hash: &Hash, warmup: bool, outcome: &mut FoldOutcome) {
        let Some(req) = self.pending.get_mut(rh) else { return };
        let Some(draw) = req.draw.take() else { return };
        let reward = req.reward;
        let winner = self.award_draw(rh, &draw, reward, chain_hash, warmup, outcome);
        let req = self.pending.get_mut(rh).unwrap();
        match winner {
            Some(w) => req.winner = Some(w),
            None => req.reward = 0,
        }
    }

    /// Draws and pays the winner of `draw` for `reward`; `None` when no candidate is left.
    fn award_draw(&mut self, rh: &[u8; 32], draw: &RewardDraw, reward: u64, chain_hash: &Hash, warmup: bool, outcome: &mut FoldOutcome) -> Option<Hash> {
        let mut candidates: Vec<Hash> = draw.candidates.iter().map(|(id, _)| *id).collect();
        candidates.sort_unstable();
        candidates.dedup();
        let winner = candidates[assign_index(&reward_draw_seed(chain_hash, rh), candidates.len())?];
        if !warmup {
            let spk = self.producer_spk.get(&winner).cloned();
            outcome.rewards.push(ServiceReward { request_hash: *rh, winner, amount: reward, spk });
        }
        Some(winner)
    }

    /// Pushes the deadlines of the open audits of `armed`'s escrow key by the work of `armed`,
    /// up to [`AUDIT_SPAN_DAA`] after each one's acceptance.
    fn push_open_audits(&mut self, armed: &TraceAudit, daa: u64) {
        let generated = armed.n_pos.saturating_sub(armed.n_prompt).min(armed.max_tokens);
        let push = AUDIT_QUEUE_PASSES * service_work_daa(armed.tier, armed.n_prompt, generated, self.lineup_at(armed.accepted_daa));
        for o in self.trace_audits.values_mut() {
            if o.escrow_pubkey == armed.escrow_pubkey && o.seed.is_some() && o.deadline_daa >= daa {
                o.deadline_daa = o.deadline_daa.saturating_add(push).min(o.accepted_daa + AUDIT_SPAN_DAA).max(o.deadline_daa);
            }
        }
    }

    /// Sets the per-member queue and the deadline of an audit just armed under the v3 window:
    /// each member's queue is the work of the other armed requests it has not answered yet.
    /// Returns whether the deadline fits the ledger horizon whole.
    fn set_queued_window(&mut self, rh: &[u8; 32], daa: u64) -> bool {
        let Some(req) = self.pending.get(rh) else { return true };
        let Some(audit) = req.audit.as_ref() else { return true };
        let queue: Vec<(u64, bool)> = audit
            .cohort
            .iter()
            .map(|m| {
                let ahead: Vec<u64> = self
                    .pending
                    .iter()
                    .filter(|(h, j)| {
                        *h != rh && j.audit.as_ref().is_some_and(|ja| ja.cohort.binary_search(m).is_ok() && !ja.responded.contains(m))
                    })
                    .map(|(_, j)| j.reference_work(self.lineup_at(j.accepted_daa)))
                    .collect();
                let audits: u64 = self
                    .trace_audits
                    .values()
                    .filter(|a| a.identities.contains(m))
                    .map(|a| {
                        OPEN_AUDIT_WORK_PASSES
                            * service_work_daa(a.tier, a.n_prompt, a.n_pos.saturating_sub(a.n_prompt), self.lineup_at(a.accepted_daa))
                    })
                    .sum();
                (ahead.iter().sum::<u64>() + audits, ahead.len() > SERVICE_QUEUE_CAP)
            })
            .collect();
        let lineup = self.lineup_at(req.accepted_daa);
        let own = service_window_daa_v3(req.tier, req.prompt_bound(lineup), req.max_tokens, lineup);
        let horizon_end = req.accepted_daa + SERVICE_LEDGER_HORIZON_DAA - 2;
        let whole_end = daa + own + queue.iter().map(|(q, _)| *q).max().unwrap_or(0);
        let end = whole_end.min(horizon_end);
        let audit = self.pending.get_mut(rh).unwrap().audit.as_mut().unwrap();
        audit.window_end_daa = end;
        if let Some(w) = audit.v3.as_mut() {
            w.queue = queue;
        }
        whole_end <= horizon_end
    }

    /// Draws the next round of `rh` among `pool`, the `(identity, escrow key, blocks produced)`
    /// eligible now. `None` while the first round waits for its seed, or while the audits of every
    /// miner left take all the room; the drawn `(identity, escrow key)` pairs otherwise, empty
    /// when the request can no longer be served.
    fn draw_service_round(
        &mut self,
        rh: &[u8; 32],
        chain_hash: &Hash,
        daa: u64,
        mut pool: Vec<(Hash, Hash, u64)>,
        attention: bool,
    ) -> Option<Vec<(Hash, Hash)>> {
        let req = self.pending.get(rh)?;
        let ready_daa = req.ready_daa()?;
        let state = req.service_draw.as_ref()?;
        if !req.recipients.is_empty() {
            if !state.checked {
                let escrows: Vec<Hash> = pool.iter().map(|(_, escrow, _)| *escrow).collect();
                let target = private_target_cohort(&req.cohort_seed, &escrows);
                let uncovered = target.iter().filter(|e| req.recipients.binary_search(e).is_err()).count();
                if uncovered > private_cohort_tolerance(target.len()) {
                    return Some(Vec::new());
                }
            }
            pool.retain(|(_, escrow, _)| req.recipients.binary_search(escrow).is_ok());
        }
        pool.retain(|(id, _, _)| state.drawn.binary_search(id).is_err());
        let mut weights: std::collections::BTreeMap<Hash, u64> = Default::default();
        for (id, _, n) in pool.iter() {
            *weights.entry(*id).or_default() += n;
        }
        let waits = state.round == 0 && weights.len() > SERVICE_DRAW_MINERS && daa < ready_daa + SERVICE_DRAW_DELAY_DAA;
        let round = state.round + 1;
        let busy = if waits { Default::default() } else { self.busy_miners() };
        if !waits && !weights.is_empty() {
            let full = self.audit_bound_miners(rh, daa, attention);
            weights.retain(|id, _| !full.contains(id));
            if weights.is_empty() {
                return None;
            }
        }
        let state = self.pending.get_mut(rh)?.service_draw.as_mut()?;
        state.checked = true;
        if waits {
            return None;
        }
        let drawn = draw_service_miners(chain_hash, rh, round, &weights, &busy);
        state.round = round;
        state.drawn.extend(drawn.iter().copied());
        state.drawn.sort_unstable();
        pool.retain(|(id, _, _)| drawn.binary_search(id).is_ok());
        if self.pending.get(rh)?.key.is_some() {
            return Some(key_holders(pool));
        }
        Some(pool.into_iter().map(|(id, escrow, _)| (id, escrow)).collect())
    }

    /// Makes the miners that hold the key of `rh` from the request itself its first round. A list its
    /// requester may not name, or of miners that cannot take it, leaves the request to the draw.
    fn take_named_miners(&mut self, rh: &[u8; 32], escrows: &[Hash], block: Hash, tr: &TraceInputs, daa: u64) {
        let (Some(pool), Some(req)) = (tr.service_draw, self.pending.get(rh)) else { return };
        let fresh = req.accepted_daa == daa && req.audit.is_none() && req.parts.is_none();
        if !fresh || !req.service_draw.as_ref().is_some_and(|d| d.round == 0) || !req.key.as_ref().is_some_and(|k| k.round == 0) {
            return;
        }
        let attention = (tr.tier)(req.tier, req.accepted_daa).is_some_and(|rules| rules.attention);
        let Some(mut miners) = accepted_named_miners(&req.cohort_seed, pool(req.tier), escrows) else { return };
        let (busy, full) = (self.busy_miners(), self.audit_bound_miners(rh, daa, attention));
        miners.retain(|(id, _)| !busy.contains(id) && !full.contains(id));
        if miners.is_empty() {
            return;
        }
        let mut drawn: Vec<Hash> = miners.iter().map(|(id, _)| *id).collect();
        drawn.dedup();
        let req = self.pending.get_mut(rh).unwrap();
        req.service_draw = Some(ServiceDraw { checked: true, round: 1, drawn });
        let key = req.key.as_mut().unwrap();
        (key.round, key.awaited, key.block) = (1, Some((daa, miners)), Some(block));
    }

    /// Identities whose open audits and unanswered requests leave no room inside
    /// [`AUDIT_SPAN_DAA`] for the whole audit of an answer to `rh` accepted from now on.
    fn audit_bound_miners(&self, rh: &[u8; 32], daa: u64, attention: bool) -> std::collections::BTreeSet<Hash> {
        let Some(req) = self.pending.get(rh) else { return Default::default() };
        let lineup = self.lineup_at(req.accepted_daa);
        let (p, g) = (req.prompt_bound(lineup), req.max_tokens);
        let mut first = daa + TRACE_SEED_DELAY_DAA + first_opening_window_daa(req.tier, g, g, true, lineup);
        let mut phases = 0;
        if attention {
            first += attn_first_prompt_daa(p);
            phases = ATTN_PHASES_RESERVED * (TRACE_SEED_DELAY_DAA + attn_phase_window_daa(req.tier, g, p, p.saturating_add(g), lineup));
        }
        // `identity -> (end of its open audits, work still to be audited)`.
        let mut load: std::collections::BTreeMap<Hash, (u64, u64)> = Default::default();
        for a in self.trace_audits.values() {
            let work = service_work_daa(a.tier, a.n_prompt, a.n_pos.saturating_sub(a.n_prompt), self.lineup_at(a.accepted_daa));
            for id in a.identities.iter() {
                let entry = load.entry(*id).or_default();
                if a.chain_start > 0 {
                    entry.0 = entry.0.max(a.chain_start);
                } else {
                    entry.1 += OPEN_AUDIT_WORK_PASSES * work;
                }
            }
        }
        for (_, other) in self.pending.iter().filter(|(h, _)| *h != rh) {
            let work = other.reference_work(self.lineup_at(other.accepted_daa));
            if let Some((_, miners)) = other.key.as_ref().and_then(|key| key.awaited.as_ref()) {
                for keys in miners.chunk_by(|a, b| a.0 == b.0) {
                    load.entry(keys[0].0).or_default().1 += OPEN_AUDIT_WORK_PASSES * work;
                }
            }
            let Some(audit) = other.audit.as_ref() else { continue };
            for id in audit.cohort.iter().filter(|id| !audit.responded.contains(id)) {
                load.entry(*id).or_default().1 += OPEN_AUDIT_WORK_PASSES * work;
            }
        }
        let own = OPEN_AUDIT_WORK_PASSES * service_work_daa(req.tier, p, g, lineup);
        load.into_iter().filter(|(_, (end, work))| first.max(*end) + work + own + phases > daa + AUDIT_SPAN_DAA).map(|(id, _)| id).collect()
    }

    /// Identities that owe [`SERVICE_DRAW_BUSY_REQUESTS`] answers or more.
    fn busy_miners(&self) -> std::collections::BTreeSet<Hash> {
        let mut owed: std::collections::BTreeMap<Hash, usize> = Default::default();
        for audit in self.pending.values().filter_map(|r| r.audit.as_ref()) {
            for id in audit.cohort.iter().filter(|id| !audit.responded.contains(id)) {
                *owed.entry(*id).or_default() += 1;
            }
        }
        owed.into_iter().filter(|(_, n)| *n >= SERVICE_DRAW_BUSY_REQUESTS).map(|(id, _)| id).collect()
    }

    /// The small reorg-restore state: everything but the vault (whose restore goes through the
    /// per-block undo log — cloning a full burnable window per chain block does not scale).
    pub fn light_snapshot(&self) -> LightSnapshot {
        LightSnapshot {
            pending: self.pending.clone(),
            early_responses: self.early_responses.clone(),
            strikes: self.strikes.clone(),
            first_seen: self.first_seen.clone(),
            base: self.base.clone(),
            first_seen_base: self.first_seen_base.clone(),
            producer_spk: self.producer_spk.clone(),
            audited: self.audited.clone(),
            trace_audits: self.trace_audits.clone(),
            early_shapes: self.early_shapes.clone(),
            early_traces: self.early_traces.clone(),
            trace_roots: self.trace_roots.clone(),
            held_draws: self.held_draws.clone(),
        }
    }

    /// Restores everything but the vault from a light snapshot.
    pub fn restore_light(&mut self, snap: &LightSnapshot) {
        self.pending = snap.pending.clone();
        self.early_responses = snap.early_responses.clone();
        self.strikes = snap.strikes.clone();
        self.first_seen = snap.first_seen.clone();
        self.base = snap.base.clone();
        self.first_seen_base = snap.first_seen_base.clone();
        self.producer_spk = snap.producer_spk.clone();
        self.audited = snap.audited.clone();
        self.trace_audits = snap.trace_audits.clone();
        self.early_shapes = snap.early_shapes.clone();
        self.early_traces = snap.early_traces.clone();
        self.trace_roots = snap.trace_roots.clone();
        self.held_draws = snap.held_draws.clone();
    }

    /// Reverses one folded block's vault mutations — the exact inverse of the fold's op order
    /// (adds at the back, then window-expiry pops at the front, then burn pops at the back):
    /// burns are re-pushed first (newest last), then expired claims re-enter at the front
    /// (oldest first), then the block's own adds pop off the back.
    pub fn undo_vault(&mut self, added: &[(Hash, EscrowClaim)], misses: &[ServiceMiss], expired: &[(Hash, EscrowClaim)]) {
        for miss in misses.iter().rev() {
            for claim in miss.burned.iter().rev() {
                self.vault.entry(miss.miner).or_default().push_back(*claim);
            }
        }
        for (miner, claim) in expired.iter().rev() {
            self.vault.entry(*miner).or_default().push_front(*claim);
        }
        for (miner, claim) in added.iter().rev() {
            let claims = self.vault.get_mut(miner).expect("undo of an add requires the deque to exist");
            let popped = claims.pop_back().expect("undo of an add requires the claim to be present");
            debug_assert_eq!(popped, *claim);
            if claims.is_empty() {
                self.vault.remove(miner);
            }
        }
    }

    /// The miner's strike state: the folded delta, falling back to the persisted baseline.
    /// Whether a traced response answers a request the ledger holds, from one of its recipients,
    /// drawn if its request is under the draw rule.
    fn trace_response_known(&self, ev: &TraceResponseEvent) -> bool {
        self.pending.get(&ev.request_hash).is_some_and(|r| {
            (r.recipients.is_empty() || r.recipients.contains(&ev.responder))
                && (r.audit.is_some() || r.key.as_ref().is_none_or(|key| key.awaits(&ev.responder)))
                && (r.service_draw.is_none() || r.audit.as_ref().is_none_or(|a| a.delegations.iter().any(|(e, _)| *e == ev.responder)))
        })
    }

    /// Whether the miner already took a strike in the block at `daa`: under the sanction rule a
    /// miner takes at most one strike and no reset per block.
    fn struck_at(&self, miner: &Hash, daa: u64) -> bool {
        self.strike_state(miner).is_some_and(|e| e.last_daa == daa)
    }

    fn strike_state(&self, miner: &Hash) -> Option<StrikeEntry> {
        self.strikes.get(miner).or_else(|| self.base.get(miner)).copied()
    }

    /// The miner's consecutive-miss count. Never expires by time: only a served response or an
    /// executed suspension resets it.
    pub fn consecutive_misses(&self, miner: &Hash) -> u32 {
        self.strike_state(miner).map(|e| e.count).unwrap_or(0)
    }

    /// Currently pending (accepted, unserved, unexpired) request count.
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Live strike entries as (miner, count, last strike daa): the baseline and the delta merged
    /// (delta wins), zero counts excluded.
    pub fn strike_entries(&self) -> Vec<(Hash, u32, u64)> {
        let mut merged = self.base.as_ref().clone();
        for (m, e) in self.strikes.iter() {
            merged.insert(*m, *e);
        }
        merged.into_iter().filter(|(_, e)| e.count > 0).map(|(m, e)| (m, e.count, e.last_daa)).collect()
    }
}

/// Self-contained image of the ledger after one chain block: the effective state, baselines
/// folded in, so two nodes holding the same state encode the same bytes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ServiceLedgerSnapshot {
    vault: std::collections::BTreeMap<Hash, Vec<EscrowClaim>>,
    pending: std::collections::BTreeMap<[u8; 32], PendingRequest>,
    early_responses: std::collections::BTreeMap<[u8; 32], (u64, Vec<Hash>)>,
    strikes: std::collections::BTreeMap<Hash, StrikeEntry>,
    first_seen: std::collections::BTreeMap<Hash, u64>,
    audited: std::collections::BTreeMap<[u8; 32], u64>,
    producer_spk: std::collections::BTreeMap<Hash, ScriptPublicKey>,
    /// `(chain daa, identity, tier, escrow key)` of the paid blues of the chain blocks inside
    /// the eligibility window ending at the snapshot block, chain order — what a cohort walk
    /// below the pruning point reads.
    pub recent_producers: Vec<(u64, Hash, u8, Hash)>,
    trace_audits: std::collections::BTreeMap<[u8; 32], TraceAudit>,
    early_shapes: std::collections::BTreeMap<([u8; 32], Hash), TraceShape>,
    early_traces: std::collections::BTreeMap<([u8; 32], Hash), EarlyTrace>,
    trace_roots: std::collections::BTreeMap<[u8; 32], u64>,
    held_draws: std::collections::BTreeMap<[u8; 32], HeldDraw>,
    /// Tier reserve state after the snapshot block, once the reserve rule applies.
    pub tier_reserve: Option<crate::coinbase::TierReserve>,
    /// KRX rates published up to the snapshot block, from H19.
    pub krx_rates: Option<crate::krx_rate::KrxRates>,
    /// Reward grids published up to the snapshot block, from Ignition.
    pub reward_grids: Option<crate::reward_grid::RewardGrids>,
    /// Models published up to the snapshot block, committed by `reward_grids`.
    pub models: Option<&'static crate::model_schedule::ModelSchedule>,
}

const SNAPSHOT_ENCODING_VERSION: u8 = 1;
/// Encoding 1 plus a trailing private-recipient section (`[n: u32] n × [request_hash: 32]
/// [cohort seed: 36] [k: u32] [k × escrow key: 32]`, pending order, ascending keys). Emitted only when a pending
/// request carries recipients, so every snapshot without one keeps its historical bytes and
/// hash, and one byte form per state keeps the encoding canonical.
const SNAPSHOT_ENCODING_VERSION_PRIVATE: u8 = 2;
/// Private section (possibly empty) followed by the trace audits.
const SNAPSHOT_ENCODING_VERSION_TRACE: u8 = 3;
/// Private and trace sections (possibly empty) followed by the prompt lengths of the pending
/// requests that carry one (`[n: u32] n × [request_hash: 32] [prompt_len: u32]`, pending order)
/// and the early shapes (`[n: u32] n × [request_hash: 32] [responder: 32] [n_prompt: u32]
/// [n_pos: u32] [answer_len: u32]`, key order).
const SNAPSHOT_ENCODING_VERSION_SHAPE: u8 = 4;
/// Private, trace and shape sections (possibly empty) followed by the admitted trace roots
/// (`[n: u32] n × [root: 32] [daa: u64]`, key order).
const SNAPSHOT_ENCODING_VERSION_ROOT: u8 = 5;
/// Private, trace, shape and root sections (possibly empty) followed by the pending requests
/// whose prompt was proven to fit the tier context floor (`[n: u32] n × [request_hash: 32]`,
/// pending order).
const SNAPSHOT_ENCODING_VERSION_CONTEXT: u8 = 6;
/// Sections of version 6 (possibly empty) followed by the open reward draws (`[n: u32] n ×
/// [request_hash: 32] [open_daa: u64] [close_daa: u64] [k: u32] k × [identity: 32] [daa: u64]`,
/// pending order) and the v3 windows (`[n: u32] n × [request_hash: 32] [arm_daa: u64] [q: u32]
/// q × [queued: u64] [capped: u8] [a: u32] a × [identity: 32] [daa: u64] [traced: u8]
/// ([n_prompt: u32] [generated: u32] when traced)`, pending order, queue in cohort order).
const SNAPSHOT_ENCODING_VERSION_QUEUE: u8 = 7;
/// Sections of version 7 (possibly empty) followed by the trace audits holding one proven piece
/// of two (`[n: u32] n × [response_txid: 32] [piece: u8]`, key order).
const SNAPSHOT_ENCODING_VERSION_ATTN: u8 = 8;
/// Sections of version 8 (possibly empty) followed by the attention openings short of their
/// last phase (`[n: u32] n × [response_txid: 32] [k: u8] k × [child: u64] [root: 32]
/// [children: u64] [accepted_daa: u64] [drawn: u8] children × [weight: u16]`, key order).
const SNAPSHOT_ENCODING_VERSION_PHASES: u8 = 10;
/// Sections of version 10 (possibly empty) followed by the draws held past their request's
/// window (`[n: u32] n × [request_hash: 32] [reward: u64] [open_daa: u64] [close_daa: u64]
/// [k: u32] k × [identity: 32] [daa: u64]`, key order).
const SNAPSHOT_ENCODING_VERSION_HELD: u8 = 11;
/// Sections of version 11 (possibly empty) followed by the trace fields of the responses
/// accepted before their request (`[n: u32] n × [request_hash: 32] [responder: 32]
/// [response_txid: 32] [escrow_pubkey: 32] [trace_root: 32] [stage: u8] [tokens: u8]`, key order).
const SNAPSHOT_ENCODING_VERSION_EARLY: u8 = 12;
/// Sections of version 12 (possibly empty) followed by the chain deadlines of the drawn audits
/// (`[n: u32] n × [response_txid: 32] [chain_start: u64]`, key order).
const SNAPSHOT_ENCODING_VERSION_CHAIN: u8 = 13;
/// Sections of version 13 (possibly empty) followed by the tier reserve after the snapshot block
/// (`[reserve: u64]`).
const SNAPSHOT_ENCODING_VERSION_RESERVE: u8 = 14;
/// Sections of version 14 followed by the kept `tokens_root` of the trace audits
/// (`[n: u32] n × [response_txid: 32] [root: 32]`, key order) and of the early traces
/// (`[m: u32] m × [request_hash: 32] [responder: 32] [root: 32]`, key order), not both empty.
const SNAPSHOT_ENCODING_VERSION_ANSWER: u8 = 15;
/// Sections of version 15 (the answer section possibly empty) followed by the stage-2 trace parts
/// already proven of the drawn audits (`[n: u32] n × [response_txid: 32] [parts: u8]`, key order),
/// not empty.
const SNAPSHOT_ENCODING_VERSION_PARTS: u8 = 16;
/// Version 16 with the selection halves already proven after each entry's trace parts
/// (`[n: u32] n × [response_txid: 32] [parts: u8] [selection halves: u8]`).
const SNAPSHOT_ENCODING_VERSION_SEL_PARTS: u8 = 17;
/// Sections of version 17 (the trace parts possibly empty) followed by the pending requests under
/// the service draw rule (`[n: u32] n × [request_hash: 32] [checked: u8] [round: u8] [k: u32]
/// k × [identity: 32]`, pending order, ascending identities), not empty.
const SNAPSHOT_ENCODING_VERSION_SERVICE_DRAW: u8 = 18;
/// Sections of version 18 (possibly empty) followed by the pending requests sent in parts
/// (`[n: u32] n × [request_hash: 32] [k: u8] k × ([part hash: 32] [accepted: u8] [block: 32 when
/// accepted]) [complete_daa: u64]`, pending order) and the announced prompt tokens (`[n: u32] n ×
/// [request_hash: 32] [tokens: u32]`, pending order).
const SNAPSHOT_ENCODING_VERSION_PROMPT_PARTS: u8 = 19;
/// Sections of version 19 (possibly empty) followed by the KRX rates (`[n: u8] n × [hour: u64]
/// [rate: u64]`, oldest first).
const SNAPSHOT_ENCODING_VERSION_KRX_RATES: u8 = 20;
/// Sections of version 20 (`0xff` in place of the count without rates) followed by the pending
/// keyless requests (`[n: u32] n × [request_hash: 32] [commitment: 66] [round: u8] [released: u8]
/// [block: 32 when released] [awaited: u8] when awaited ([since: u64] [k: u32] k × [identity: 32]
/// [escrow key: 32])`, pending order), not empty.
const SNAPSHOT_ENCODING_VERSION_KEYS: u8 = 21;
/// Sections of version 21 (the keyless requests possibly empty) followed by the reward grids
/// (`RewardGrids::to_bytes`).
const SNAPSHOT_ENCODING_VERSION_GRIDS: u8 = 22;
/// Children an attention phase may commit.
const MAX_ATTN_CHILDREN: u64 = 1 << 16;

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("length overflow")?;
        let slice = self.bytes.get(self.pos..end).ok_or("truncated snapshot")?;
        self.pos = end;
        Ok(slice)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn hash(&mut self) -> Result<Hash, String> {
        Ok(Hash::from_bytes(self.take(32)?.try_into().unwrap()))
    }
    fn key(&mut self) -> Result<[u8; 32], String> {
        Ok(self.take(32)?.try_into().unwrap())
    }
    fn hashes(&mut self) -> Result<Vec<Hash>, String> {
        let n = self.u32()? as usize;
        (0..n).map(|_| self.hash()).collect()
    }
}

fn put_uvarint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn read_uvarint(r: &mut Reader<'_>) -> Result<u64, String> {
    let mut v: u64 = 0;
    for shift in (0..64).step_by(7) {
        let b = r.u8()?;
        v |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            if b == 0 && shift > 0 {
                return Err("non-canonical varint".into());
            }
            return Ok(v);
        }
    }
    Err("varint overflow".into())
}

fn put_hashes(out: &mut Vec<u8>, hashes: &[Hash]) {
    out.extend_from_slice(&(hashes.len() as u32).to_le_bytes());
    for h in hashes {
        out.extend_from_slice(&h.as_bytes());
    }
}

impl ServiceLedgerSnapshot {
    /// Canonical byte form; the input of [`Self::hash`] and of the sync transfer.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let private: Vec<(&[u8; 32], &PrivateCohortSeed, &Vec<Hash>)> = self
            .pending
            .iter()
            .filter(|(_, r)| !r.recipients.is_empty())
            .map(|(rh, r)| (rh, &r.cohort_seed, &r.recipients))
            .collect();
        let shaped = self.pending.values().any(|r| r.prompt_len > 0) || !self.early_shapes.is_empty();
        let fit: Vec<&[u8; 32]> = self.pending.iter().filter(|(_, r)| r.fit_proven).map(|(rh, _)| rh).collect();
        let drawn: Vec<(&[u8; 32], &RewardDraw)> = self.pending.iter().filter_map(|(rh, r)| r.draw.as_ref().map(|d| (rh, d))).collect();
        let windowed: Vec<(&[u8; 32], &QueuedWindow)> =
            self.pending.iter().filter_map(|(rh, r)| r.audit.as_ref().and_then(|a| a.v3.as_ref()).map(|w| (rh, w))).collect();
        let halves: Vec<(&[u8; 32], u8)> = self.trace_audits.iter().filter(|(_, a)| a.pieces != 0).map(|(k, a)| (k, a.pieces)).collect();
        let phased: Vec<(&[u8; 32], &AttnProgress)> = self.trace_audits.iter().filter_map(|(k, a)| a.attn.as_ref().map(|p| (k, p))).collect();
        let chained: Vec<(&[u8; 32], u64)> = self.trace_audits.iter().filter(|(_, a)| a.chain_start != 0).map(|(k, a)| (k, a.chain_start)).collect();
        let answered: Vec<(&[u8; 32], &[u8; 32])> = self.trace_audits.iter().filter_map(|(k, a)| a.answer_root.as_ref().map(|r| (k, r))).collect();
        let early_answered: Vec<(&([u8; 32], Hash), &[u8; 32])> =
            self.early_traces.iter().filter_map(|(k, t)| t.answer_root.as_ref().map(|r| (k, r))).collect();
        let parted: Vec<(&[u8; 32], u8, u8)> =
            self.trace_audits.iter().filter(|(_, a)| a.trace_parts != 0 || a.sel_parts != 0).map(|(k, a)| (k, a.trace_parts, a.sel_parts)).collect();
        let service_drawn: Vec<(&[u8; 32], &ServiceDraw)> =
            self.pending.iter().filter_map(|(rh, r)| r.service_draw.as_ref().map(|d| (rh, d))).collect();
        let split: Vec<(&[u8; 32], &PromptParts)> = self.pending.iter().filter_map(|(rh, r)| r.parts.as_ref().map(|p| (rh, p))).collect();
        let sized: Vec<(&[u8; 32], u32)> = self.pending.iter().filter(|(_, r)| r.prompt_tokens > 0).map(|(rh, r)| (rh, r.prompt_tokens)).collect();
        let keyed: Vec<(&[u8; 32], &RequestKey)> = self.pending.iter().filter_map(|(rh, r)| r.key.as_ref().map(|k| (rh, k))).collect();
        let version = if self.reward_grids.is_some() {
            SNAPSHOT_ENCODING_VERSION_GRIDS
        } else if !keyed.is_empty() {
            SNAPSHOT_ENCODING_VERSION_KEYS
        } else if self.krx_rates.is_some() {
            SNAPSHOT_ENCODING_VERSION_KRX_RATES
        } else if !split.is_empty() || !sized.is_empty() {
            SNAPSHOT_ENCODING_VERSION_PROMPT_PARTS
        } else if !service_drawn.is_empty() {
            SNAPSHOT_ENCODING_VERSION_SERVICE_DRAW
        } else if parted.iter().any(|&(_, _, sel)| sel != 0) {
            SNAPSHOT_ENCODING_VERSION_SEL_PARTS
        } else if !parted.is_empty() {
            SNAPSHOT_ENCODING_VERSION_PARTS
        } else if !answered.is_empty() || !early_answered.is_empty() {
            SNAPSHOT_ENCODING_VERSION_ANSWER
        } else if self.tier_reserve.is_some() {
            SNAPSHOT_ENCODING_VERSION_RESERVE
        } else if !chained.is_empty() {
            SNAPSHOT_ENCODING_VERSION_CHAIN
        } else if !self.early_traces.is_empty() {
            SNAPSHOT_ENCODING_VERSION_EARLY
        } else if !self.held_draws.is_empty() {
            SNAPSHOT_ENCODING_VERSION_HELD
        } else if !phased.is_empty() {
            SNAPSHOT_ENCODING_VERSION_PHASES
        } else if !halves.is_empty() {
            SNAPSHOT_ENCODING_VERSION_ATTN
        } else if !drawn.is_empty() || !windowed.is_empty() {
            SNAPSHOT_ENCODING_VERSION_QUEUE
        } else if !fit.is_empty() {
            SNAPSHOT_ENCODING_VERSION_CONTEXT
        } else if !self.trace_roots.is_empty() {
            SNAPSHOT_ENCODING_VERSION_ROOT
        } else if shaped {
            SNAPSHOT_ENCODING_VERSION_SHAPE
        } else if !self.trace_audits.is_empty() {
            SNAPSHOT_ENCODING_VERSION_TRACE
        } else if private.is_empty() {
            SNAPSHOT_ENCODING_VERSION
        } else {
            SNAPSHOT_ENCODING_VERSION_PRIVATE
        };
        out.push(version);
        out.extend_from_slice(&(self.vault.len() as u32).to_le_bytes());
        for (miner, claims) in self.vault.iter() {
            out.extend_from_slice(&miner.as_bytes());
            out.extend_from_slice(&(claims.len() as u32).to_le_bytes());
            for c in claims {
                out.extend_from_slice(&c.outpoint.transaction_id.as_bytes());
                out.extend_from_slice(&c.outpoint.index.to_le_bytes());
                out.extend_from_slice(&c.value.to_le_bytes());
                out.extend_from_slice(&c.daa.to_le_bytes());
            }
        }
        out.extend_from_slice(&(self.pending.len() as u32).to_le_bytes());
        for (rh, r) in self.pending.iter() {
            out.extend_from_slice(rh);
            out.push(r.tier);
            out.extend_from_slice(&r.max_tokens.to_le_bytes());
            out.extend_from_slice(&r.accepted_daa.to_le_bytes());
            out.extend_from_slice(&r.reward.to_le_bytes());
            match r.winner {
                Some(w) => {
                    out.push(1);
                    out.extend_from_slice(&w.as_bytes());
                }
                None => out.push(0),
            }
            match &r.audit {
                Some(a) => {
                    out.push(1);
                    put_hashes(&mut out, &a.cohort);
                    out.extend_from_slice(&(a.delegations.len() as u32).to_le_bytes());
                    for (e, id) in a.delegations.iter() {
                        out.extend_from_slice(&e.as_bytes());
                        out.extend_from_slice(&id.as_bytes());
                    }
                    put_hashes(&mut out, &a.responded);
                    out.extend_from_slice(&a.window_end_daa.to_le_bytes());
                }
                None => out.push(0),
            }
            put_hashes(&mut out, &r.early_responders);
        }
        out.extend_from_slice(&(self.early_responses.len() as u32).to_le_bytes());
        for (rh, (seen, keys)) in self.early_responses.iter() {
            out.extend_from_slice(rh);
            out.extend_from_slice(&seen.to_le_bytes());
            put_hashes(&mut out, keys);
        }
        out.extend_from_slice(&(self.strikes.len() as u32).to_le_bytes());
        for (m, e) in self.strikes.iter() {
            out.extend_from_slice(&m.as_bytes());
            out.extend_from_slice(&e.count.to_le_bytes());
            out.extend_from_slice(&e.last_daa.to_le_bytes());
        }
        out.extend_from_slice(&(self.first_seen.len() as u32).to_le_bytes());
        for (m, daa) in self.first_seen.iter() {
            out.extend_from_slice(&m.as_bytes());
            out.extend_from_slice(&daa.to_le_bytes());
        }
        out.extend_from_slice(&(self.audited.len() as u32).to_le_bytes());
        for (rh, daa) in self.audited.iter() {
            out.extend_from_slice(rh);
            out.extend_from_slice(&daa.to_le_bytes());
        }
        out.extend_from_slice(&(self.producer_spk.len() as u32).to_le_bytes());
        for (m, spk) in self.producer_spk.iter() {
            out.extend_from_slice(&m.as_bytes());
            out.extend_from_slice(&spk.version().to_le_bytes());
            out.extend_from_slice(&(spk.script().len() as u16).to_le_bytes());
            out.extend_from_slice(spk.script());
        }
        out.extend_from_slice(&(self.recent_producers.len() as u32).to_le_bytes());
        for (daa, id, tier, escrow) in self.recent_producers.iter() {
            out.extend_from_slice(&daa.to_le_bytes());
            out.extend_from_slice(&id.as_bytes());
            out.push(*tier);
            out.extend_from_slice(&escrow.as_bytes());
        }
        if version >= SNAPSHOT_ENCODING_VERSION_PRIVATE {
            out.extend_from_slice(&(private.len() as u32).to_le_bytes());
            for (rh, seed, recipients) in private {
                out.extend_from_slice(rh);
                out.extend_from_slice(seed);
                put_hashes(&mut out, recipients);
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_TRACE {
            out.extend_from_slice(&(self.trace_audits.len() as u32).to_le_bytes());
            for (txid, a) in self.trace_audits.iter() {
                out.extend_from_slice(txid);
                out.extend_from_slice(&a.request_hash);
                out.extend_from_slice(&a.responder.as_bytes());
                out.extend_from_slice(&a.escrow_pubkey);
                out.extend_from_slice(&a.trace_root);
                out.extend_from_slice(&a.n_prompt.to_le_bytes());
                out.extend_from_slice(&a.n_pos.to_le_bytes());
                out.extend_from_slice(&a.accepted_daa.to_le_bytes());
                out.push(a.tier);
                out.extend_from_slice(&a.max_tokens.to_le_bytes());
                put_hashes(&mut out, &a.identities);
                match &a.seed {
                    Some(s) => {
                        out.push(1);
                        out.extend_from_slice(s);
                        out.extend_from_slice(&a.deadline_daa.to_le_bytes());
                    }
                    None => out.push(0),
                }
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_SHAPE {
            let lens: Vec<(&[u8; 32], u32)> = self.pending.iter().filter(|(_, r)| r.prompt_len > 0).map(|(rh, r)| (rh, r.prompt_len)).collect();
            out.extend_from_slice(&(lens.len() as u32).to_le_bytes());
            for (rh, len) in lens {
                out.extend_from_slice(rh);
                out.extend_from_slice(&len.to_le_bytes());
            }
            out.extend_from_slice(&(self.early_shapes.len() as u32).to_le_bytes());
            for ((rh, key), shape) in self.early_shapes.iter() {
                out.extend_from_slice(rh);
                out.extend_from_slice(&key.as_bytes());
                out.extend_from_slice(&shape.n_prompt.to_le_bytes());
                out.extend_from_slice(&shape.n_pos.to_le_bytes());
                out.extend_from_slice(&shape.answer_len.to_le_bytes());
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_ROOT {
            out.extend_from_slice(&(self.trace_roots.len() as u32).to_le_bytes());
            for (root, daa) in self.trace_roots.iter() {
                out.extend_from_slice(root);
                out.extend_from_slice(&daa.to_le_bytes());
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_CONTEXT {
            out.extend_from_slice(&(fit.len() as u32).to_le_bytes());
            for rh in fit {
                out.extend_from_slice(rh);
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_QUEUE {
            out.extend_from_slice(&(drawn.len() as u32).to_le_bytes());
            for (rh, d) in drawn {
                out.extend_from_slice(rh);
                out.extend_from_slice(&d.open_daa.to_le_bytes());
                out.extend_from_slice(&d.close_daa.to_le_bytes());
                out.extend_from_slice(&(d.candidates.len() as u32).to_le_bytes());
                for (id, at) in d.candidates.iter() {
                    out.extend_from_slice(&id.as_bytes());
                    out.extend_from_slice(&at.to_le_bytes());
                }
            }
            out.extend_from_slice(&(windowed.len() as u32).to_le_bytes());
            for (rh, w) in windowed {
                out.extend_from_slice(rh);
                out.extend_from_slice(&w.arm_daa.to_le_bytes());
                out.extend_from_slice(&(w.queue.len() as u32).to_le_bytes());
                for (queued, capped) in w.queue.iter() {
                    out.extend_from_slice(&queued.to_le_bytes());
                    out.push(*capped as u8);
                }
                out.extend_from_slice(&(w.answers.len() as u32).to_le_bytes());
                for (id, at, shape) in w.answers.iter() {
                    out.extend_from_slice(&id.as_bytes());
                    out.extend_from_slice(&at.to_le_bytes());
                    match shape {
                        Some((n_prompt, generated)) => {
                            out.push(1);
                            out.extend_from_slice(&n_prompt.to_le_bytes());
                            out.extend_from_slice(&generated.to_le_bytes());
                        }
                        None => out.push(0),
                    }
                }
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_ATTN {
            out.extend_from_slice(&(halves.len() as u32).to_le_bytes());
            for (txid, piece) in halves {
                out.extend_from_slice(txid);
                out.push(piece);
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_PHASES {
            out.extend_from_slice(&(phased.len() as u32).to_le_bytes());
            for (txid, p) in phased {
                out.extend_from_slice(txid);
                out.push(p.path.len() as u8);
                for c in &p.path {
                    out.extend_from_slice(&c.to_le_bytes());
                }
                out.extend_from_slice(&p.root);
                out.extend_from_slice(&p.n.to_le_bytes());
                out.extend_from_slice(&p.accepted_daa.to_le_bytes());
                out.push(p.drawn as u8);
                for w in &p.weights {
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_HELD {
            out.extend_from_slice(&(self.held_draws.len() as u32).to_le_bytes());
            for (rh, h) in self.held_draws.iter() {
                out.extend_from_slice(rh);
                out.extend_from_slice(&h.reward.to_le_bytes());
                out.extend_from_slice(&h.draw.open_daa.to_le_bytes());
                out.extend_from_slice(&h.draw.close_daa.to_le_bytes());
                out.extend_from_slice(&(h.draw.candidates.len() as u32).to_le_bytes());
                for (id, at) in h.draw.candidates.iter() {
                    out.extend_from_slice(&id.as_bytes());
                    out.extend_from_slice(&at.to_le_bytes());
                }
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_EARLY {
            out.extend_from_slice(&(self.early_traces.len() as u32).to_le_bytes());
            for ((rh, key), t) in self.early_traces.iter() {
                out.extend_from_slice(rh);
                out.extend_from_slice(&key.as_bytes());
                out.extend_from_slice(&t.response_txid);
                out.extend_from_slice(&t.escrow_pubkey);
                out.extend_from_slice(&t.trace_root);
                out.push(t.stage);
                out.push(t.tokens as u8);
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_CHAIN {
            out.extend_from_slice(&(chained.len() as u32).to_le_bytes());
            for (txid, start) in chained {
                out.extend_from_slice(txid);
                out.extend_from_slice(&start.to_le_bytes());
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_RESERVE {
            let reserve = self.tier_reserve.unwrap_or_default();
            out.extend_from_slice(&reserve.reserve.to_le_bytes());
            out.extend_from_slice(&reserve.ask_average.to_le_bytes());
        }
        if version >= SNAPSHOT_ENCODING_VERSION_ANSWER {
            out.extend_from_slice(&(answered.len() as u32).to_le_bytes());
            for (txid, root) in answered {
                out.extend_from_slice(txid);
                out.extend_from_slice(root);
            }
            out.extend_from_slice(&(early_answered.len() as u32).to_le_bytes());
            for ((rh, key), root) in early_answered {
                out.extend_from_slice(rh);
                out.extend_from_slice(&key.as_bytes());
                out.extend_from_slice(root);
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_PARTS {
            out.extend_from_slice(&(parted.len() as u32).to_le_bytes());
            for (txid, parts, sel) in parted {
                out.extend_from_slice(txid);
                out.push(parts);
                if version >= SNAPSHOT_ENCODING_VERSION_SEL_PARTS {
                    out.push(sel);
                }
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_SERVICE_DRAW {
            out.extend_from_slice(&(service_drawn.len() as u32).to_le_bytes());
            for (rh, d) in service_drawn {
                out.extend_from_slice(rh);
                out.push(d.checked as u8);
                out.push(d.round);
                put_hashes(&mut out, &d.drawn);
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_PROMPT_PARTS {
            out.extend_from_slice(&(split.len() as u32).to_le_bytes());
            for (rh, p) in split {
                out.extend_from_slice(rh);
                out.push(p.hashes.len() as u8);
                for (hash, block) in p.hashes.iter().zip(p.blocks.iter()) {
                    out.extend_from_slice(hash);
                    out.push(block.is_some() as u8);
                    if let Some(block) = block {
                        out.extend_from_slice(&block.as_bytes());
                    }
                }
                out.extend_from_slice(&p.complete_daa.to_le_bytes());
            }
            out.extend_from_slice(&(sized.len() as u32).to_le_bytes());
            for (rh, tokens) in sized {
                out.extend_from_slice(rh);
                out.extend_from_slice(&tokens.to_le_bytes());
            }
        }
        if let Some(rates) = &self.krx_rates {
            out.push(rates.hours().len() as u8);
            for (hour, rate) in rates.hours() {
                out.extend_from_slice(&hour.to_le_bytes());
                out.extend_from_slice(&rate.to_le_bytes());
            }
        } else if version >= SNAPSHOT_ENCODING_VERSION_KEYS {
            out.push(0xff);
        }
        if version >= SNAPSHOT_ENCODING_VERSION_KEYS {
            out.extend_from_slice(&(keyed.len() as u32).to_le_bytes());
            for (rh, key) in keyed {
                out.extend_from_slice(rh);
                out.extend_from_slice(&key.commitment);
                out.push(key.round);
                out.push(key.block.is_some() as u8);
                if let Some(block) = &key.block {
                    out.extend_from_slice(&block.as_bytes());
                }
                out.push(key.awaited.is_some() as u8);
                if let Some((since, miners)) = &key.awaited {
                    out.extend_from_slice(&since.to_le_bytes());
                    out.extend_from_slice(&(miners.len() as u32).to_le_bytes());
                    for (id, escrow) in miners {
                        out.extend_from_slice(&id.as_bytes());
                        out.extend_from_slice(&escrow.as_bytes());
                    }
                }
            }
        }
        if let Some(grids) = &self.reward_grids {
            out.extend_from_slice(&grids.to_bytes());
            let models = self.models.map_or(&[][..], |m| m.to_bytes());
            out.extend_from_slice(&(models.len() as u32).to_le_bytes());
            out.extend_from_slice(models);
        }
        out
    }

    /// Parses [`Self::to_bytes`] output; rejects malformed, unordered or trailing data.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader { bytes, pos: 0 };
        let version = r.u8()?;
        if !matches!(
            version,
            SNAPSHOT_ENCODING_VERSION
                | SNAPSHOT_ENCODING_VERSION_PRIVATE
                | SNAPSHOT_ENCODING_VERSION_TRACE
                | SNAPSHOT_ENCODING_VERSION_SHAPE
                | SNAPSHOT_ENCODING_VERSION_ROOT
                | SNAPSHOT_ENCODING_VERSION_CONTEXT
                | SNAPSHOT_ENCODING_VERSION_QUEUE
                | SNAPSHOT_ENCODING_VERSION_ATTN
                | SNAPSHOT_ENCODING_VERSION_PHASES
                | SNAPSHOT_ENCODING_VERSION_HELD
                | SNAPSHOT_ENCODING_VERSION_EARLY
                | SNAPSHOT_ENCODING_VERSION_CHAIN
                | SNAPSHOT_ENCODING_VERSION_RESERVE
                | SNAPSHOT_ENCODING_VERSION_ANSWER
                | SNAPSHOT_ENCODING_VERSION_PARTS
                | SNAPSHOT_ENCODING_VERSION_SEL_PARTS
                | SNAPSHOT_ENCODING_VERSION_SERVICE_DRAW
                | SNAPSHOT_ENCODING_VERSION_PROMPT_PARTS
                | SNAPSHOT_ENCODING_VERSION_KRX_RATES
                | SNAPSHOT_ENCODING_VERSION_KEYS
                | SNAPSHOT_ENCODING_VERSION_GRIDS
        ) {
            return Err("unsupported snapshot encoding".into());
        }
        let mut snap = Self::default();
        let n = r.u32()?;
        for _ in 0..n {
            let miner = r.hash()?;
            let k = r.u32()?;
            let mut claims = Vec::with_capacity(k.min(1 << 16) as usize);
            for _ in 0..k {
                let txid = r.hash()?;
                let index = r.u32()?;
                let value = r.u64()?;
                let daa = r.u64()?;
                claims.push(EscrowClaim { outpoint: crate::tx::TransactionOutpoint::new(txid, index), value, daa });
            }
            if claims.is_empty() || snap.vault.insert(miner, claims).is_some() {
                return Err("malformed vault".into());
            }
        }
        let n = r.u32()?;
        for _ in 0..n {
            let rh = r.key()?;
            let tier = r.u8()?;
            let max_tokens = r.u32()?;
            let accepted_daa = r.u64()?;
            let reward = r.u64()?;
            let winner = match r.u8()? {
                0 => None,
                1 => Some(r.hash()?),
                _ => return Err("malformed winner".into()),
            };
            let audit = match r.u8()? {
                0 => None,
                1 => {
                    let cohort = r.hashes()?;
                    let k = r.u32()? as usize;
                    let mut delegations = Vec::with_capacity(k.min(1 << 16));
                    for _ in 0..k {
                        let e = r.hash()?;
                        let id = r.hash()?;
                        delegations.push((e, id));
                    }
                    let responded = r.hashes()?;
                    let window_end_daa = r.u64()?;
                    Some(Audit { cohort, delegations, responded, window_end_daa, v3: None })
                }
                _ => return Err("malformed audit".into()),
            };
            let early_responders = r.hashes()?;
            let req = PendingRequest {
                tier,
                max_tokens,
                accepted_daa,
                reward,
                winner,
                audit,
                early_responders,
                recipients: Vec::new(),
                cohort_seed: [0u8; 36],
                prompt_len: 0,
                fit_proven: false,
                draw: None,
                service_draw: None,
                parts: None,
                key: None,
                prompt_tokens: 0,
            };
            if snap.pending.insert(rh, req).is_some() {
                return Err("malformed pending".into());
            }
        }
        let n = r.u32()?;
        for _ in 0..n {
            let rh = r.key()?;
            let seen = r.u64()?;
            let keys = r.hashes()?;
            if snap.early_responses.insert(rh, (seen, keys)).is_some() {
                return Err("malformed early responses".into());
            }
        }
        let n = r.u32()?;
        for _ in 0..n {
            let m = r.hash()?;
            let count = r.u32()?;
            let last_daa = r.u64()?;
            if snap.strikes.insert(m, StrikeEntry { count, last_daa }).is_some() {
                return Err("malformed strikes".into());
            }
        }
        let n = r.u32()?;
        for _ in 0..n {
            let m = r.hash()?;
            let daa = r.u64()?;
            if snap.first_seen.insert(m, daa).is_some() {
                return Err("malformed first_seen".into());
            }
        }
        let n = r.u32()?;
        for _ in 0..n {
            let rh = r.key()?;
            let daa = r.u64()?;
            if snap.audited.insert(rh, daa).is_some() {
                return Err("malformed audited".into());
            }
        }
        let n = r.u32()?;
        for _ in 0..n {
            let m = r.hash()?;
            let version = r.u16()?;
            let len = r.u16()? as usize;
            let script = r.take(len)?;
            if snap.producer_spk.insert(m, ScriptPublicKey::from_vec(version, script.to_vec())).is_some() {
                return Err("malformed producer_spk".into());
            }
        }
        let n = r.u32()?;
        for _ in 0..n {
            let daa = r.u64()?;
            let id = r.hash()?;
            let tier = r.u8()?;
            let escrow = r.hash()?;
            snap.recent_producers.push((daa, id, tier, escrow));
        }
        if version >= SNAPSHOT_ENCODING_VERSION_PRIVATE {
            let n = r.u32()?;
            if n == 0 && version == SNAPSHOT_ENCODING_VERSION_PRIVATE {
                return Err("empty private section".into());
            }
            for _ in 0..n {
                let rh = r.key()?;
                let seed: PrivateCohortSeed = r.take(36)?.try_into().unwrap();
                let keys = r.hashes()?;
                if keys.is_empty() || keys.windows(2).any(|w| w[0] >= w[1]) {
                    return Err("malformed private recipients".into());
                }
                match snap.pending.get_mut(&rh) {
                    Some(req) if req.recipients.is_empty() => {
                        req.recipients = keys;
                        req.cohort_seed = seed;
                    }
                    _ => return Err("malformed private section".into()),
                }
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_TRACE {
            let n = r.u32()?;
            if n == 0 && version == SNAPSHOT_ENCODING_VERSION_TRACE {
                return Err("empty trace section".into());
            }
            for _ in 0..n {
                let txid = r.key()?;
                let mut a = TraceAudit {
                    request_hash: r.key()?,
                    responder: r.hash()?,
                    escrow_pubkey: r.key()?,
                    trace_root: r.key()?,
                    n_prompt: r.u32()?,
                    n_pos: r.u32()?,
                    accepted_daa: r.u64()?,
                    tier: r.u8()?,
                    max_tokens: r.u32()?,
                    identities: r.hashes()?,
                    seed: None,
                    deadline_daa: 0,
                    pieces: 0,
                    attn: None,
                    trace_parts: 0,
                    sel_parts: 0,
                    chain_start: 0,
                    answer_root: None,
                };
                match r.u8()? {
                    0 => {}
                    1 => {
                        a.seed = Some(r.key()?);
                        a.deadline_daa = r.u64()?;
                    }
                    _ => return Err("malformed trace audit".into()),
                }
                if snap.trace_audits.insert(txid, a).is_some() {
                    return Err("malformed trace section".into());
                }
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_SHAPE {
            let n = r.u32()?;
            for _ in 0..n {
                let rh = r.key()?;
                let len = r.u32()?;
                match snap.pending.get_mut(&rh) {
                    Some(req) if req.prompt_len == 0 && len > 0 => req.prompt_len = len,
                    _ => return Err("malformed prompt lengths".into()),
                }
            }
            let n = r.u32()?;
            for _ in 0..n {
                let rh = r.key()?;
                let key = r.hash()?;
                let shape = TraceShape { n_prompt: r.u32()?, n_pos: r.u32()?, answer_len: r.u32()? };
                if snap.early_shapes.insert((rh, key), shape).is_some() {
                    return Err("malformed early shapes".into());
                }
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_ROOT {
            let n = r.u32()?;
            if n == 0 && version == SNAPSHOT_ENCODING_VERSION_ROOT {
                return Err("empty root section".into());
            }
            for _ in 0..n {
                let root = r.key()?;
                let daa = r.u64()?;
                if snap.trace_roots.insert(root, daa).is_some() {
                    return Err("malformed trace roots".into());
                }
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_CONTEXT {
            let n = r.u32()?;
            if n == 0 && version == SNAPSHOT_ENCODING_VERSION_CONTEXT {
                return Err("empty context section".into());
            }
            for _ in 0..n {
                let rh = r.key()?;
                match snap.pending.get_mut(&rh) {
                    Some(req) if !req.fit_proven => req.fit_proven = true,
                    _ => return Err("malformed context section".into()),
                }
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_QUEUE {
            let n_draws = r.u32()?;
            for _ in 0..n_draws {
                let rh = r.key()?;
                let open_daa = r.u64()?;
                let close_daa = r.u64()?;
                let k = r.u32()? as usize;
                let mut candidates = Vec::with_capacity(k.min(1 << 16));
                for _ in 0..k {
                    let id = r.hash()?;
                    let at = r.u64()?;
                    candidates.push((id, at));
                }
                match snap.pending.get_mut(&rh) {
                    Some(req) if req.draw.is_none() => req.draw = Some(RewardDraw { open_daa, close_daa, candidates }),
                    _ => return Err("malformed draw section".into()),
                }
            }
            let n_windows = r.u32()?;
            if n_draws == 0 && n_windows == 0 && version == SNAPSHOT_ENCODING_VERSION_QUEUE {
                return Err("empty queue section".into());
            }
            for _ in 0..n_windows {
                let rh = r.key()?;
                let arm_daa = r.u64()?;
                let q = r.u32()? as usize;
                let mut queue = Vec::with_capacity(q.min(1 << 16));
                for _ in 0..q {
                    let queued = r.u64()?;
                    let capped = match r.u8()? {
                        0 => false,
                        1 => true,
                        _ => return Err("malformed queue".into()),
                    };
                    queue.push((queued, capped));
                }
                let k = r.u32()? as usize;
                let mut answers = Vec::with_capacity(k.min(1 << 16));
                for _ in 0..k {
                    let id = r.hash()?;
                    let at = r.u64()?;
                    let shape = match r.u8()? {
                        0 => None,
                        1 => Some((r.u32()?, r.u32()?)),
                        _ => return Err("malformed answer".into()),
                    };
                    answers.push((id, at, shape));
                }
                match snap.pending.get_mut(&rh).and_then(|req| req.audit.as_mut()) {
                    Some(a) if a.v3.is_none() && a.cohort.len() == queue.len() => a.v3 = Some(QueuedWindow { arm_daa, queue, answers }),
                    _ => return Err("malformed window section".into()),
                }
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_ATTN {
            let n = r.u32()?;
            if n == 0 && version == SNAPSHOT_ENCODING_VERSION_ATTN {
                return Err("empty attention section".into());
            }
            for _ in 0..n {
                let txid = r.key()?;
                let piece = r.u8()?;
                match snap.trace_audits.get_mut(&txid) {
                    Some(a) if a.pieces == 0 && a.seed.is_some() && piece != 0 && piece & !PIECE_ALL == 0 && piece != PIECE_ALL => a.pieces = piece,
                    _ => return Err("malformed attention section".into()),
                }
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_PHASES {
            let n = r.u32()?;
            if n == 0 && version == SNAPSHOT_ENCODING_VERSION_PHASES {
                return Err("empty phase section".into());
            }
            for _ in 0..n {
                let txid = r.key()?;
                let k = r.u8()? as usize;
                let path = (0..k).map(|_| r.u64()).collect::<Result<Vec<_>, _>>()?;
                let root = r.key()?;
                let children = r.u64()?;
                let accepted_daa = r.u64()?;
                let drawn = match r.u8()? {
                    0 => false,
                    1 => true,
                    _ => return Err("malformed phase section".into()),
                };
                if !(1..=MAX_ATTN_CHILDREN).contains(&children) {
                    return Err("malformed phase section".into());
                }
                let weights = (0..children).map(|_| r.u16()).collect::<Result<Vec<_>, _>>()?;
                let ok = weights.iter().all(|&w| w >= 1) && (!drawn || path.last().is_some_and(|&c| c < children));
                match snap.trace_audits.get_mut(&txid) {
                    Some(a) if ok && a.attn.is_none() && a.seed.is_some() && a.pieces & PIECE_ATTN == 0 => {
                        a.attn = Some(AttnProgress { path, root, n: children, accepted_daa, drawn, weights })
                    }
                    _ => return Err("malformed phase section".into()),
                }
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_HELD {
            let n = r.u32()?;
            if n == 0 && version == SNAPSHOT_ENCODING_VERSION_HELD {
                return Err("empty held draw section".into());
            }
            for _ in 0..n {
                let rh = r.key()?;
                let reward = r.u64()?;
                let open_daa = r.u64()?;
                let close_daa = r.u64()?;
                let k = r.u32()? as usize;
                let mut candidates = Vec::with_capacity(k.min(1 << 16));
                for _ in 0..k {
                    let id = r.hash()?;
                    let at = r.u64()?;
                    candidates.push((id, at));
                }
                if snap.held_draws.insert(rh, HeldDraw { draw: RewardDraw { open_daa, close_daa, candidates }, reward }).is_some() {
                    return Err("malformed held draw section".into());
                }
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_EARLY {
            let n = r.u32()?;
            if n == 0 && version == SNAPSHOT_ENCODING_VERSION_EARLY {
                return Err("empty early trace section".into());
            }
            for _ in 0..n {
                let rh = r.key()?;
                let key = r.hash()?;
                let t = EarlyTrace {
                    response_txid: r.key()?,
                    escrow_pubkey: r.key()?,
                    trace_root: r.key()?,
                    stage: r.u8()?,
                    tokens: match r.u8()? {
                        0 => false,
                        1 => true,
                        _ => return Err("malformed early trace".into()),
                    },
                    answer_root: None,
                };
                if snap.early_traces.insert((rh, key), t).is_some() {
                    return Err("malformed early trace section".into());
                }
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_CHAIN {
            let n = r.u32()?;
            if n == 0 && version == SNAPSHOT_ENCODING_VERSION_CHAIN {
                return Err("empty chain section".into());
            }
            for _ in 0..n {
                let txid = r.key()?;
                let start = r.u64()?;
                match snap.trace_audits.get_mut(&txid) {
                    Some(a) if a.seed.is_some() && a.chain_start == 0 && start != 0 => a.chain_start = start,
                    _ => return Err("malformed chain section".into()),
                }
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_RESERVE {
            let reserve = r.u64()?;
            snap.tier_reserve = Some(crate::coinbase::TierReserve { reserve, ask_average: r.u64()? });
        }
        if version >= SNAPSHOT_ENCODING_VERSION_ANSWER {
            let n = r.u32()?;
            for _ in 0..n {
                let txid = r.key()?;
                let root = r.key()?;
                match snap.trace_audits.get_mut(&txid) {
                    Some(a) if a.answer_root.is_none() => a.answer_root = Some(root),
                    _ => return Err("malformed answer section".into()),
                }
            }
            let m = r.u32()?;
            if n == 0 && m == 0 && version == SNAPSHOT_ENCODING_VERSION_ANSWER {
                return Err("empty answer section".into());
            }
            for _ in 0..m {
                let rh = r.key()?;
                let key = r.hash()?;
                let root = r.key()?;
                match snap.early_traces.get_mut(&(rh, key)) {
                    Some(t) if t.answer_root.is_none() => t.answer_root = Some(root),
                    _ => return Err("malformed answer section".into()),
                }
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_PARTS {
            let n = r.u32()?;
            if n == 0 && version < SNAPSHOT_ENCODING_VERSION_SERVICE_DRAW {
                return Err("empty trace parts section".into());
            }
            for _ in 0..n {
                let txid = r.key()?;
                let parts = r.u8()?;
                let sel = if version >= SNAPSHOT_ENCODING_VERSION_SEL_PARTS { r.u8()? } else { 0 };
                match snap.trace_audits.get_mut(&txid) {
                    Some(a)
                        if a.seed.is_some()
                            && a.trace_parts == 0
                            && a.sel_parts == 0
                            && (parts != 0 || sel != 0)
                            && parts < TRACE_PARTS_ALL
                            && (parts == 0 || a.pieces & PIECE_TRACE == 0)
                            && sel < SEL_PARTS_ALL
                            && (sel == 0 || a.pieces & PIECE_SEL == 0) =>
                    {
                        a.trace_parts = parts;
                        a.sel_parts = sel;
                    }
                    _ => return Err("malformed trace parts section".into()),
                }
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_SERVICE_DRAW {
            let n = r.u32()?;
            if n == 0 && version == SNAPSHOT_ENCODING_VERSION_SERVICE_DRAW {
                return Err("empty service draw section".into());
            }
            for _ in 0..n {
                let rh = r.key()?;
                let checked = match r.u8()? {
                    0 => false,
                    1 => true,
                    _ => return Err("malformed service draw section".into()),
                };
                let round = r.u8()?;
                let drawn = r.hashes()?;
                let ok = round <= SERVICE_DRAW_ROUNDS && (checked || round == 0) && (round > 0 || drawn.is_empty()) && drawn.is_sorted_by(|a, b| a < b);
                match snap.pending.get_mut(&rh) {
                    Some(p) if ok && p.service_draw.is_none() => p.service_draw = Some(ServiceDraw { checked, round, drawn }),
                    _ => return Err("malformed service draw section".into()),
                }
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_PROMPT_PARTS {
            let n_split = r.u32()?;
            for _ in 0..n_split {
                let rh = r.key()?;
                let k = r.u8()? as usize;
                let mut parts = PromptParts::new(Vec::with_capacity(k));
                for _ in 0..k {
                    parts.hashes.push(r.key()?);
                    parts.blocks.push(match r.u8()? {
                        0 => None,
                        1 => Some(r.hash()?),
                        _ => return Err("malformed prompt parts section".into()),
                    });
                }
                parts.complete_daa = r.u64()?;
                let ok = k > 0 && parts.is_complete() == (parts.complete_daa != 0);
                match snap.pending.get_mut(&rh) {
                    Some(p) if ok && p.parts.is_none() => p.parts = Some(parts),
                    _ => return Err("malformed prompt parts section".into()),
                }
            }
            let n_sized = r.u32()?;
            if n_split == 0 && n_sized == 0 && version == SNAPSHOT_ENCODING_VERSION_PROMPT_PARTS {
                return Err("empty prompt parts section".into());
            }
            for _ in 0..n_sized {
                let rh = r.key()?;
                let tokens = r.u32()?;
                match snap.pending.get_mut(&rh) {
                    Some(p) if tokens > 0 && p.prompt_tokens == 0 => p.prompt_tokens = tokens,
                    _ => return Err("malformed prompt size section".into()),
                }
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_KRX_RATES {
            let n = r.u8()? as usize;
            if version < SNAPSHOT_ENCODING_VERSION_KEYS || n != 0xff {
                let mut hours = Vec::with_capacity(n);
                for _ in 0..n {
                    hours.push((r.u64()?, r.u64()?));
                }
                snap.krx_rates = Some(crate::krx_rate::KrxRates::from_hours(hours).ok_or("malformed KRX rate section")?);
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_KEYS {
            let n = r.u32()?;
            if n == 0 && version == SNAPSHOT_ENCODING_VERSION_KEYS {
                return Err("empty request key section".into());
            }
            for _ in 0..n {
                let rh = r.key()?;
                let commitment: KeyCommitmentBytes = r.take(66)?.try_into().unwrap();
                let round = r.u8()?;
                let flag = |r: &mut Reader| match r.u8()? {
                    0 => Ok(false),
                    1 => Ok(true),
                    _ => Err(String::from("malformed request key section")),
                };
                let block = if flag(&mut r)? { Some(r.hash()?) } else { None };
                let awaited = if flag(&mut r)? {
                    let since = r.u64()?;
                    let k = r.u32()? as usize;
                    if k == 0 || k > KEY_RELEASE_MAX_ESCROWS {
                        return Err("malformed request key section".into());
                    }
                    let miners = (0..k).map(|_| Ok((r.hash()?, r.hash()?))).collect::<Result<Vec<_>, String>>()?;
                    Some((since, miners))
                } else {
                    None
                };
                let ok = round <= SERVICE_DRAW_ROUNDS
                    && (round > 0 || (block.is_none() && awaited.is_none()))
                    && awaited.as_ref().is_none_or(|(_, miners)| miners.is_sorted_by(|a, b| a < b));
                match snap.pending.get_mut(&rh) {
                    Some(p) if ok && p.key.is_none() => p.key = Some(RequestKey { commitment, round, awaited, block }),
                    _ => return Err("malformed request key section".into()),
                }
            }
        }
        if version >= SNAPSHOT_ENCODING_VERSION_GRIDS {
            let mut rest = &bytes[r.pos..];
            let grids = crate::reward_grid::RewardGrids::read(&mut rest).ok_or("malformed reward grid section")?;
            let len = rest.split_off(..4).ok_or("malformed model section")?;
            let len = u32::from_le_bytes(len.try_into().unwrap()) as usize;
            let models = rest.split_off(..len).ok_or("malformed model section")?;
            if len > 0 {
                snap.models = Some(crate::model_schedule::ModelSchedule::intern(models).ok_or("malformed model section")?);
            }
            if snap.models.map_or(keryx_hashes::ZERO_HASH, |m| m.hash()) != grids.models {
                return Err("published models do not match the reward grids".into());
            }
            snap.reward_grids = Some(grids);
            r.pos = bytes.len() - rest.len();
        }
        if r.pos != bytes.len() {
            return Err("trailing bytes".into());
        }
        if snap.to_bytes() != bytes {
            return Err("non-canonical snapshot".into());
        }
        Ok(snap)
    }

    /// Domain-separated digest of the canonical bytes.
    pub fn hash(&self) -> Hash {
        Self::hash_of_bytes(&self.to_bytes())
    }

    /// [`Self::hash`] over bytes already encoded.
    pub fn hash_of_bytes(bytes: &[u8]) -> Hash {
        let mut hasher = blake2b_simd::Params::new().hash_length(32).personal(b"KeryxLedgerSnap").to_state();
        hasher.update(bytes);
        Hash::from_bytes(hasher.finalize().as_bytes().try_into().unwrap())
    }
}

/// Header service-state commitment past `service_ledger_activation`: the sealed rows and the
/// ledger snapshot, both at the header's pruning point.
pub fn service_commitment_v2(rows: Hash, ledger: Hash) -> Hash {
    let mut hasher = blake2b_simd::Params::new().hash_length(32).personal(b"KeryxSvcCommit").to_state();
    hasher.update(&rows.as_bytes());
    hasher.update(&ledger.as_bytes());
    Hash::from_bytes(hasher.finalize().as_bytes().try_into().unwrap())
}

/// Header service-state commitment past `production_index_activation`: sealed rows, ledger
/// snapshot and production-index snapshot, all at the header's pruning point.
pub fn service_commitment_v3(rows: Hash, ledger: Hash, production: Hash) -> Hash {
    let mut hasher = blake2b_simd::Params::new().hash_length(32).personal(b"KeryxSvcCommit3").to_state();
    hasher.update(&rows.as_bytes());
    hasher.update(&ledger.as_bytes());
    hasher.update(&production.as_bytes());
    Hash::from_bytes(hasher.finalize().as_bytes().try_into().unwrap())
}

/// Header service-state commitment past `exact_verification_activation`: v3 with the production
/// snapshot hashed in its window-relative form (`ProductionIndexSnapshot::relative_hash`).
pub fn service_commitment_v4(rows: Hash, ledger: Hash, production: Hash) -> Hash {
    let mut hasher = blake2b_simd::Params::new().hash_length(32).personal(b"KeryxSvcCommit4").to_state();
    hasher.update(&rows.as_bytes());
    hasher.update(&ledger.as_bytes());
    hasher.update(&production.as_bytes());
    Hash::from_bytes(hasher.finalize().as_bytes().try_into().unwrap())
}

const PRODUCTION_SNAPSHOT_ENCODING_V1: u8 = 1;
const PRODUCTION_SNAPSHOT_ENCODING_V2: u8 = 2;

/// Canonical snapshot of the ratio-reward production index at a pruning sample: per-SPK cumulative
/// production at the window bottom (`floors`), the sparse prefix entries inside the window, both
/// sorted by canonical SPK bytes, and the daa score of every chain index in the window.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProductionIndexSnapshot {
    /// Chain index of the window bottom the floors are cumulative at.
    pub bottom_index: u64,
    /// Chain index of the sample block the snapshot is taken at.
    pub sample_index: u64,
    /// `(spk, cumulative_at(spk, bottom_index))`, sorted by (version, script).
    pub floors: Vec<(ScriptPublicKey, u64)>,
    /// `(spk, entries)` with entries `(chain_index, cumulative)` strictly increasing in
    /// `(bottom_index, sample_index]`; groups sorted by (version, script).
    pub entries: Vec<(ScriptPublicKey, Vec<(u64, u64)>)>,
    /// daa score of chain indices `bottom_index..=sample_index`, strictly increasing; empty on a
    /// v1 snapshot.
    pub window_daa: Vec<u64>,
}

impl ProductionIndexSnapshot {
    /// Whether the snapshot carries the window daa table.
    pub fn has_window_table(&self) -> bool {
        !self.window_daa.is_empty()
    }

    /// The snapshot re-based to its window: chain indices from `bottom_index`, cumulative values
    /// from each SPK's floor. Identical on every node holding the same window production, whatever
    /// its own chain numbering and index baseline.
    pub fn relative(&self) -> Self {
        let floor_of = |spk: &ScriptPublicKey| self.floors.iter().find(|(s, _)| s == spk).map(|(_, v)| *v).unwrap_or(0);
        Self {
            bottom_index: 0,
            sample_index: self.sample_index.saturating_sub(self.bottom_index),
            floors: self.floors.iter().map(|(spk, _)| (spk.clone(), 0)).collect(),
            entries: self
                .entries
                .iter()
                .map(|(spk, e)| {
                    let floor = floor_of(spk);
                    (spk.clone(), e.iter().map(|(i, c)| (i.saturating_sub(self.bottom_index), c.saturating_sub(floor))).collect())
                })
                .collect(),
            window_daa: self.window_daa.clone(),
        }
    }

    /// Hash of the re-based snapshot's canonical encoding.
    pub fn relative_hash(&self) -> Hash {
        Self::hash_of_bytes(&self.relative().to_bytes())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(if self.window_daa.is_empty() { PRODUCTION_SNAPSHOT_ENCODING_V1 } else { PRODUCTION_SNAPSHOT_ENCODING_V2 });
        out.extend_from_slice(&self.bottom_index.to_le_bytes());
        out.extend_from_slice(&self.sample_index.to_le_bytes());
        out.extend_from_slice(&(self.floors.len() as u32).to_le_bytes());
        for (spk, cum) in self.floors.iter() {
            put_spk(&mut out, spk);
            out.extend_from_slice(&cum.to_le_bytes());
        }
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for (spk, points) in self.entries.iter() {
            put_spk(&mut out, spk);
            out.extend_from_slice(&(points.len() as u32).to_le_bytes());
            for (index, cum) in points.iter() {
                out.extend_from_slice(&index.to_le_bytes());
                out.extend_from_slice(&cum.to_le_bytes());
            }
        }
        if let Some((first, rest)) = self.window_daa.split_first() {
            out.extend_from_slice(&(self.window_daa.len() as u32).to_le_bytes());
            out.extend_from_slice(&first.to_le_bytes());
            let mut prev = *first;
            for daa in rest {
                put_uvarint(&mut out, daa - prev);
                prev = *daa;
            }
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader { bytes, pos: 0 };
        let version = r.u8()?;
        if version != PRODUCTION_SNAPSHOT_ENCODING_V1 && version != PRODUCTION_SNAPSHOT_ENCODING_V2 {
            return Err("unknown production snapshot version".into());
        }
        let mut snap = Self { bottom_index: r.u64()?, sample_index: r.u64()?, ..Default::default() };
        if snap.sample_index < snap.bottom_index {
            return Err("malformed production window".into());
        }
        let n = r.u32()?;
        for _ in 0..n {
            let spk = read_spk(&mut r)?;
            let cum = r.u64()?;
            if snap.floors.last().is_some_and(|(prev, _)| spk_key(prev) >= spk_key(&spk)) {
                return Err("unsorted floors".into());
            }
            snap.floors.push((spk, cum));
        }
        let m = r.u32()?;
        for _ in 0..m {
            let spk = read_spk(&mut r)?;
            if snap.entries.last().is_some_and(|(prev, _)| spk_key(prev) >= spk_key(&spk)) {
                return Err("unsorted entries".into());
            }
            let k = r.u32()?;
            let mut points = Vec::with_capacity(k as usize);
            let mut prev = None;
            for _ in 0..k {
                let index = r.u64()?;
                let cum = r.u64()?;
                if index <= snap.bottom_index || index > snap.sample_index || prev.is_some_and(|p| index <= p) {
                    return Err("malformed production entries".into());
                }
                prev = Some(index);
                points.push((index, cum));
            }
            snap.entries.push((spk, points));
        }
        if version == PRODUCTION_SNAPSHOT_ENCODING_V2 {
            let n = r.u32()? as u64;
            if n == 0 || n != snap.sample_index - snap.bottom_index + 1 {
                return Err("malformed production window table".into());
            }
            let mut daa = r.u64()?;
            snap.window_daa.reserve(n as usize);
            snap.window_daa.push(daa);
            for _ in 1..n {
                let delta = read_uvarint(&mut r)?;
                if delta == 0 {
                    return Err("non-increasing production window table".into());
                }
                daa = daa.checked_add(delta).ok_or("production window table overflow")?;
                snap.window_daa.push(daa);
            }
        }
        if r.pos != bytes.len() {
            return Err("trailing bytes".into());
        }
        if snap.to_bytes() != bytes {
            return Err("non-canonical production snapshot".into());
        }
        Ok(snap)
    }

    /// daa score of chain index `index`, when the window table covers it.
    pub fn window_daa_at(&self, index: u64) -> Option<u64> {
        if index < self.bottom_index {
            return None;
        }
        self.window_daa.get((index - self.bottom_index) as usize).copied()
    }

    /// Domain-separated digest of the canonical bytes.
    pub fn hash(&self) -> Hash {
        Self::hash_of_bytes(&self.to_bytes())
    }

    /// [`Self::hash`] over bytes already encoded.
    pub fn hash_of_bytes(bytes: &[u8]) -> Hash {
        let mut hasher = blake2b_simd::Params::new().hash_length(32).personal(b"KeryxProdSnap").to_state();
        hasher.update(bytes);
        Hash::from_bytes(hasher.finalize().as_bytes().try_into().unwrap())
    }
}

fn spk_key(spk: &ScriptPublicKey) -> (u16, &[u8]) {
    (spk.version(), spk.script())
}

fn put_spk(out: &mut Vec<u8>, spk: &ScriptPublicKey) {
    out.extend_from_slice(&spk.version().to_le_bytes());
    out.extend_from_slice(&(spk.script().len() as u16).to_le_bytes());
    out.extend_from_slice(spk.script());
}

fn read_spk(r: &mut Reader<'_>) -> Result<ScriptPublicKey, String> {
    let version = r.u16()?;
    let len = r.u16()? as usize;
    let script = r.take(len)?;
    Ok(ScriptPublicKey::from_vec(version, script.to_vec()))
}

impl ServiceLedger {
    /// The effective state as a canonical snapshot: strike and sighting baselines folded into
    /// their deltas, vault claims in chain order.
    pub fn snapshot(&self) -> ServiceLedgerSnapshot {
        let mut strikes = self.base.as_ref().clone();
        for (m, e) in self.strikes.iter() {
            strikes.insert(*m, *e);
        }
        let mut first_seen = self.first_seen_base.as_ref().clone();
        for (m, d) in self.first_seen.iter() {
            first_seen.insert(*m, *d);
        }
        ServiceLedgerSnapshot {
            vault: self.vault.iter().map(|(m, c)| (*m, c.iter().copied().collect())).collect(),
            pending: self.pending.clone(),
            early_responses: self.early_responses.clone(),
            strikes,
            first_seen,
            audited: self.audited.clone(),
            producer_spk: self.producer_spk.clone(),
            recent_producers: Vec::new(),
            trace_audits: self.trace_audits.clone(),
            early_shapes: self.early_shapes.clone(),
            early_traces: self.early_traces.clone(),
            trace_roots: self.trace_roots.clone(),
            held_draws: self.held_draws.clone(),
            tier_reserve: None,
            krx_rates: None,
            reward_grids: None,
            models: None,
        }
    }

    /// Replaces the folded state with `snap`; configuration (activation daas) is kept.
    pub fn restore_snapshot(&mut self, snap: &ServiceLedgerSnapshot) {
        self.vault = snap.vault.iter().map(|(m, c)| (*m, c.iter().copied().collect())).collect();
        self.pending = snap.pending.clone();
        self.early_responses = snap.early_responses.clone();
        self.strikes = snap.strikes.clone();
        self.base = std::sync::Arc::new(Default::default());
        self.first_seen = snap.first_seen.clone();
        self.first_seen_base = std::sync::Arc::new(Default::default());
        self.audited = snap.audited.clone();
        self.producer_spk = snap.producer_spk.clone();
        self.trace_audits = snap.trace_audits.clone();
        self.early_shapes = snap.early_shapes.clone();
        self.early_traces = snap.early_traces.clone();
        self.trace_roots = snap.trace_roots.clone();
        self.held_draws = snap.held_draws.clone();
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn snapshot_carries_the_reward_grids_only_when_set() {
        use super::{SNAPSHOT_ENCODING_VERSION_GRIDS, SNAPSHOT_ENCODING_VERSION_KRX_RATES, ServiceLedgerSnapshot};
        use crate::reward_grid::{HOLDER_GRID_INITIAL, Publication, RewardGridParams, RewardGrids, TIER_GRID_INITIAL};
        let params = RewardGridParams { key: Default::default(), tier_notice: 10, holder_notice: 20, model_notice: 0, model_lock: 0 };
        let priced = ServiceLedgerSnapshot { tier_reserve: Some(Default::default()), krx_rates: Some(Default::default()), ..super::ServiceLedger::default().snapshot() };
        assert_eq!(priced.to_bytes()[0], SNAPSHOT_ENCODING_VERSION_KRX_RATES);
        let mut grids = RewardGrids::default();
        let mut hashes = std::collections::HashSet::from([priced.hash()]);
        let model = crate::model_schedule::h19_model(5).unwrap();
        let models = crate::model_schedule::ModelSchedule::record(None, 5, &params, &model).unwrap();
        let mut with_models = RewardGrids::default();
        with_models.models = models.hash();
        let committed = ServiceLedgerSnapshot {
            reward_grids: Some(with_models),
            models: Some(models),
            ..priced.clone()
        };
        let back = ServiceLedgerSnapshot::from_bytes(&committed.to_bytes()).unwrap();
        assert_eq!((back.models, back.hash()), (Some(models), committed.hash()));
        for broken in [ServiceLedgerSnapshot { models: None, ..committed.clone() }, ServiceLedgerSnapshot { reward_grids: Some(Default::default()), ..committed }] {
            assert!(ServiceLedgerSnapshot::from_bytes(&broken.to_bytes()).is_err());
        }
        for step in 0..4u64 {
            for base in [priced.clone(), ServiceLedgerSnapshot { krx_rates: None, ..priced.clone() }] {
                let snap = ServiceLedgerSnapshot { reward_grids: Some(grids), ..base };
                let bytes = snap.to_bytes();
                assert_eq!(bytes[0], SNAPSHOT_ENCODING_VERSION_GRIDS);
                assert_eq!(ServiceLedgerSnapshot::from_bytes(&bytes).unwrap(), snap);
                assert!(ServiceLedgerSnapshot::from_bytes(&bytes[..bytes.len() - 1]).is_err());
                assert!(ServiceLedgerSnapshot::from_bytes(&[&bytes[..], &[0]].concat()).is_err());
                assert!(hashes.insert(snap.hash()));
            }
            grids.record(step * 30, &params, if step % 2 == 0 { Publication::Tiers(TIER_GRID_INITIAL) } else { Publication::Holder(HOLDER_GRID_INITIAL) });
        }
    }

    #[test]
    fn snapshot_carries_the_krx_rates_only_when_set() {
        use super::{SNAPSHOT_ENCODING_VERSION, SNAPSHOT_ENCODING_VERSION_KRX_RATES, ServiceLedgerSnapshot};
        let empty = super::ServiceLedger::default().snapshot();
        let reserved = ServiceLedgerSnapshot { tier_reserve: Some(Default::default()), ..empty.clone() };
        assert_eq!(empty.to_bytes()[0], SNAPSHOT_ENCODING_VERSION);
        let mut rates = crate::krx_rate::KrxRates::default();
        let none = ServiceLedgerSnapshot { krx_rates: Some(rates.clone()), ..reserved.clone() };
        for hour in 1..60u64 {
            rates.record(hour * crate::krx_rate::RATE_HOUR_DAA, 3_800_000 + hour);
        }
        let some = ServiceLedgerSnapshot { krx_rates: Some(rates.clone()), ..reserved.clone() };
        rates.record(60 * crate::krx_rate::RATE_HOUR_DAA, 1_000_000);
        let other = ServiceLedgerSnapshot { krx_rates: Some(rates), ..reserved.clone() };
        for snap in [&none, &some, &other] {
            let bytes = snap.to_bytes();
            assert_eq!(bytes[0], SNAPSHOT_ENCODING_VERSION_KRX_RATES);
            assert_eq!(&ServiceLedgerSnapshot::from_bytes(&bytes).unwrap(), snap);
            assert!(ServiceLedgerSnapshot::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        }
        let hashes: std::collections::HashSet<_> = [&reserved, &none, &some, &other].map(|s| s.hash()).into();
        assert_eq!(hashes.len(), 4);
        // A rate out of bounds is refused.
        let mut bytes = some.to_bytes();
        let at = bytes.len() - 8;
        bytes[at..].copy_from_slice(&0u64.to_le_bytes());
        assert!(ServiceLedgerSnapshot::from_bytes(&bytes).is_err());
    }

    #[test]
    fn snapshot_carries_the_tier_reserve_only_when_set() {
        let empty = super::ServiceLedger::default().snapshot();
        let bytes = empty.to_bytes();
        assert_eq!(bytes[0], super::SNAPSHOT_ENCODING_VERSION, "no reserve keeps the historical encoding");
        let reserved = super::ServiceLedgerSnapshot {
            tier_reserve: Some(crate::coinbase::TierReserve { reserve: 9_000_000_000_000, ask_average: 5 }),
            ..empty.clone()
        };
        let rbytes = reserved.to_bytes();
        assert_eq!(rbytes[0], super::SNAPSHOT_ENCODING_VERSION_RESERVE);
        assert_eq!(super::ServiceLedgerSnapshot::from_bytes(&rbytes).unwrap(), reserved);
        assert_ne!(super::ServiceLedgerSnapshot::hash_of_bytes(&rbytes), super::ServiceLedgerSnapshot::hash_of_bytes(&bytes));
        assert_eq!(super::ServiceLedgerSnapshot::from_bytes(&bytes).unwrap().tier_reserve, None);
        // A v13 snapshot with an empty chain section stays rejected.
        let mut v13 = rbytes[..rbytes.len() - 16].to_vec();
        v13[0] = super::SNAPSHOT_ENCODING_VERSION_CHAIN;
        assert!(super::ServiceLedgerSnapshot::from_bytes(&v13).is_err());
    }

    #[test]
    fn snapshot_encodes_private_recipients_in_a_versioned_trailer() {
        use crate::collateral::{ServiceLedger, ServiceLedgerSnapshot};
        use keryx_hashes::Hash;
        let b = Hash::from_u64_word(2);
        let public = [1u8; 32];
        let private = [2u8; 32];
        let mut ledger = ServiceLedger::default();
        ledger.set_window_v2_activation(0);
        ledger.set_reward_routing_activation(0);
        ledger.on_chain_block_with_recipients(
            100,
            &[(public, 0, 1), (private, 0, 1)],
            &[],
            &[(private, [7u8; 36], vec![b])],
            &[],
            &[],
            &[],
            |_| true,
            |_| vec![(b, b)],
        );
        let snap = ledger.snapshot();
        let bytes = snap.to_bytes();
        assert_eq!(bytes[0], 2);
        let parsed = ServiceLedgerSnapshot::from_bytes(&bytes).unwrap();
        assert_eq!(parsed, snap);
        let mut restored = ServiceLedger::default();
        restored.restore_snapshot(&parsed);
        assert_eq!(restored.private_recipients(&private), Some(&[b][..]));
        assert_eq!(restored.private_recipients(&public), None);
        assert_eq!(restored.pending.get(&private).unwrap().cohort_seed, [7u8; 36]);

        // Without private requests the encoding is the historical one, byte for byte.
        let mut plain = ServiceLedger::default();
        plain.set_window_v2_activation(0);
        plain.set_reward_routing_activation(0);
        plain.on_chain_block_with_recipients(100, &[(public, 0, 1)], &[], &[], &[], &[], &[], |_| true, |_| vec![(b, b)]);
        let plain_bytes = plain.snapshot().to_bytes();
        assert_eq!(plain_bytes[0], 1);
        assert!(ServiceLedgerSnapshot::from_bytes(&plain_bytes).is_ok());

        // A version-2 header without a trailer, or a trailer naming an unknown request, is rejected.
        let mut bad = plain_bytes.clone();
        bad[0] = 2;
        assert!(ServiceLedgerSnapshot::from_bytes(&bad).is_err());
        let mut bad = bytes.clone();
        let at = bytes.len() - 32 - 4 - 36 - 32; // the request hash of the single trailer entry
        bad[at] ^= 0xFF;
        assert!(ServiceLedgerSnapshot::from_bytes(&bad).is_err());
        // A version-1 header on bytes that carry a trailer is trailing data.
        let mut bad = bytes.clone();
        bad[0] = 1;
        assert!(ServiceLedgerSnapshot::from_bytes(&bad).is_err());
    }

    #[test]
    fn persisted_baselines_replace_the_restored_strike_state() {
        use crate::collateral::{ServiceLedger, ServiceLedgerSnapshot, StrikeEntry};
        use keryx_hashes::Hash;
        let m = Hash::from_u64_word(1);
        let n = Hash::from_u64_word(2);
        let mut snap = ServiceLedgerSnapshot::default();
        snap.strikes.insert(m, StrikeEntry { count: 2, last_daa: 5 });
        let mut ledger = ServiceLedger::default();
        ledger.restore_snapshot(&snap);
        assert_eq!(ledger.consecutive_misses(&m), 2);

        let base = [(m, StrikeEntry { count: 3, last_daa: 9 }), (n, StrikeEntry { count: 1, last_daa: 2 })].into_iter().collect();
        ledger.set_persisted_baselines(std::sync::Arc::new(base), std::sync::Arc::new(Default::default()));
        assert_eq!(ledger.consecutive_misses(&m), 3, "the persisted record wins over the older snapshot delta");
        assert_eq!(ledger.consecutive_misses(&n), 1);
    }

    #[test]
    fn relative_hash_is_independent_of_chain_numbering_and_floors() {
        use crate::collateral::{service_commitment_v3, service_commitment_v4, ProductionIndexSnapshot};
        use crate::tx::ScriptPublicKey;
        use keryx_hashes::Hash;
        let spk = ScriptPublicKey::from_vec(0, vec![0x20; 34]);
        let window_daa: Vec<u64> = (0..=150u64).map(|i| 1_000 + i * 5).collect();
        let a = ProductionIndexSnapshot {
            bottom_index: 100,
            sample_index: 250,
            floors: vec![(spk.clone(), 7)],
            entries: vec![(spk.clone(), vec![(101, 9), (240, 12)])],
            window_daa: window_daa.clone(),
        };
        let b = ProductionIndexSnapshot {
            bottom_index: 5_100,
            sample_index: 5_250,
            floors: vec![(spk.clone(), 1_007)],
            entries: vec![(spk.clone(), vec![(5_101, 1_009), (5_240, 1_012)])],
            window_daa,
        };
        assert_ne!(ProductionIndexSnapshot::hash_of_bytes(&a.to_bytes()), ProductionIndexSnapshot::hash_of_bytes(&b.to_bytes()));
        assert_eq!(a.relative_hash(), b.relative_hash(), "same window production, same relative hash");
        let c = ProductionIndexSnapshot { entries: vec![(spk.clone(), vec![(101, 9), (240, 13)])], ..a.clone() };
        assert_ne!(a.relative_hash(), c.relative_hash(), "a different production changes the relative hash");
        let (rows, ledger) = (Hash::from_u64_word(1), Hash::from_u64_word(2));
        assert_ne!(service_commitment_v3(rows, ledger, a.relative_hash()), service_commitment_v4(rows, ledger, a.relative_hash()));
    }

    #[test]
    fn production_snapshot_roundtrip_is_canonical() {
        use crate::collateral::ProductionIndexSnapshot;
        use crate::tx::ScriptPublicKey;
        let spk_a = ScriptPublicKey::from_vec(0, vec![0x20; 34]);
        let spk_b = ScriptPublicKey::from_vec(0, vec![0x21; 34]);
        let snap = ProductionIndexSnapshot {
            bottom_index: 100,
            sample_index: 250,
            floors: vec![(spk_a.clone(), 7), (spk_b.clone(), 0)],
            entries: vec![(spk_a.clone(), vec![(101, 9), (240, 12)]), (spk_b.clone(), vec![(250, 3)])],
            window_daa: vec![],
        };
        let bytes = snap.to_bytes();
        assert_eq!(bytes[0], 1, "a snapshot without the table keeps the legacy encoding and hash");
        let decoded = ProductionIndexSnapshot::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, snap);
        assert_eq!(ProductionIndexSnapshot::hash_of_bytes(&bytes), snap.hash());

        // With the window daa table: v2 encoding, a different hash, exact round trip.
        let tabled = ProductionIndexSnapshot { window_daa: (0..=150u64).map(|i| 1_000 + i * 5).collect(), ..snap.clone() };
        let tbytes = tabled.to_bytes();
        assert_eq!(tbytes[0], 2);
        assert_ne!(ProductionIndexSnapshot::hash_of_bytes(&tbytes), snap.hash());
        assert_eq!(ProductionIndexSnapshot::from_bytes(&tbytes).unwrap(), tabled);
        assert_eq!(tabled.window_daa_at(100), Some(1_000));
        assert_eq!(tabled.window_daa_at(250), Some(1_750));
        assert_eq!(tabled.window_daa_at(99), None);
        assert_eq!(tabled.window_daa_at(251), None);
        // Large deltas exercise multi-byte varints.
        let wide = ProductionIndexSnapshot { window_daa: (0..=150u64).map(|i| (1 << 40) | (i * 300)).collect(), ..snap.clone() };
        assert_eq!(ProductionIndexSnapshot::from_bytes(&wide.to_bytes()).unwrap(), wide);

        // A table that does not cover exactly [bottom, sample] is rejected.
        let short = ProductionIndexSnapshot { window_daa: vec![1, 2, 3], ..snap.clone() };
        assert!(ProductionIndexSnapshot::from_bytes(&short.to_bytes()).is_err());
        // A non-increasing table is rejected.
        let mut flat = tabled.clone();
        flat.window_daa[10] = flat.window_daa[9];
        assert!(ProductionIndexSnapshot::from_bytes(&flat.to_bytes()).is_err());

        // An empty snapshot is valid and hashes deterministically (the genesis commitment).
        let empty = ProductionIndexSnapshot::default();
        assert_eq!(ProductionIndexSnapshot::from_bytes(&empty.to_bytes()).unwrap(), empty);

        // Unsorted groups are rejected (order malleability would fork the commitment).
        let unsorted = ProductionIndexSnapshot {
            bottom_index: 100,
            sample_index: 250,
            floors: vec![(spk_b.clone(), 0), (spk_a.clone(), 7)],
            entries: vec![],
            window_daa: vec![],
        };
        assert!(ProductionIndexSnapshot::from_bytes(&unsorted.to_bytes()).is_err());

        // An entry outside (bottom, sample] is rejected.
        let out_of_window = ProductionIndexSnapshot {
            bottom_index: 100,
            sample_index: 250,
            floors: vec![],
            entries: vec![(spk_a, vec![(100, 5)])],
            window_daa: vec![],
        };
        assert!(ProductionIndexSnapshot::from_bytes(&out_of_window.to_bytes()).is_err());

        // Trailing garbage is rejected.
        let mut padded = bytes.clone();
        padded.push(0);
        assert!(ProductionIndexSnapshot::from_bytes(&padded).is_err());
    }
    use super::{
        eligible_pairs, is_valid_escrow_pubkey, private_cohort_rank, private_cohort_tolerance, private_target_cohort,
        sealable_private_cohort, service_window_daa, service_window_daa_at,
        strike_key, strike_penalty, strike_penalty_at, update_strikes, FoldOutcome, PRIVATE_COHORT_TARGET, ServiceLedger, ServiceMiss, ServicePenalty,
        ServiceReward,
        StrikeEntry, AI_REQUEST_MAX_TOKENS_CAP, SERVICE_EARLY_RESPONSE_HORIZON_DAA, SERVICE_LEDGER_HORIZON_DAA,
        SERVICE_STRIKE_INTERVAL_DAA, STRIKE_1_BURN_CLAIMS,
    };
    use keryx_hashes::Hash;

    // Identity == escrow key in most tests; the delegation mapping itself is covered by
    // `response_credits_the_delegating_identity`.
    #[test]
    fn requests_of_a_replaced_tier_are_dropped_at_the_gate_without_strikes() {
        let mut ledger = ServiceLedger::default();
        ledger.set_h18_activation(200);
        let a = Hash::from_bytes([1u8; 32]);
        let (r0, r2) = ([0x10u8; 32], [0x12u8; 32]);
        ledger.on_chain_block(100, &[(r0, 0, 64), (r2, 2, 64)], &[], &[], |_| true, cohort_of(&[a]));
        ledger.on_chain_block(101, &[], &[], &[], |_| true, cohort_of(&[a]));
        assert_eq!(ledger.pending_len(), 2);
        assert!(ledger.pending.values().all(|r| r.audit.is_some()));
        let out = ledger.on_chain_block(201, &[], &[], &[], |_| true, cohort_of(&[a]));
        assert!(out.misses.is_empty());
        assert_eq!(ledger.pending_len(), 0);

        let mut ledger = ServiceLedger::default();
        ledger.set_h18_activation(200);
        ledger.on_chain_block(201, &[(r0, 0, 64)], &[], &[], |_| true, cohort_of(&[a]));
        ledger.on_chain_block(202, &[], &[], &[], |_| true, cohort_of(&[a]));
        assert_eq!(ledger.pending_len(), 1);
    }

    fn cohort_of(set: &[Hash]) -> impl FnMut(u8) -> Vec<(Hash, Hash)> + '_ {
        move |_tier| set.iter().map(|m| (*m, *m)).collect()
    }

    #[test]
    fn service_window_scales_with_tokens_and_clamps_at_cap() {
        // base 30 s + per-token allowance by tier class
        assert_eq!(service_window_daa(0, 256), 300 + 512);
        assert_eq!(service_window_daa(2, 256), 300 + 512);
        assert_eq!(service_window_daa(3, 256), 300 + 768);
        assert_eq!(service_window_daa(4, 256), 300 + 1024);
        // a request cannot buy more window than the max_tokens cap allows, and the worst
        // possible window stays well inside the ledger horizon
        assert_eq!(service_window_daa(4, u32::MAX), 300 + AI_REQUEST_MAX_TOKENS_CAP as u64 * 4);
        assert!(service_window_daa(4, u32::MAX) < SERVICE_LEDGER_HORIZON_DAA);
    }

    #[test]
    fn only_cohort_member_responses_count() {
        let a = Hash::from_bytes([1u8; 32]);
        let b = Hash::from_bytes([9u8; 32]);
        let set = [a];
        let mut ledger = ServiceLedger::default();
        let w = service_window_daa(0, 256);

        let rh = [7u8; 32];
        assert!(ledger.on_chain_block(100, &[(rh, 0, 256)], &[], &[], |_| true, cohort_of(&set)).misses.is_empty());
        // a response in the audit-opening block is parked and credited when the audit arms
        assert!(ledger.on_chain_block(101, &[], &[(rh, Some(a))], &[], |_| true, cohort_of(&set)).misses.is_empty());
        // a v1 (unsigned) response and a non-member response never count
        assert!(ledger.on_chain_block(102, &[], &[(rh, None), (rh, Some(b))], &[], |_| true, cohort_of(&set)).misses.is_empty());
        assert_eq!(ledger.pending_len(), 1);
        // the member's signed response does; the audit closes clean at its window end
        assert!(ledger.on_chain_block(103, &[], &[(rh, Some(a))], &[], |_| true, cohort_of(&set)).misses.is_empty());
        assert!(ledger.on_chain_block(102 + w, &[], &[], &[], |_| true, cohort_of(&set)).misses.is_empty());
        assert_eq!(ledger.pending_len(), 0);
    }

    /// Private inference: a request sealed to named responders audits, credits and pays only
    /// those responders. A non-recipient's signed answer counts for nothing, nobody outside the
    /// recipient set is struck when the window closes, and the recipient wins the vault.
    #[test]
    fn private_cohort_tolerance_is_a_quarter_with_a_floor_of_three() {
        assert_eq!(private_cohort_tolerance(0), 3);
        assert_eq!(private_cohort_tolerance(12), 3);
        assert_eq!(private_cohort_tolerance(13), 4);
        assert_eq!(private_cohort_tolerance(17), 5);
        assert_eq!(private_cohort_tolerance(45), 12);
    }

    /// A private request must be sealed to the cohort it arms with: up to the tolerance of
    /// members may be missing (they entered after sealing) and are neither obligated nor struck;
    /// one more makes it unservable — nobody is obligated and the vault is never minted.
    #[test]
    fn private_request_leaving_out_more_than_the_tolerance_is_unservable() {
        let set: Vec<Hash> = (1u8..=16).map(|i| Hash::from_bytes([i; 32])).collect();
        let tol = private_cohort_tolerance(set.len());
        assert_eq!(tol, 4);
        let arm = |covered: usize| {
            let mut ledger = ServiceLedger::default();
            ledger.set_window_v2_activation(0);
            ledger.set_reward_routing_activation(0);
            let rh = [7u8; 32];
            let recipients = set[..covered].to_vec();
            ledger.on_chain_block_with_recipients(100, &[(rh, 0, 256)], &[(rh, 5_000)], &[(rh, [0u8; 36], recipients)], &[], &[], &[], |_| true, cohort_of(&set));
            ledger.on_chain_block_with_recipients(101, &[], &[], &[], &[], &[], &[], |_| true, cohort_of(&set));
            (ledger.audit_cohort(&rh), ledger.pending_len())
        };
        let (cohort, pending) = arm(set.len() - tol);
        assert_eq!(cohort, Some(set[..set.len() - tol].to_vec()));
        assert_eq!(pending, 1);
        let (cohort, pending) = arm(set.len() - tol - 1);
        assert_eq!(cohort, None);
        assert_eq!(pending, 0);
    }

    #[test]
    fn private_target_cohort_keeps_everyone_up_to_the_cap_and_the_lowest_ranks_above() {
        let keys = |n: usize| -> Vec<Hash> { (0..n as u64).map(|i| Hash::from_u64_word(i + 1)).collect() };
        let seed = [3u8; 36];
        let full = keys(PRIVATE_COHORT_TARGET);
        assert_eq!(private_target_cohort(&seed, &full), full);

        let big = keys(150);
        let target = private_target_cohort(&seed, &big);
        assert_eq!(target.len(), PRIVATE_COHORT_TARGET);
        assert!(target.windows(2).all(|w| w[0] < w[1]));
        assert!(target.iter().all(|k| big.contains(k)));
        let worst_kept = target.iter().map(|k| private_cohort_rank(&seed, &k.as_bytes())).max().unwrap();
        assert!(big.iter().filter(|k| !target.contains(k)).all(|k| private_cohort_rank(&seed, &k.as_bytes()) > worst_kept));

        let mut shuffled = big.clone();
        shuffled.reverse();
        shuffled.push(big[0]);
        assert_eq!(private_target_cohort(&seed, &shuffled), target);
        assert_ne!(private_target_cohort(&[4u8; 36], &big), target);
    }

    #[test]
    fn sealable_cohort_drops_invalid_keys_within_the_tolerance() {
        let (valid, invalid): (Vec<Hash>, Vec<Hash>) =
            (1..2_000u64).map(Hash::from_u64_word).partition(|k| is_valid_escrow_pubkey(&k.as_bytes()));
        let seed = [3u8; 36];
        let cohort = |v: usize, i: usize| [&valid[..v], &invalid[..i]].concat();
        let sorted = |mut keys: Vec<Hash>| {
            keys.sort_unstable();
            keys
        };

        assert_eq!(sealable_private_cohort(&seed, &cohort(5, 0)), sorted(cohort(5, 0)));
        assert_eq!(sealable_private_cohort(&seed, &cohort(5, 3)), sorted(cohort(5, 0)));
        assert_eq!(sealable_private_cohort(&seed, &cohort(5, 4)), sorted(cohort(5, 4)));
        assert!(sealable_private_cohort(&seed, &cohort(0, 2)).is_empty());

        let big = cohort(PRIVATE_COHORT_TARGET + 40, 10);
        let client = private_target_cohort(&seed, &valid[..PRIVATE_COHORT_TARGET + 40]);
        let required = sealable_private_cohort(&seed, &big);
        assert!(required.iter().all(|k| is_valid_escrow_pubkey(&k.as_bytes()) && client.contains(k)));
    }

    /// Above the cap the coverage is measured against the target cohort: sealing to it is served,
    /// leaving out more than the tolerance of it is not, and a recipient the target dropped by
    /// churn stays obligated (it can read).
    #[test]
    fn private_request_above_the_cap_is_covered_against_its_target_cohort() {
        let seed = [9u8; 36];
        let set: Vec<Hash> = (0..150u64).map(|i| Hash::from_u64_word(i + 1)).collect();
        let target = private_target_cohort(&seed, &set);
        let tol = private_cohort_tolerance(target.len());
        assert_eq!(tol, 32);
        let arm = |recipients: Vec<Hash>, cohort: &[Hash]| {
            let mut ledger = ServiceLedger::default();
            ledger.set_window_v2_activation(0);
            ledger.set_reward_routing_activation(0);
            let rh = [7u8; 32];
            ledger.on_chain_block_with_recipients(100, &[(rh, 0, 256)], &[(rh, 5_000)], &[(rh, seed, recipients)], &[], &[], &[], |_| true, cohort_of(cohort));
            ledger.on_chain_block_with_recipients(101, &[], &[], &[], &[], &[], &[], |_| true, cohort_of(cohort));
            ledger.audit_cohort(&rh)
        };
        assert_eq!(arm(target.clone(), &set), Some(target.clone()));

        let short: Vec<Hash> = target[tol..].to_vec();
        assert_eq!(arm(short.clone(), &set), Some(short));
        let too_short: Vec<Hash> = target[tol + 1..].to_vec();
        assert_eq!(arm(too_short, &set), None);

        let outside: Vec<Hash> = set.iter().filter(|k| !target.contains(k)).copied().collect();
        assert_eq!(arm(outside, &set), None);

        let worst_kept = target.iter().map(|k| private_cohort_rank(&seed, &k.as_bytes())).max().unwrap();
        let evicted = *target.iter().find(|k| private_cohort_rank(&seed, &k.as_bytes()) == worst_kept).unwrap();
        let newcomer =
            (1000u64..).map(Hash::from_u64_word).find(|k| private_cohort_rank(&seed, &k.as_bytes()) < worst_kept).unwrap();
        let mut grown = set.clone();
        grown.push(newcomer);
        assert!(!private_target_cohort(&seed, &grown).contains(&evicted));
        let cohort = arm(target.clone(), &grown).unwrap();
        assert!(cohort.contains(&evicted));
        assert!(!cohort.contains(&newcomer));
    }

    #[test]
    fn private_request_restricts_the_cohort_to_its_recipients() {
        let a = Hash::from_bytes([1u8; 32]);
        let b = Hash::from_bytes([2u8; 32]);
        let c = Hash::from_bytes([3u8; 32]);
        let set = [a, b, c];
        let spk_b = crate::tx::ScriptPublicKey::from_vec(0, vec![0xBB; 34]);
        let mut ledger = ServiceLedger::default();
        ledger.set_window_v2_activation(0);
        ledger.set_reward_routing_activation(0);
        let w = service_window_daa_at(0, 256, true);

        let rh = [7u8; 32];
        let out = ledger.on_chain_block_with_recipients(
            100,
            &[(rh, 0, 256)],
            &[(rh, 5_000)],
            &[(rh, [0u8; 36], vec![b])],
            &[],
            &[],
            &[(b, spk_b.clone())],
            |_| true,
            cohort_of(&set),
        );
        assert!(out.misses.is_empty() && out.rewards.is_empty());
        assert_eq!(ledger.private_recipients(&rh), Some(&[b][..]));
        assert_eq!(ledger.audit_cohort(&rh), None);
        // Arms with the recipient alone.
        ledger.on_chain_block_with_recipients(101, &[], &[], &[], &[], &[], &[], |_| true, cohort_of(&set));
        assert_eq!(ledger.audit_cohort(&rh), Some(vec![b]));
        // A non-recipient's authenticated answer is ignored: no reward.
        let out = ledger.on_chain_block_with_recipients(102, &[], &[], &[], &[(rh, Some(a))], &[], &[], |_| true, cohort_of(&set));
        assert!(out.rewards.is_empty());
        // The recipient answers and wins the vault.
        let out = ledger.on_chain_block_with_recipients(103, &[], &[], &[], &[(rh, Some(b))], &[], &[], |_| true, cohort_of(&set));
        assert_eq!(out.rewards, vec![ServiceReward { request_hash: rh, winner: b, amount: 5_000, spk: Some(spk_b) }]);
        // Window close: nobody is struck for a request they could not read.
        let out = ledger.on_chain_block_with_recipients(102 + w, &[], &[], &[], &[], &[], &[], |_| true, cohort_of(&set));
        assert!(out.misses.is_empty());
        assert_eq!(ledger.pending_len(), 0);
        assert_eq!(ledger.private_recipients(&rh), None);
    }

    /// A silent named responder is struck like any silent cohort member; the rest of the tier
    /// is not.
    #[test]
    fn private_request_to_a_silent_recipient_strikes_only_that_recipient() {
        let a = Hash::from_bytes([1u8; 32]);
        let b = Hash::from_bytes([2u8; 32]);
        let set = [a, b];
        let mut ledger = ServiceLedger::default();
        ledger.set_window_v2_activation(0);
        ledger.set_reward_routing_activation(0);
        let w = service_window_daa_at(0, 256, true);
        let rh = [8u8; 32];
        ledger.on_chain_block_with_recipients(100, &[(rh, 0, 256)], &[], &[(rh, [0u8; 36], vec![b])], &[], &[], &[], |_| true, cohort_of(&set));
        ledger.on_chain_block_with_recipients(101, &[], &[], &[], &[], &[], &[], |_| true, cohort_of(&set));
        let out = ledger.on_chain_block_with_recipients(102 + w, &[], &[], &[], &[], &[], &[], |_| true, cohort_of(&set));
        assert_eq!(out.misses.iter().map(|m| m.miner).collect::<Vec<_>>(), vec![b]);
        assert_eq!(ledger.consecutive_misses(&b), 1);
        assert_eq!(ledger.consecutive_misses(&a), 0);
    }

    /// A private request whose recipients are all outside the eligible set is unservable: it is
    /// dropped at arming, exactly like a request for an empty tier, and strikes nobody.
    #[test]
    fn private_request_to_an_ineligible_recipient_is_unservable() {
        let a = Hash::from_bytes([1u8; 32]);
        let b = Hash::from_bytes([2u8; 32]);
        let set = [a];
        let mut ledger = ServiceLedger::default();
        ledger.set_window_v2_activation(0);
        ledger.set_reward_routing_activation(0);
        let rh = [9u8; 32];
        ledger.on_chain_block_with_recipients(100, &[(rh, 0, 256)], &[], &[(rh, [0u8; 36], vec![b])], &[], &[], &[], |_| true, cohort_of(&set));
        assert_eq!(ledger.pending_len(), 1);
        let out = ledger.on_chain_block_with_recipients(101, &[], &[], &[], &[], &[], &[], |_| true, cohort_of(&set));
        assert!(out.misses.is_empty());
        assert_eq!(ledger.pending_len(), 0);
        // An answer from the non-recipient afterwards is a stray response: nothing to credit.
        let out = ledger.on_chain_block_with_recipients(102, &[], &[], &[], &[(rh, Some(a))], &[], &[], |_| true, cohort_of(&set));
        assert!(out.rewards.is_empty());
    }

    /// An answer that lands before the audit arms is credited through the same recipient filter
    /// as a live one: a non-recipient's early answer earns nothing, a recipient's wins.
    #[test]
    fn early_private_answers_pass_the_recipient_filter() {
        let a = Hash::from_bytes([1u8; 32]);
        let b = Hash::from_bytes([2u8; 32]);
        let set = [a, b];
        let mut ledger = ServiceLedger::default();
        ledger.set_window_v2_activation(0);
        ledger.set_reward_routing_activation(0);
        let rh = [10u8; 32];
        // Both answer in the request's own block: only b's answer survives arming.
        ledger.on_chain_block_with_recipients(
            100,
            &[(rh, 0, 256)],
            &[(rh, 1_000)],
            &[(rh, [0u8; 36], vec![b])],
            &[(rh, Some(a)), (rh, Some(b))],
            &[],
            &[],
            |_| true,
            cohort_of(&set),
        );
        let out = ledger.on_chain_block_with_recipients(101, &[], &[], &[], &[], &[], &[], |_| true, cohort_of(&set));
        assert_eq!(out.rewards.iter().map(|r| r.winner).collect::<Vec<_>>(), vec![b]);
        assert_eq!(ledger.audit_cohort(&rh), Some(vec![b]));
    }

    /// H8 routing: the first identity credited with an accepted response wins the reward,
    /// exactly once, with its payout script resolved from the folded producers; later
    /// responders win nothing, and pre-gate requests emit no reward.
    #[test]
    fn first_accepted_responder_wins_the_reward_once() {
        let a = Hash::from_bytes([1u8; 32]);
        let b = Hash::from_bytes([2u8; 32]);
        let set = [a, b];
        let spk_a = crate::tx::ScriptPublicKey::from_vec(0, vec![0xAA; 34]);
        let mut ledger = ServiceLedger::default();
        ledger.set_window_v2_activation(0);
        ledger.set_reward_routing_activation(200);

        // Pre-gate request: routed emission stays off even with rewards supplied.
        let rh_old = [6u8; 32];
        let out = ledger.on_chain_block_with_rewards(
            100,
            &[(rh_old, 0, 256)],
            &[(rh_old, 5_000)],
            &[],
            &[],
            &[(a, spk_a.clone())],
            |_| true,
            cohort_of(&set),
        );
        assert!(out.rewards.is_empty());
        let out =
            ledger.on_chain_block_with_rewards(101, &[], &[], &[(rh_old, Some(a))], &[], &[], |_| true, cohort_of(&set));
        assert!(out.rewards.is_empty());

        // Post-gate request: the first credited responder wins, once, with a resolved script.
        let rh = [7u8; 32];
        let out = ledger.on_chain_block_with_rewards(
            300,
            &[(rh, 0, 256)],
            &[(rh, 9_000)],
            &[],
            &[],
            &[],
            |_| true,
            cohort_of(&set),
        );
        assert!(out.rewards.is_empty());
        // First accepted response after arming: `b` wins (no known script — stays burned).
        let out = ledger.on_chain_block_with_rewards(302, &[], &[], &[(rh, Some(b))], &[], &[], |_| true, cohort_of(&set));
        assert_eq!(out.rewards.len(), 1);
        assert_eq!(out.rewards[0], ServiceReward { request_hash: rh, winner: b, amount: 9_000, spk: None });
        // A later responder wins nothing.
        let out = ledger.on_chain_block_with_rewards(303, &[], &[], &[(rh, Some(a))], &[], &[], |_| true, cohort_of(&set));
        assert!(out.rewards.is_empty());

        // A winner with a folded producer script gets it resolved.
        let rh2 = [8u8; 32];
        ledger.on_chain_block_with_rewards(
            310,
            &[(rh2, 0, 256)],
            &[(rh2, 4_000)],
            &[],
            &[],
            &[(a, spk_a.clone())],
            |_| true,
            cohort_of(&set),
        );
        let out = ledger.on_chain_block_with_rewards(312, &[], &[], &[(rh2, Some(a))], &[], &[], |_| true, cohort_of(&set));
        assert_eq!(out.rewards.len(), 1);
        assert_eq!(out.rewards[0].spk, Some(spk_a));
    }

    /// Past the gate, re-accepting a hash already admitted must not open a second audit: the
    /// cohort that served it cannot serve it again, so the repeat would strike everyone for an
    /// assignment nobody can honour. Before the gate the old behaviour is untouched.
    #[test]
    fn a_repeat_request_hash_never_arms_a_second_audit() {
        let a = Hash::from_bytes([1u8; 32]);
        let set = [a];
        let rh = [7u8; 32];
        let w = service_window_daa(0, 256);

        // Pre-gate: the repeat is admitted exactly as before.
        let mut legacy = ServiceLedger::default();
        legacy.on_chain_block(100, &[(rh, 0, 256)], &[], &[], |_| true, cohort_of(&set));
        legacy.on_chain_block(101, &[], &[(rh, Some(a))], &[], |_| true, cohort_of(&set));
        legacy.on_chain_block(102 + w, &[], &[], &[], |_| true, cohort_of(&set));
        assert_eq!(legacy.pending_len(), 0);
        legacy.on_chain_block(103 + w, &[(rh, 0, 256)], &[], &[], |_| true, cohort_of(&set));
        assert_eq!(legacy.pending_len(), 1, "pre-gate behaviour must be unchanged");

        // Post-gate: the first audit runs and closes served; the repeat is ignored, so the
        // cohort is never struck for it.
        let mut ledger = ServiceLedger::default();
        ledger.set_reward_routing_activation(100);
        ledger.on_chain_block(100, &[(rh, 0, 256)], &[], &[], |_| true, cohort_of(&set));
        ledger.on_chain_block(101, &[], &[(rh, Some(a))], &[], |_| true, cohort_of(&set));
        assert!(ledger.on_chain_block(102 + w, &[], &[], &[], |_| true, cohort_of(&set)).misses.is_empty());
        assert_eq!(ledger.pending_len(), 0);

        ledger.on_chain_block(103 + w, &[(rh, 0, 256)], &[], &[], |_| true, cohort_of(&set));
        assert_eq!(ledger.pending_len(), 0, "a remembered hash must not be admitted again");
        let misses = ledger.on_chain_block(104 + 2 * w, &[], &[], &[], |_| true, cohort_of(&set)).misses;
        assert!(misses.is_empty(), "the repeat must strike nobody");
    }

    #[test]
    fn answer_in_the_accepting_block_never_strikes() {
        // An answer in the chain block that accepts the request is credited.
        let a = Hash::from_bytes([1u8; 32]);
        let set = [a];
        let mut ledger = ServiceLedger::default();
        let w = service_window_daa(3, 128);

        let rh = [7u8; 32];
        // request and its answer accepted by the same chain block
        let out = ledger.on_chain_block(9132, &[(rh, 3, 128)], &[(rh, Some(a))], &[], |_| true, cohort_of(&set));
        assert!(out.misses.is_empty());
        // the audit arms on the next block and must open already satisfied
        assert!(ledger.on_chain_block(9133, &[], &[], &[], |_| true, cohort_of(&set)).misses.is_empty());
        let misses = ledger.on_chain_block(9134 + w, &[], &[], &[], |_| true, cohort_of(&set)).misses;
        assert!(misses.is_empty(), "an answered request must never strike its answerer");
        assert_eq!(ledger.consecutive_misses(&a), 0);
        assert_eq!(ledger.pending_len(), 0);
    }

    #[test]
    fn answer_accepted_before_its_own_request_never_strikes() {
        // An AiResponse has no inputs, so nothing orders its acceptance against its request's:
        // the selected chain can accept the answer first. It is held until the request lands.
        let a = Hash::from_bytes([1u8; 32]);
        let set = [a];
        let mut ledger = ServiceLedger::default();
        let w = service_window_daa(0, 256);

        let rh = [7u8; 32];
        // the answer is accepted two chain blocks before the request it answers
        assert!(ledger.on_chain_block(100, &[], &[(rh, Some(a))], &[], |_| true, cohort_of(&set)).misses.is_empty());
        assert!(ledger.on_chain_block(101, &[], &[], &[], |_| true, cohort_of(&set)).misses.is_empty());
        ledger.on_chain_block(102, &[(rh, 0, 256)], &[], &[], |_| true, cohort_of(&set));
        ledger.on_chain_block(103, &[], &[], &[], |_| true, cohort_of(&set));
        let misses = ledger.on_chain_block(104 + w, &[], &[], &[], |_| true, cohort_of(&set)).misses;
        assert!(misses.is_empty(), "an answer that beat its request must still count");
        assert_eq!(ledger.consecutive_misses(&a), 0);
    }

    #[test]
    fn early_answer_expires_with_the_merge_depth_horizon() {
        // Held answers are not kept forever: past the merge-depth horizon the request can no
        // longer be accepted, so the parked answer is dropped.
        let a = Hash::from_bytes([1u8; 32]);
        let set = [a];
        let mut ledger = ServiceLedger::default();
        let w = service_window_daa(0, 256);

        let rh = [7u8; 32];
        ledger.on_chain_block(100, &[], &[(rh, Some(a))], &[], |_| true, cohort_of(&set));
        let late = 100 + SERVICE_EARLY_RESPONSE_HORIZON_DAA + 1;
        ledger.on_chain_block(late, &[(rh, 0, 256)], &[], &[], |_| true, cohort_of(&set));
        ledger.on_chain_block(late + 1, &[], &[], &[], |_| true, cohort_of(&set));
        let misses = ledger.on_chain_block(late + 2 + w, &[], &[], &[], |_| true, cohort_of(&set)).misses;
        assert_eq!(misses.len(), 1, "a stale parked answer must not cancel a fresh request");
    }

    #[test]
    fn only_the_silent_member_of_the_cohort_is_struck() {
        // Cohort of three answering in the accepting block: A and B serve, C stays silent.
        // C alone takes the strike.
        let a = Hash::from_bytes([1u8; 32]);
        let b = Hash::from_bytes([2u8; 32]);
        let c = Hash::from_bytes([3u8; 32]);
        let set = [a, b, c];
        let mut ledger = ServiceLedger::default();
        let w = service_window_daa(0, 256);

        let rh = [7u8; 32];
        ledger.on_chain_block(100, &[(rh, 0, 256)], &[(rh, Some(a)), (rh, Some(b))], &[], |_| true, cohort_of(&set));
        ledger.on_chain_block(101, &[], &[], &[], |_| true, cohort_of(&set));
        let misses = ledger.on_chain_block(102 + w, &[], &[], &[], |_| true, cohort_of(&set)).misses;
        assert_eq!(misses.len(), 1);
        assert_eq!(misses[0].miner, c);
        assert_eq!(ledger.consecutive_misses(&a), 0);
        assert_eq!(ledger.consecutive_misses(&b), 0);
        assert_eq!(ledger.consecutive_misses(&c), 1);
    }

    #[test]
    fn strikes_are_rate_limited_to_one_per_interval() {
        // Two silent requests inside one strike interval yield only ONE strike — the guard-rail
        // that stops a burst (or a brief outage) from escalating a miner to suspension.
        let a = Hash::from_bytes([1u8; 32]);
        let set = [a];
        let mut ledger = ServiceLedger::default();
        let w = service_window_daa(0, 256);

        let r1 = [1u8; 32];
        ledger.on_chain_block(100, &[(r1, 0, 256)], &[], &[], |_| true, cohort_of(&set));
        ledger.on_chain_block(101, &[], &[], &[], |_| true, cohort_of(&set));
        let misses = ledger.on_chain_block(102 + w, &[], &[], &[], |_| true, cohort_of(&set)).misses;
        assert_eq!(misses.len(), 1); // strike 1

        // a second miss well within the interval: no strike, no escalation
        let d2 = 200 + w;
        let r2 = [2u8; 32];
        ledger.on_chain_block(d2, &[(r2, 0, 256)], &[], &[], |_| true, cohort_of(&set));
        ledger.on_chain_block(d2 + 1, &[], &[], &[], |_| true, cohort_of(&set));
        let misses = ledger.on_chain_block(d2 + 2 + w, &[], &[], &[], |_| true, cohort_of(&set)).misses;
        assert!(misses.is_empty(), "a miss inside the interval must not strike");
        assert_eq!(ledger.consecutive_misses(&a), 1);
    }

    #[test]
    fn reaccepted_request_keeps_its_armed_audit() {
        // Re-accepting a known hash (identical payload resubmitted) must not reset the
        // audit clock: the original window still expires and the miss still fires.
        let a = Hash::from_bytes([1u8; 32]);
        let set = [a];
        let mut ledger = ServiceLedger::default();
        let w = service_window_daa(0, 256);

        let r1 = [1u8; 32];
        ledger.on_chain_block(100, &[(r1, 0, 256)], &[], &[], |_| true, cohort_of(&set));
        ledger.on_chain_block(101, &[], &[], &[], |_| true, cohort_of(&set));
        // the same hash lands again mid-window: the running audit must survive
        ledger.on_chain_block(102, &[(r1, 0, 256)], &[], &[], |_| true, cohort_of(&set));
        let misses = ledger.on_chain_block(102 + w, &[], &[], &[], |_| true, cohort_of(&set)).misses;
        assert_eq!(misses.len(), 1, "the original window must still expire");
    }

    #[test]
    fn a_shorter_strike_interval_only_changes_the_pace() {
        let m = Hash::from_bytes([1u8; 32]);
        let w = service_window_daa(0, 256);
        // Strikes of a miner silent on a request every `step` daa, with the interval `interval`.
        let strikes = |interval: Option<u64>, step: u64| {
            let mut ledger = ServiceLedger::default();
            if let Some(i) = interval {
                ledger.set_strike_interval(i);
            }
            let mut seen = Vec::new();
            for n in 0..3u64 {
                let at = 100 + n * step;
                ledger.on_chain_block(at, &[(([n as u8 + 1; 32]), 0, 256)], &[], &[], |_| true, cohort_of(&[m]));
                ledger.on_chain_block(at + 1, &[], &[], &[], |_| true, cohort_of(&[m]));
                let misses = ledger.on_chain_block(at + 2 + w, &[], &[], &[], |_| true, cohort_of(&[m])).misses;
                seen.extend(misses.iter().filter(|x| x.penalty != ServicePenalty::None).map(|x| (x.consecutive_misses, x.penalty)));
            }
            seen
        };
        let full = vec![(1, ServicePenalty::BurnClaims(STRIKE_1_BURN_CLAIMS)), (2, ServicePenalty::SlashAllPending), (3, ServicePenalty::Suspend)];
        assert_eq!(strikes(Some(3_000), 3_000), full);
        assert_eq!(strikes(Some(3_000), 2_999), vec![full[0], full[1]], "the second miss falls inside the interval");
        assert_eq!(strikes(None, 3_000), vec![full[0]]);
        assert_eq!(strikes(None, SERVICE_STRIKE_INTERVAL_DAA), full);
    }

    #[test]
    fn cohort_escalates_across_intervals_to_suspension() {
        let a = Hash::from_bytes([1u8; 32]);
        let b = Hash::from_bytes([2u8; 32]);
        let set = [a, b];
        let mut ledger = ServiceLedger::default();
        let w = service_window_daa(0, 256);
        let i = SERVICE_STRIKE_INTERVAL_DAA;

        // round 1: whole cohort silent -> both strike 1
        let r1 = [1u8; 32];
        ledger.on_chain_block(100, &[(r1, 0, 256)], &[], &[], |_| true, cohort_of(&set));
        ledger.on_chain_block(101, &[], &[], &[], |_| true, cohort_of(&set));
        let misses = ledger.on_chain_block(102 + w, &[], &[], &[], |_| true, cohort_of(&set)).misses;
        assert_eq!(misses.len(), 2);
        assert_eq!((misses[0].miner, misses[0].consecutive_misses), (a, 1));
        assert_eq!(misses[0].penalty, ServicePenalty::BurnClaims(STRIKE_1_BURN_CLAIMS));

        // round 2, one interval later: a serves -> only b strikes, to strike 2
        let d2 = 200 + i;
        let r2 = [2u8; 32];
        ledger.on_chain_block(d2, &[(r2, 0, 256)], &[], &[], |_| true, cohort_of(&set));
        ledger.on_chain_block(d2 + 1, &[], &[], &[], |_| true, cohort_of(&set));
        let outcome = ledger.on_chain_block(d2 + 2, &[], &[(r2, Some(a))], &[], |_| true, cohort_of(&set));
        assert_eq!(outcome.resets, vec![(a, 0)], "a's serve must reset (and report) his streak");
        let misses = ledger.on_chain_block(d2 + 2 + w, &[], &[], &[], |_| true, cohort_of(&set)).misses;
        assert_eq!(misses.len(), 1);
        assert_eq!((misses[0].miner, misses[0].consecutive_misses), (b, 2));
        assert_eq!(misses[0].penalty, ServicePenalty::SlashAllPending);
        assert_eq!(ledger.consecutive_misses(&a), 0);

        // round 3, another interval later: a (reset) restarts at 1, b reaches strike 3 -> Suspend
        let d3 = d2 + i + 100;
        let r3 = [3u8; 32];
        ledger.on_chain_block(d3, &[(r3, 0, 256)], &[], &[], |_| true, cohort_of(&set));
        ledger.on_chain_block(d3 + 1, &[], &[], &[], |_| true, cohort_of(&set));
        let misses = ledger.on_chain_block(d3 + 2 + w, &[], &[], &[], |_| true, cohort_of(&set)).misses;
        assert_eq!(misses.len(), 2);
        assert_eq!((misses[0].miner, misses[0].consecutive_misses), (a, 1));
        assert_eq!((misses[1].miner, misses[1].consecutive_misses), (b, 3));
        assert_eq!(misses[1].penalty, ServicePenalty::Suspend);
    }

    #[test]
    fn late_response_in_closing_block_cancels_the_miss() {
        let a = Hash::from_bytes([1u8; 32]);
        let set = [a];
        let mut ledger = ServiceLedger::default();
        let w = service_window_daa(0, 256);

        let rh = [9u8; 32];
        ledger.on_chain_block(100, &[(rh, 0, 256)], &[], &[], |_| true, cohort_of(&set));
        ledger.on_chain_block(101, &[], &[], &[], |_| true, cohort_of(&set));
        // window is past, but the closing block itself carries the response: no miss
        assert!(ledger.on_chain_block(200 + w, &[], &[(rh, Some(a))], &[], |_| true, cohort_of(&set)).misses.is_empty());
        assert_eq!(ledger.pending_len(), 0);
    }

    #[test]
    fn empty_cohort_drops_the_request() {
        let mut ledger = ServiceLedger::default();
        let rh = [5u8; 32];
        assert!(ledger.on_chain_block(100, &[(rh, 0, 256)], &[], &[], |_| true, |_tier| Vec::new()).misses.is_empty());
        assert!(ledger.on_chain_block(101, &[], &[], &[], |_| true, |_tier| Vec::new()).misses.is_empty());
        assert_eq!(ledger.pending_len(), 0);
    }

    #[test]
    fn penalties_burn_newest_claims_then_drain() {
        use super::EscrowClaim;
        use crate::tx::TransactionOutpoint;

        let a = Hash::from_bytes([1u8; 32]);
        let set = [a];
        let mut ledger = ServiceLedger::default();
        let w = service_window_daa(0, 256);
        let claim = |n: u64, daa: u64| EscrowClaim { outpoint: TransactionOutpoint::new(n.into(), 1), value: n, daa };

        // six claims accumulated, then r1 missed: strike 1 burns the 5 NEWEST
        let escrows: Vec<(Hash, EscrowClaim)> = (1..=6).map(|n| (a, claim(n, 100))).collect();
        let r1 = [1u8; 32];
        ledger.on_chain_block(100, &[(r1, 0, 256)], &[], &escrows, |_| true, cohort_of(&set));
        ledger.on_chain_block(101, &[], &[], &[], |_| true, cohort_of(&set));
        let misses = ledger.on_chain_block(102 + w, &[], &[], &[], |_| true, cohort_of(&set)).misses;
        assert_eq!(misses.len(), 1);
        assert_eq!(misses[0].penalty, ServicePenalty::BurnClaims(STRIKE_1_BURN_CLAIMS));
        assert_eq!(misses[0].burned.iter().map(|c| c.value).collect::<Vec<_>>(), vec![6, 5, 4, 3, 2]);

        // r2 (one interval later) missed too: strike 2 drains the leftover claim plus one
        // accumulated meanwhile
        let i = SERVICE_STRIKE_INTERVAL_DAA;
        let d2 = 200 + i;
        let r2 = [2u8; 32];
        let fresh = [(a, claim(7, d2))];
        ledger.on_chain_block(d2, &[(r2, 0, 256)], &[], &fresh, |_| true, cohort_of(&set));
        ledger.on_chain_block(d2 + 1, &[], &[], &[], |_| true, cohort_of(&set));
        let misses = ledger.on_chain_block(d2 + 2 + w, &[], &[], &[], |_| true, cohort_of(&set)).misses;
        assert_eq!(misses.len(), 1);
        assert_eq!(misses[0].penalty, ServicePenalty::SlashAllPending);
        assert_eq!(misses[0].burned.iter().map(|c| c.value).collect::<Vec<_>>(), vec![7, 1]);

        // r3 (another interval later): strike 3 (Suspend) takes claims re-accumulated past the drain
        let d3 = d2 + i + 100;
        let r3 = [3u8; 32];
        let fresh = [(a, claim(8, d3))];
        ledger.on_chain_block(d3, &[(r3, 0, 256)], &[], &fresh, |_| true, cohort_of(&set));
        ledger.on_chain_block(d3 + 1, &[], &[], &[], |_| true, cohort_of(&set));
        let misses = ledger.on_chain_block(d3 + 2 + w, &[], &[], &[], |_| true, cohort_of(&set)).misses;
        assert_eq!(misses.len(), 1);
        assert_eq!(misses[0].penalty, ServicePenalty::Suspend);
        assert_eq!(misses[0].burned.iter().map(|c| c.value).collect::<Vec<_>>(), vec![8]);
    }

    #[test]
    fn horizon_expires_pendings_but_strikes_persist() {
        let a = Hash::from_bytes([1u8; 32]);
        let set = [a];
        let mut ledger = ServiceLedger::default();
        let w = service_window_daa(0, 256);

        let rh = [9u8; 32];
        ledger.on_chain_block(100, &[(rh, 0, 256)], &[], &[], |_| true, cohort_of(&set));
        ledger.on_chain_block(101, &[], &[], &[], |_| true, cohort_of(&set));
        let misses = ledger.on_chain_block(102 + w, &[], &[], &[], |_| true, cohort_of(&set)).misses;
        assert_eq!(misses.len(), 1);
        assert_eq!(ledger.consecutive_misses(&a), 1);

        // far beyond the horizon: request/vault memory is gone, the strike count is not
        let far = 102 + w + 4 * SERVICE_LEDGER_HORIZON_DAA;
        ledger.on_chain_block(far, &[], &[], &[], |_| true, cohort_of(&set));
        assert_eq!(ledger.pending_len(), 0);
        assert_eq!(ledger.consecutive_misses(&a), 1);
        assert_eq!(ledger.strike_entries().len(), 1);
    }

    #[test]
    fn strikes_reset_only_on_serve() {
        let a = Hash::from_bytes([1u8; 32]);
        let set = [a];
        let mut ledger = ServiceLedger::default();
        let w = service_window_daa(0, 256);

        let r1 = [1u8; 32];
        ledger.on_chain_block(100, &[(r1, 0, 256)], &[], &[], |_| true, cohort_of(&set));
        ledger.on_chain_block(101, &[], &[], &[], |_| true, cohort_of(&set));
        assert_eq!(ledger.on_chain_block(102 + w, &[], &[], &[], |_| true, cohort_of(&set)).misses.len(), 1);

        // only a served response resets — and the reset is reported for persistence
        let far = 102 + w + 4 * SERVICE_LEDGER_HORIZON_DAA;
        let r2 = [2u8; 32];
        ledger.on_chain_block(far, &[(r2, 0, 256)], &[], &[], |_| true, cohort_of(&set));
        ledger.on_chain_block(far + 1, &[], &[], &[], |_| true, cohort_of(&set));
        let outcome = ledger.on_chain_block(far + 2, &[], &[(r2, Some(a))], &[], |_| true, cohort_of(&set));
        assert_eq!(outcome.resets, vec![(a, 0)]);
        assert_eq!(ledger.consecutive_misses(&a), 0);
        assert!(ledger.strike_entries().is_empty());
    }

    /// Posts `rh` on `tier` at `at` to the cohort `set` and folds until its window closes.
    fn miss_on(ledger: &mut ServiceLedger, at: u64, rh: [u8; 32], tier: u8, set: &[Hash]) -> (Vec<ServiceMiss>, u64) {
        ledger.on_chain_block(at, &[(rh, tier, 256)], &[], &[], |_| true, cohort_of(set));
        ledger.on_chain_block(at + 1, &[], &[], &[], |_| true, cohort_of(set));
        for daa in at + 2..at + 200_000 {
            let misses = ledger.on_chain_block(daa, &[], &[], &[], |_| true, cohort_of(set)).misses;
            if !misses.is_empty() {
                return (misses, daa);
            }
        }
        panic!("no miss");
    }

    /// Posts `rh` on `tier` at `at` and has `who` serve it.
    fn serve_on(ledger: &mut ServiceLedger, at: u64, rh: [u8; 32], tier: u8, who: Hash, set: &[Hash]) -> FoldOutcome {
        ledger.on_chain_block(at, &[(rh, tier, 256)], &[], &[], |_| true, cohort_of(set));
        ledger.on_chain_block(at + 1, &[], &[], &[], |_| true, cohort_of(set));
        ledger.on_chain_block(at + 2, &[], &[(rh, Some(who))], &[], |_| true, cohort_of(set))
    }

    #[test]
    fn a_serve_on_another_tier_resets_the_streak_before_the_per_tier_rule() {
        let a = Hash::from_bytes([1u8; 32]);
        let mut ledger = ServiceLedger::default();
        let (misses, at) = miss_on(&mut ledger, 100, [1u8; 32], 3, &[a]);
        assert_eq!((misses[0].miner, misses[0].strike_id, misses[0].consecutive_misses), (a, a, 1));
        let far = at + 4 * SERVICE_LEDGER_HORIZON_DAA;
        assert_eq!(serve_on(&mut ledger, far, [2u8; 32], 0, a, &[a]).resets, vec![(a, 0)]);
        assert!(ledger.strike_entries().is_empty());
    }

    #[test]
    fn serve_keeps_the_rate_limit_armed_post_v2() {
        let a = Hash::from_bytes([1u8; 32]);
        let set = [a];
        let mut ledger = ServiceLedger::default();
        ledger.set_window_v2_activation(0);
        let w = service_window_daa_at(0, 256, true);
        let i = SERVICE_STRIKE_INTERVAL_DAA;

        let r1 = [1u8; 32];
        ledger.on_chain_block(100, &[(r1, 0, 256)], &[], &[], |_| true, cohort_of(&set));
        ledger.on_chain_block(101, &[], &[], &[], |_| true, cohort_of(&set));
        let strike_daa = 102 + w;
        assert_eq!(ledger.on_chain_block(strike_daa, &[], &[], &[], |_| true, cohort_of(&set)).misses.len(), 1);

        // the serve resets the streak but reports the preserved strike daa
        let r2 = [2u8; 32];
        ledger.on_chain_block(strike_daa + 10, &[(r2, 0, 256)], &[], &[], |_| true, cohort_of(&set));
        ledger.on_chain_block(strike_daa + 11, &[], &[], &[], |_| true, cohort_of(&set));
        let outcome = ledger.on_chain_block(strike_daa + 12, &[], &[(r2, Some(a))], &[], |_| true, cohort_of(&set));
        assert_eq!(outcome.resets, vec![(a, strike_daa)]);
        assert_eq!(ledger.consecutive_misses(&a), 0);

        // a miss closing inside the pre-serve strike's interval is still absorbed
        let r3 = [3u8; 32];
        ledger.on_chain_block(strike_daa + 20, &[(r3, 0, 256)], &[], &[], |_| true, cohort_of(&set));
        ledger.on_chain_block(strike_daa + 21, &[], &[], &[], |_| true, cohort_of(&set));
        assert!(ledger.on_chain_block(strike_daa + 22 + w, &[], &[], &[], |_| true, cohort_of(&set)).misses.is_empty());

        // past the interval it strikes again, from 1
        let d4 = strike_daa + i + 100;
        let r4 = [4u8; 32];
        ledger.on_chain_block(d4, &[(r4, 0, 256)], &[], &[], |_| true, cohort_of(&set));
        ledger.on_chain_block(d4 + 1, &[], &[], &[], |_| true, cohort_of(&set));
        let misses = ledger.on_chain_block(d4 + 2 + w, &[], &[], &[], |_| true, cohort_of(&set)).misses;
        assert_eq!(misses.len(), 1);
        assert_eq!(misses[0].consecutive_misses, 1);
    }

    #[test]
    fn suspend_resets_the_streak() {
        let a = Hash::from_bytes([1u8; 32]);
        let set = [a];
        let mut ledger = ServiceLedger::default();
        let w = service_window_daa(0, 256);
        let i = SERVICE_STRIKE_INTERVAL_DAA;

        let mut last_penalty = ServicePenalty::None;
        for k in 0..4u64 {
            let d = 1_000 + k * (i + 10);
            let rh = [k as u8 + 1; 32];
            ledger.on_chain_block(d, &[(rh, 0, 256)], &[], &[], |_| true, cohort_of(&set));
            ledger.on_chain_block(d + 1, &[], &[], &[], |_| true, cohort_of(&set));
            let misses = ledger.on_chain_block(d + 2 + w, &[], &[], &[], |_| true, cohort_of(&set)).misses;
            assert_eq!(misses.len(), 1);
            last_penalty = misses[0].penalty;
            if k == 2 {
                assert_eq!(last_penalty, ServicePenalty::Suspend);
                // the executed suspension restarts the streak…
                assert_eq!(ledger.consecutive_misses(&a), 0);
            }
        }
        // …so the fourth miss escalates from one, not into an endless re-suspension
        assert_eq!(last_penalty, ServicePenalty::BurnClaims(STRIKE_1_BURN_CLAIMS));
    }

    #[test]
    fn refold_with_base_and_warmup_matches_incremental() {
        // The cold-start invariant: a refold that overlays the persisted baseline, warms
        // request/vault memory below the store frontier (dropping claims through the persisted
        // burn set) and folds normally above it must reproduce the incremental state and
        // re-emit exactly the events above the frontier.
        use super::EscrowClaim;
        use crate::tx::TransactionOutpoint;

        let a = Hash::from_bytes([1u8; 32]);
        let set = [a];
        let w = service_window_daa(0, 256);
        let i = SERVICE_STRIKE_INTERVAL_DAA;
        let claim = |n: u64, daa: u64| EscrowClaim { outpoint: TransactionOutpoint::new(n.into(), 1), value: n, daa };

        // Four rounds spaced one interval apart: miss, miss, serve, miss.
        let rounds: Vec<(u64, u8, bool)> = (0..4u64).map(|k| (1_000 + k * (i + 10), k as u8 + 1, k == 2)).collect();
        let fold_round =
            |ledger: &mut ServiceLedger, d: u64, n: u8, served: bool, warm: Option<&dyn Fn(&TransactionOutpoint) -> bool>| {
                let rh = [n; 32];
                let escrows = [(a, claim(n as u64, d))];
                let mut outcomes = Vec::new();
                match warm {
                    Some(is_burned) => {
                        ledger.on_chain_block_warmup(d, &[(rh, 0, 256)], &[], &escrows, is_burned, cohort_of(&set));
                        ledger.on_chain_block_warmup(d + 1, &[], &[], &[], is_burned, cohort_of(&set));
                        if served {
                            ledger.on_chain_block_warmup(d + 2, &[], &[(rh, Some(a))], &[], is_burned, cohort_of(&set));
                        }
                        ledger.on_chain_block_warmup(d + 2 + w, &[], &[], &[], is_burned, cohort_of(&set));
                    }
                    None => {
                        outcomes.push((d, ledger.on_chain_block(d, &[(rh, 0, 256)], &[], &escrows, |_| true, cohort_of(&set))));
                        outcomes.push((d + 1, ledger.on_chain_block(d + 1, &[], &[], &[], |_| true, cohort_of(&set))));
                        if served {
                            outcomes.push((d + 2, ledger.on_chain_block(d + 2, &[], &[(rh, Some(a))], &[], |_| true, cohort_of(&set))));
                        }
                        outcomes.push((d + 2 + w, ledger.on_chain_block(d + 2 + w, &[], &[], &[], |_| true, cohort_of(&set))));
                    }
                }
                outcomes
            };

        // Incremental fold over everything, collecting the persisted trace as it goes.
        let mut inc = ServiceLedger::default();
        let mut trace: Vec<(u64, FoldOutcome)> = Vec::new();
        for &(d, n, served) in rounds.iter() {
            trace.extend(fold_round(&mut inc, d, n, served, None));
        }

        // "Persist" everything up to and including round 2's events (the store frontier).
        let cursor = rounds[1].0 + 2 + w;
        let mut base = std::collections::BTreeMap::new();
        let mut first_seen_base = std::collections::BTreeMap::new();
        let mut burned_set = std::collections::HashSet::new();
        for (d, outcome) in trace.iter().filter(|(d, _)| *d <= cursor) {
            for miner in outcome.sightings.iter() {
                first_seen_base.entry(*miner).or_insert(*d);
            }
            for miss in outcome.misses.iter() {
                let record = if miss.penalty == ServicePenalty::Suspend {
                    StrikeEntry { count: 0, last_daa: *d }
                } else {
                    StrikeEntry { count: miss.consecutive_misses, last_daa: *d }
                };
                base.insert(miss.miner, record);
                for c in miss.burned.iter() {
                    burned_set.insert(c.outpoint);
                }
            }
            for (miner, preserved) in outcome.resets.iter() {
                base.insert(*miner, StrikeEntry { count: 0, last_daa: *preserved });
            }
        }

        // Refold: baseline + warmup below the frontier, normal fold above it.
        let mut refolded = ServiceLedger::default();
        refolded.set_base(std::sync::Arc::new(base));
        refolded.set_first_seen_base(std::sync::Arc::new(first_seen_base));
        let is_burned = |op: &TransactionOutpoint| burned_set.contains(op);
        let mut replayed: Vec<(u64, FoldOutcome)> = Vec::new();
        for &(d, n, served) in rounds.iter() {
            if d + 2 + w <= cursor {
                fold_round(&mut refolded, d, n, served, Some(&is_burned));
            } else {
                replayed.extend(fold_round(&mut refolded, d, n, served, None));
            }
        }

        let _to = rounds.last().unwrap().0 + 2 + w;
        assert_eq!(inc.consecutive_misses(&a), refolded.consecutive_misses(&a));
        assert_eq!(inc.strike_entries(), refolded.strike_entries());
        assert_eq!(inc.vault_claims(&a), refolded.vault_claims(&a));
        let events_above = |t: &[(u64, FoldOutcome)]| {
            t.iter()
                .filter(|(d, _)| *d > cursor)
                .flat_map(|(d, o)| o.misses.iter().map(move |m| (*d, m.miner, m.consecutive_misses, m.penalty)))
                .collect::<Vec<_>>()
        };
        assert_eq!(events_above(&trace), events_above(&replayed), "events above the frontier must replay identically");

        // The effective state is the same image from both paths, byte for byte.
        let snap = inc.snapshot();
        assert_eq!(snap, refolded.snapshot());
        let bytes = snap.to_bytes();
        let decoded = super::ServiceLedgerSnapshot::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, snap);
        assert_eq!(decoded.hash(), refolded.snapshot().hash());
        assert!(super::ServiceLedgerSnapshot::from_bytes(&bytes[..bytes.len() - 1]).is_err());

        // A ledger restored from the image continues exactly like the incremental one.
        let mut restored = ServiceLedger::default();
        restored.restore_snapshot(&snap);
        let d = rounds.last().unwrap().0 + i + 10;
        let from_inc = fold_round(&mut inc, d, 9, false, None);
        let from_restored = fold_round(&mut restored, d, 9, false, None);
        assert_eq!(events_above(&from_inc), events_above(&from_restored));
        assert_eq!(inc.snapshot(), restored.snapshot());
    }

    #[test]
    fn eligible_pairs_distinct_sorted_by_tier() {
        let a = Hash::from_bytes([1u8; 32]);
        let b = Hash::from_bytes([2u8; 32]);
        let c = Hash::from_bytes([3u8; 32]);
        let e = Hash::from_bytes([9u8; 32]);
        // a: tier 0 (twice, same delegation), b: tier 0, c: tier 1
        let recent = [(a, 0u8, e), (c, 1u8, e), (a, 0u8, e), (b, 0u8, b)];
        assert_eq!(eligible_pairs(&recent, 0), vec![(a, e), (b, b)]);
        assert_eq!(eligible_pairs(&recent, 1), vec![(c, e)]);
        assert!(eligible_pairs(&recent, 4).is_empty());
    }

    #[test]
    fn response_credits_the_delegating_identity() {
        // Identity (payout SPK key) and escrow (hot) key are distinct: a response signed by the
        // escrow key must credit the delegating identity — and every identity sharing that key.
        let id_a = Hash::from_bytes([1u8; 32]);
        let id_b = Hash::from_bytes([2u8; 32]);
        let esc = Hash::from_bytes([0xEEu8; 32]);
        let mut ledger = ServiceLedger::default();
        let w = service_window_daa(0, 256);
        let pairs = [(id_a, esc), (id_b, esc)];
        let cohort = |_tier: u8| pairs.to_vec();

        let rh = [7u8; 32];
        ledger.on_chain_block(100, &[(rh, 0, 256)], &[], &[], |_| true, cohort);
        ledger.on_chain_block(101, &[], &[], &[], |_| true, cohort);
        // the hot key's response serves BOTH delegating identities
        assert!(ledger.on_chain_block(102, &[], &[(rh, Some(esc))], &[], |_| true, cohort).misses.is_empty());
        assert!(ledger.on_chain_block(102 + w, &[], &[], &[], |_| true, cohort).misses.is_empty());
        assert_eq!(ledger.pending_len(), 0);

        // a response by a key nobody delegated to never counts
        let r2 = [8u8; 32];
        let stranger = Hash::from_bytes([0x55u8; 32]);
        ledger.on_chain_block(200 + w, &[(r2, 0, 256)], &[], &[], |_| true, cohort);
        ledger.on_chain_block(201 + w, &[], &[], &[], |_| true, cohort);
        ledger.on_chain_block(202 + w, &[], &[(r2, Some(stranger))], &[], |_| true, cohort);
        let misses = ledger.on_chain_block(202 + 2 * w, &[], &[], &[], |_| true, cohort).misses;
        assert_eq!(misses.len(), 2, "both identities must miss");
        assert_eq!((misses[0].miner, misses[1].miner), (id_a, id_b));
    }

    #[test]
    fn escrow_delegation_cert_roundtrip() {
        use super::{escrow_delegation_message, parse_escrow_esig, parse_escrow_pubkey, verify_escrow_delegation};

        let payout = secp256k1::Keypair::from_seckey_slice(secp256k1::SECP256K1, &[0xA1u8; 32]).unwrap();
        let escrow = secp256k1::Keypair::from_seckey_slice(secp256k1::SECP256K1, &[0xB2u8; 32]).unwrap();
        let escrow_pubkey = escrow.x_only_public_key().0.serialize();
        let msg = secp256k1::Message::from_digest(escrow_delegation_message(&escrow_pubkey));
        let sig = *payout.sign_schnorr(msg).as_ref();

        // standard schnorr P2PK payout script: 0x20 <key32> OP_CHECKSIG
        let mut script = vec![0x20u8];
        script.extend_from_slice(&payout.x_only_public_key().0.serialize());
        script.push(0xac);

        assert!(verify_escrow_delegation(0, &script, &escrow_pubkey, &sig));
        // wrong version, tampered escrow key, wrong signer, malformed script — all rejected
        assert!(!verify_escrow_delegation(1, &script, &escrow_pubkey, &sig));
        assert!(!verify_escrow_delegation(0, &script, &[0x11u8; 32], &sig));
        let mut other_script = vec![0x20u8];
        other_script.extend_from_slice(&escrow.x_only_public_key().0.serialize());
        other_script.push(0xac);
        assert!(!verify_escrow_delegation(0, &other_script, &escrow_pubkey, &sig));
        assert!(!verify_escrow_delegation(0, &script[..33], &escrow_pubkey, &sig));

        // extra_data wire form: both segments parse back to the same bytes
        let extra = format!(
            "0.5.0/2608131047/escrow:{}/esig:{}/ai:v1:0011223344556677",
            faster_hex::hex_string(&escrow_pubkey),
            faster_hex::hex_string(&sig)
        );
        assert_eq!(parse_escrow_pubkey(extra.as_bytes()), Some(escrow_pubkey));
        assert_eq!(parse_escrow_esig(extra.as_bytes()), Some(sig));
        assert_eq!(parse_escrow_esig(b"0.5.0/escrow:aabb"), None);
    }

    #[test]
    fn vault_undo_reverses_a_folded_block() {
        use super::{EscrowClaim, SERVICE_BURNABLE_WINDOW_DAA};
        use crate::tx::TransactionOutpoint;

        let a = Hash::from_bytes([1u8; 32]);
        let set = [a];
        let mut ledger = ServiceLedger::default();
        let w = service_window_daa(0, 256);
        let claim = |n: u64, daa: u64| EscrowClaim { outpoint: TransactionOutpoint::new(n.into(), 1), value: n, daa };

        // block 1: six claims land
        let adds1: Vec<(Hash, EscrowClaim)> = (1..=6).map(|n| (a, claim(n, 100))).collect();
        let r1 = [1u8; 32];
        ledger.on_chain_block(100, &[(r1, 0, 256)], &[], &adds1, |_| true, cohort_of(&set));
        ledger.on_chain_block(101, &[], &[], &[], |_| true, cohort_of(&set));
        let before_burn = ledger.vault_claims(&a);

        // block 2: the audit closes — strike 1 burns the 5 newest; undo restores them exactly
        let out = ledger.on_chain_block(102 + w, &[], &[], &[], |_| true, cohort_of(&set));
        assert_eq!(out.misses.len(), 1);
        assert_eq!(ledger.vault_claims(&a).len(), 1);
        ledger.undo_vault(&[], &out.misses, &out.expired);
        assert_eq!(ledger.vault_claims(&a), before_burn);

        // block 3, one burnable-window later: one add, the six old claims expire — undo restores
        // both sides of the mutation
        let far = 100 + SERVICE_BURNABLE_WINDOW_DAA;
        let adds3 = [(a, claim(7, far))];
        let out = ledger.on_chain_block(far, &[], &[], &adds3, |_| true, cohort_of(&set));
        assert_eq!(out.expired.len(), 6, "the window purge must report what it dropped");
        assert_eq!(ledger.vault_claims(&a).iter().map(|c| c.value).collect::<Vec<_>>(), vec![7]);
        ledger.undo_vault(&adds3, &out.misses, &out.expired);
        assert_eq!(ledger.vault_claims(&a), before_burn);
    }

    #[test]
    fn young_identity_first_miss_slashes_everything() {
        use super::EscrowClaim;
        use crate::tx::TransactionOutpoint;

        let a = Hash::from_bytes([1u8; 32]);
        let set = [a];
        let mut ledger = ServiceLedger::default();
        let w = service_window_daa(0, 256);
        let claim = |n: u64, daa: u64| EscrowClaim { outpoint: TransactionOutpoint::new(n.into(), 1), value: n, daa };

        // seven claims accumulated, then a miss WITHOUT standing: the whole vault burns at once
        let escrows: Vec<(Hash, EscrowClaim)> = (1..=7).map(|n| (a, claim(n, 100))).collect();
        let r1 = [1u8; 32];
        ledger.on_chain_block(100, &[(r1, 0, 256)], &[], &escrows, |_| false, cohort_of(&set));
        ledger.on_chain_block(101, &[], &[], &[], |_| false, cohort_of(&set));
        let misses = ledger.on_chain_block(102 + w, &[], &[], &[], |_| false, cohort_of(&set)).misses;
        assert_eq!(misses.len(), 1);
        assert_eq!(misses[0].penalty, ServicePenalty::SlashAllPending);
        assert_eq!(misses[0].burned.len(), 7, "a young identity's first miss must drain everything");
    }

    #[test]
    fn young_identity_first_miss_burns_only_the_first_step_post_v2() {
        use super::EscrowClaim;
        use crate::tx::TransactionOutpoint;

        // Same fold as `young_identity_first_miss_slashes_everything`, gate armed: the
        // fold must read the new first step, not just the pure penalty table.
        let a = Hash::from_bytes([1u8; 32]);
        let set = [a];
        let mut ledger = ServiceLedger::default();
        ledger.set_window_v2_activation(0);
        let w = service_window_daa_at(0, 256, true);
        let claim = |n: u64, daa: u64| EscrowClaim { outpoint: TransactionOutpoint::new(n.into(), 1), value: n, daa };

        let escrows: Vec<(Hash, EscrowClaim)> = (1..=7).map(|n| (a, claim(n, 100))).collect();
        let r1 = [1u8; 32];
        ledger.on_chain_block(100, &[(r1, 0, 256)], &[], &escrows, |_| false, cohort_of(&set));
        ledger.on_chain_block(101, &[], &[], &[], |_| false, cohort_of(&set));
        let misses = ledger.on_chain_block(102 + w, &[], &[], &[], |_| false, cohort_of(&set)).misses;
        assert_eq!(misses.len(), 1);
        assert_eq!(misses[0].penalty, ServicePenalty::BurnClaims(STRIKE_1_BURN_CLAIMS));
        assert_eq!(misses[0].burned.len(), STRIKE_1_BURN_CLAIMS as usize);
        // The remaining claims stay locked instead of being drained.
        assert_eq!(ledger.vault_claims(&a).len(), 7 - STRIKE_1_BURN_CLAIMS as usize);
    }

    /// From H19 the first miss takes a tenth of the pending claims, 20 at least, the newest first;
    /// before it, five.
    #[test]
    fn first_miss_burns_a_share_of_the_pending_claims_from_h19() {
        use super::{EscrowClaim, first_strike_claims_h19};
        use crate::tx::TransactionOutpoint;

        assert_eq!([0, 1, 199, 200, 201, 210, 211, 360_000].map(first_strike_claims_h19), [20, 20, 20, 20, 21, 21, 22, 36_000]);

        let (a, b) = (Hash::from_bytes([1u8; 32]), Hash::from_bytes([2u8; 32]));
        let burned = |gate: u64, pending: u64| {
            let mut ledger = ServiceLedger::default();
            ledger.set_window_v2_activation(0);
            ledger.set_h18_activation(0);
            ledger.set_h19_activation(gate);
            let claim = |n: u64| EscrowClaim { outpoint: TransactionOutpoint::new(n.into(), 1), value: n, daa: 10_000 };
            let mut escrows: Vec<(Hash, EscrowClaim)> = (1..=pending).map(|n| (a, claim(n))).collect();
            escrows.push((b, claim(1_000_000)));
            let set = [a];
            ledger.on_chain_block(10_000, &[([1u8; 32], 0, 256)], &[], &escrows, |_| true, cohort_of(&set));
            ledger.on_chain_block(10_001, &[], &[], &[], |_| true, cohort_of(&set));
            let misses = ledger.on_chain_block(10_002 + service_window_daa_at(0, 256, true), &[], &[], &[], |_| true, cohort_of(&set)).misses;
            assert_eq!(misses.len(), 1);
            let values: Vec<u64> = misses[0].burned.iter().map(|c| c.value).collect();
            assert_eq!(values, (1..=pending).rev().take(values.len()).collect::<Vec<_>>(), "the newest claims burn first");
            assert_eq!(ledger.vault_claims(&a).len() as u64, pending - values.len() as u64);
            assert_eq!(ledger.vault_claims(&b).len(), 1, "another miner keeps his claims");
            values.len()
        };
        assert_eq!([7, 20, 60, 400].map(|n| burned(0, n)), [7, 20, 20, 40]);
        assert_eq!([7, 20, 60, 400].map(|n| burned(u64::MAX, n)), [5; 4]);
    }

    #[test]
    fn sightings_report_each_identity_once() {
        use super::EscrowClaim;
        use crate::tx::TransactionOutpoint;

        let a = Hash::from_bytes([1u8; 32]);
        let b = Hash::from_bytes([2u8; 32]);
        let set = [a];
        let mut ledger = ServiceLedger::default();
        // b is already in the persisted baseline: never reported again
        ledger.set_first_seen_base(std::sync::Arc::new([(b, 50u64)].into_iter().collect()));
        let claim = |n: u64, daa: u64| EscrowClaim { outpoint: TransactionOutpoint::new(n.into(), 1), value: n, daa };

        let out = ledger.on_chain_block(100, &[], &[], &[(a, claim(1, 100)), (b, claim(2, 100))], |_| true, cohort_of(&set));
        assert_eq!(out.sightings, vec![a]);
        let out = ledger.on_chain_block(200, &[], &[], &[(a, claim(3, 200))], |_| true, cohort_of(&set));
        assert!(out.sightings.is_empty(), "an identity is sighted once");
    }

    #[test]
    fn strike_penalty_escalation() {
        assert_eq!(strike_penalty(0, true), ServicePenalty::None);
        assert_eq!(strike_penalty(1, true), ServicePenalty::BurnClaims(STRIKE_1_BURN_CLAIMS));
        assert_eq!(strike_penalty(2, true), ServicePenalty::SlashAllPending);
        assert_eq!(strike_penalty(3, true), ServicePenalty::Suspend);
        assert_eq!(strike_penalty(9, true), ServicePenalty::Suspend);
        // an identity without standing skips the gentle first step
        assert_eq!(strike_penalty(1, false), ServicePenalty::SlashAllPending);
        assert_eq!(strike_penalty(2, false), ServicePenalty::SlashAllPending);
        assert_eq!(strike_penalty(3, false), ServicePenalty::Suspend);
    }

    #[test]
    fn strike_penalty_first_step_is_uniform_post_v2() {
        // The only cell the gate moves: first miss, identity without standing.
        assert_eq!(strike_penalty_at(1, false, false), ServicePenalty::SlashAllPending);
        assert_eq!(strike_penalty_at(1, false, true), ServicePenalty::BurnClaims(STRIKE_1_BURN_CLAIMS));

        // Every other cell reads the same on both sides of the gate.
        for established in [false, true] {
            for count in [0u32, 2, 3, 9] {
                assert_eq!(
                    strike_penalty_at(count, established, false),
                    strike_penalty_at(count, established, true),
                    "count {count}, established {established}"
                );
            }
            assert_eq!(strike_penalty_at(1, established, true), ServicePenalty::BurnClaims(STRIKE_1_BURN_CLAIMS));
        }

        // Escalation past the first miss is untouched: still slash-all then suspension.
        assert_eq!(strike_penalty_at(2, false, true), ServicePenalty::SlashAllPending);
        assert_eq!(strike_penalty_at(3, false, true), ServicePenalty::Suspend);

        // The pre-gate wrapper keeps the old table.
        assert_eq!(strike_penalty(1, false), strike_penalty_at(1, false, false));
    }

    #[test]
    fn strikes_reset_on_serve() {
        // miss, miss (→ ban territory) then serve resets, then a fresh miss is only strike 1
        let mut c = 0;
        for missed in [true, true, false, true] {
            c = update_strikes(c, missed);
        }
        assert_eq!(c, 1);
        assert_eq!(strike_penalty(c, true), ServicePenalty::BurnClaims(STRIKE_1_BURN_CLAIMS));
        // a long honest run of serves keeps it at 0
        for _ in 0..1000 {
            c = update_strikes(c, false);
        }
        assert_eq!(c, 0);
    }

    mod traces {
        use super::super::{ServiceLedger, ServiceLedgerSnapshot, TraceInputs, TraceOpeningEvent, TraceResponseEvent, trace_seed};
        use crate::config::params::Lineup;
        use crate::config::params::TraceRules;
        use keryx_hashes::Hash;
        use keryx_verifiable_inference::{
            draw,
            testkit::{Model, Response},
        };

        const RH: [u8; 32] = [7u8; 32];
        const TXID: [u8; 32] = [0x51u8; 32];
        /// Second request and response of the root rule runs.
        const RH2: [u8; 32] = [8u8; 32];
        const TXID2: [u8; 32] = [0x52u8; 32];
        const ESCROW_PK: [u8; 32] = [0xA5u8; 32];

        fn miner() -> Hash {
            Hash::from_bytes([1u8; 32])
        }

        fn chain_hash(drawn: bool) -> Hash {
            (0u64..)
                .map(|i| {
                    let mut b = [0u8; 32];
                    b[..8].copy_from_slice(&i.to_le_bytes());
                    Hash::from_bytes(b)
                })
                .find(|h| draw::audited(&trace_seed(h, &TXID)) == drawn)
                .unwrap()
        }

        struct Run {
            ledger: ServiceLedger,
            model: Model,
            auditable: bool,
            /// Shape rule: `(prompt length, answer length)` of the request and its response.
            shape: Option<(u32, u32)>,
            /// Prefix rule: the prefix offset, and the request id the traced prompt carries.
            prefix: Option<(u32, [u8; 32])>,
            /// Audit rule: every traced response is audited, and the root rule admits a second
            /// request `RH2` at 100.
            audit_all: bool,
            /// Sanction rule: a missing opening strikes without the interval guard, the streak
            /// resets at the accepted opening.
            sanction: bool,
            /// Context rule: silence on a prompt that may exceed the tier floor is excused unless
            /// a member's traced response proved it fit.
            context: bool,
            /// Seed-bound opening rule.
            seed_bind: bool,
            /// Token budget of the request `RH`.
            max_tokens: u32,
            /// Cohort of tier 0.
            cohort: Vec<Hash>,
            /// `(n_prompt, n_pos)` of the traced response when set.
            positions: Option<(u32, u32)>,
            /// Attention rule: an audit also needs the attention opening.
            attention: bool,
            /// Own-shape window rule.
            own_shape: bool,
            /// Uniform-strike rule.
            uniform_strikes: bool,
            /// Audit-queue rule.
            audit_queue: bool,
        }

        impl Run {
            fn new(auditable: bool) -> Self {
                Self {
                    ledger: ServiceLedger::default(),
                    model: Model::new(),
                    auditable,
                    shape: None,
                    prefix: None,
                    audit_all: false,
                    sanction: false,
                    context: false,
                    seed_bind: false,
                    max_tokens: 256,
                    cohort: vec![miner()],
                    positions: None,
                    attention: false,
                    uniform_strikes: false,
                    own_shape: false,
                    audit_queue: false,
                }
            }

            /// Context rule over the shape rule: tier 0 floor 8 192, budget 256, so a prompt over
            /// 7 424 bytes is grey.
            fn context(prompt_len: u32) -> Self {
                Self { context: true, ..Self::shaped(prompt_len, 10) }
            }

            fn audited_all() -> Self {
                Self { audit_all: true, ..Self::new(true) }
            }

            fn sanctioned() -> Self {
                Self { sanction: true, ..Self::audited_all() }
            }

            fn shaped(prompt_len: u32, answer_len: u32) -> Self {
                Self { shape: Some((prompt_len, answer_len)), ..Self::new(true) }
            }

            /// Prefix rule at `offset`, traced prompt carrying `carried` as the request id.
            fn prefixed(offset: u32, carried: [u8; 32]) -> Self {
                Self { prefix: Some((offset, carried)), ..Self::shaped(64, 10) }
            }

            fn fold(&mut self, daa: u64, chain: Hash, responses: &[TraceResponseEvent], openings: &[TraceOpeningEvent]) -> Vec<(Hash, u32)> {
                self.fold_with_verdicts(daa, chain, responses, openings, &mut Vec::new())
            }

            /// [`Self::fold`] that also reports the causes of the openings it judged.
            fn fold_with_verdicts(
                &mut self,
                daa: u64,
                chain: Hash,
                responses: &[TraceResponseEvent],
                openings: &[TraceOpeningEvent],
                verdicts: &mut Vec<Option<&'static str>>,
            ) -> Vec<(Hash, u32)> {
                let tier = |t: u8, _at: u64| -> Option<TraceRules> {
                    (self.auditable && t == 0).then(|| TraceRules {
                        ctx: self.model.tier(),
                        prefix: self.prefix.map(|(o, _)| self.model.prefix_ctx(o)),
                        chain: None,
                        audit_all: self.audit_all,
                        attention: self.attention,
                        decision: None,
                        chain_parts: false,
                    })
                };
                let lens = [(RH, self.shape.map_or(0, |(p, _)| p))];
                let tr = TraceInputs {
                    chain_hash: chain,
                    responses,
                    openings,
                    tier: &tier,
                    prompt_lens: &lens,
                    shape: self.shape.is_some(),
                    sanction: self.sanction,
                    context: self.context,
                    draw: false,
                    window_v3: false,
                    dedup: false,
                    seed_bind: self.seed_bind,
                    service_draw: None,
                    control: &[],
                    split_prompts: &[],
                    prompt_parts: &[],
                    prompt_tokens: &[],
                    key_requests: &[],
                    named: &[],
                    key_releases: &[],
                    key_release_valid: &|_, _| false,
                    untraced_silence: false,
                    own_shape: self.own_shape,
                    one_miss: false,
                    uniform_strikes: self.uniform_strikes,
                    audit_queue: self.audit_queue,
                };
                let set = self.cohort.clone();
                let resp: Vec<([u8; 32], Option<Hash>)> = responses.iter().map(|e| (e.request_hash, Some(e.responder))).collect();
                let req: Vec<([u8; 32], u8, u32)> = match (daa, self.audit_all) {
                    (100, false) => vec![(RH, 0, self.max_tokens)],
                    (100, true) => vec![(RH, 0, self.max_tokens), (RH2, 0, 256)],
                    _ => vec![],
                };
                let outcome = self.ledger.on_chain_block_with_traces(
                    daa,
                    &req,
                    &[],
                    &[],
                    &resp,
                    &[],
                    &[],
                    &tr,
                    |_| true,
                    |_| set.iter().map(|m| (*m, *m)).collect(),
                );
                verdicts.extend(outcome.verdicts.iter().map(|v| v.cause));
                outcome.misses.iter().map(|m| (m.miner, m.consecutive_misses)).collect()
            }

            /// The traced response of this run: 3 prompt positions, 9 in total (40 and 48 under
            /// the prefix rule).
            fn event(&mut self, honest: bool) -> (keryx_verifiable_inference::testkit::Response, TraceResponseEvent) {
                let r = match (&self.prefix, self.positions) {
                    (Some((offset, carried)), _) => self.model.response_with_prefix(40, 48, honest, Some((carried, *offset))),
                    (None, Some((n_prompt, n_pos))) => self.model.response(n_prompt, n_pos, honest),
                    (None, None) => self.model.response(3, 9, honest),
                };
                let ev = TraceResponseEvent {
                    response_txid: TXID,
                    request_hash: RH,
                    responder: miner(),
                    escrow_pubkey: ESCROW_PK,
                    trace_root: r.trace_root,
                    n_prompt: r.n_prompt,
                    n_pos: r.n_pos,
                    answer_len: self.shape.map_or(0, |(_, a)| a),
                    stage: 1,
                    tokens: false,
                    tokens_root: None,
                };
                (r, ev)
            }

            fn window_end(&self) -> u64 {
                self.ledger.pending.get(&RH).unwrap().audit.as_ref().unwrap().window_end_daa
            }

            /// Request at 100, traced response at 102, draw at 202: the response and its seed.
            fn drawn(&mut self, honest: bool, drawn: bool) -> (keryx_verifiable_inference::testkit::Response, [u8; 32]) {
                let (r, ev) = self.event(honest);
                let h0 = Hash::from_bytes([0u8; 32]);
                assert!(self.fold(100, h0, &[], &[]).is_empty());
                assert!(self.fold(102, h0, &[ev], &[]).is_empty());
                let ch = chain_hash(drawn);
                assert!(self.fold(202, ch, &[], &[]).is_empty());
                (r, trace_seed(&ch, &TXID))
            }

            fn deadline(&self) -> u64 {
                self.ledger.trace_audits.get(&TXID).map(|a| a.deadline_daa).unwrap_or(0)
            }

            /// [`Self::drawn`] then the opening of this run. Returns the opening deadline.
            fn until_draw(&mut self, honest: bool, drawn: bool) -> (u64, Vec<u8>) {
                let (r, seed) = self.drawn(honest, drawn);
                let body = match &self.prefix {
                    Some((offset, carried)) => self.model.open_with_prefix(&r, TXID, &seed, carried, *offset),
                    None => self.model.open(&r, TXID, &seed),
                }
                .encode();
                (self.deadline(), body)
            }
        }

        fn opening(pk: [u8; 32], body: Vec<u8>) -> TraceOpeningEvent {
            TraceOpeningEvent { response_txid: TXID, escrow_pubkey: pk, body }
        }

        /// Request at 100, audit armed at 101, then the window expires with nobody answering.
        fn silent_window(run: &mut Run) -> Vec<(Hash, u32)> {
            let h0 = Hash::from_bytes([0u8; 32]);
            assert!(run.fold(100, h0, &[], &[]).is_empty());
            assert!(run.fold(101, h0, &[], &[]).is_empty());
            let end = run.window_end();
            run.fold(end + 1, h0, &[], &[])
        }

        #[test]
        fn grey_prompt_silence_is_excused_when_nobody_answers() {
            let mut run = Run::context(8_000);
            assert!(silent_window(&mut run).is_empty());
            assert_eq!(run.ledger.consecutive_misses(&miner()), 0);
            assert!(run.ledger.pending.is_empty());
        }

        #[test]
        fn grey_prompt_silence_is_struck_without_the_rule() {
            let mut run = Run::shaped(8_000, 10);
            assert_eq!(silent_window(&mut run), vec![(miner(), 1)]);
        }

        #[test]
        fn safe_prompt_silence_is_struck() {
            let mut run = Run::context(64);
            assert_eq!(silent_window(&mut run), vec![(miner(), 1)]);
        }

        /// Request at 100, audit armed at 101, the traced response of `miner()` at 102, then the
        /// window expires on the silent second member `b`.
        fn answered_window(run: &mut Run, b: Hash) -> Vec<(Hash, u32)> {
            run.cohort.push(b);
            let (_, ev) = run.event(true);
            let h0 = Hash::from_bytes([0u8; 32]);
            assert!(run.fold(100, h0, &[], &[]).is_empty());
            assert!(run.fold(101, h0, &[], &[]).is_empty());
            assert!(run.fold(102, h0, &[ev], &[]).is_empty());
            let end = run.window_end();
            run.fold(end + 1, h0, &[], &[])
        }

        #[test]
        fn grey_prompt_silence_is_struck_once_a_member_proved_the_fit() {
            let b = Hash::from_bytes([2u8; 32]);
            let mut run = Run::context(8_000);
            run.positions = Some((500, 510));
            assert_eq!(answered_window(&mut run, b), vec![(b, 1)]);
            assert_eq!(run.ledger.consecutive_misses(&miner()), 0);
        }

        #[test]
        fn grey_prompt_silence_is_excused_when_the_answer_exceeded_the_floor() {
            let b = Hash::from_bytes([2u8; 32]);
            let mut run = Run::context(8_000);
            run.max_tokens = 8_000;
            run.positions = Some((500, 510));
            assert!(answered_window(&mut run, b).is_empty());
            assert_eq!(run.ledger.consecutive_misses(&b), 0);
        }

        #[test]
        fn a_misshaped_answer_proves_nothing() {
            let b = Hash::from_bytes([2u8; 32]);
            let mut run = Run::context(8_000);
            // 3 prompt positions for an 8 000-byte prompt: not an answer.
            assert!(answered_window(&mut run, b).is_empty());
        }

        #[test]
        fn an_early_member_answer_proves_the_fit() {
            let b = Hash::from_bytes([2u8; 32]);
            let mut run = Run::context(8_000);
            run.cohort.push(b);
            run.positions = Some((500, 510));
            let (_, ev) = run.event(true);
            let h0 = Hash::from_bytes([0u8; 32]);
            // the answer lands in the request's own block, before the audit arms
            assert!(run.fold(100, h0, &[ev], &[]).is_empty());
            assert!(run.fold(101, h0, &[], &[]).is_empty());
            assert!(run.ledger.early_shapes.is_empty());
            let end = run.window_end();
            assert_eq!(run.fold(end + 1, h0, &[], &[]), vec![(b, 1)]);
        }

        #[test]
        fn a_proven_fit_survives_the_snapshot() {
            let mut run = Run::context(8_000);
            run.positions = Some((500, 510));
            let (_, ev) = run.event(true);
            let h0 = Hash::from_bytes([0u8; 32]);
            assert!(run.fold(100, h0, &[], &[]).is_empty());
            assert!(run.fold(101, h0, &[], &[]).is_empty());
            assert!(run.fold(102, h0, &[ev], &[]).is_empty());
            assert!(run.ledger.pending.get(&RH).unwrap().fit_proven);
            let bytes = run.ledger.snapshot().to_bytes();
            assert_eq!(bytes[0], super::super::SNAPSHOT_ENCODING_VERSION_CONTEXT);
            let back = ServiceLedgerSnapshot::from_bytes(&bytes).unwrap();
            assert!(back.pending.get(&RH).unwrap().fit_proven);
            assert_eq!(back.to_bytes(), bytes);
        }

        #[test]
        fn valid_opening_closes_the_audit() {
            let mut run = Run::new(true);
            let (deadline, body) = run.until_draw(true, true);
            assert!(deadline > 203);
            let h = Hash::from_bytes([3u8; 32]);
            assert!(run.fold(203, h, &[], &[opening(ESCROW_PK, body)]).is_empty());
            assert!(run.ledger.trace_audits.is_empty());
            assert!(run.fold(deadline + 1, h, &[], &[]).is_empty());
            assert_eq!(run.ledger.consecutive_misses(&miner()), 0);
        }

        fn attention_body() -> Vec<u8> {
            use keryx_verifiable_inference::opening::AttnOpening;
            AttnOpening { response_txid: TXID, ..Default::default() }
            .encode()
        }

        #[test]
        fn a_valid_trace_opening_waits_for_the_attention_opening() {
            let mut run = Run { attention: true, ..Run::new(true) };
            let (deadline, body) = run.until_draw(true, true);
            let h = Hash::from_bytes([3u8; 32]);
            assert!(run.fold(203, h, &[], &[opening(ESCROW_PK, body)]).is_empty());
            assert_eq!(run.ledger.trace_audits.get(&TXID).map(|a| a.pieces), Some(crate::collateral::PIECE_TRACE));
            let bytes = run.ledger.snapshot().to_bytes();
            assert_eq!(bytes[0], crate::collateral::SNAPSHOT_ENCODING_VERSION_ATTN);
            assert_eq!(ServiceLedgerSnapshot::from_bytes(&bytes).unwrap().to_bytes(), bytes);
            assert!(run.fold(deadline, h, &[], &[]).is_empty());
            assert_eq!(run.fold(deadline + 1, h, &[], &[]), vec![(miner(), 1)]);
            assert!(run.ledger.trace_audits.is_empty());
        }

        #[test]
        fn a_bad_attention_opening_strikes_immediately() {
            let mut run = Run { attention: true, ..Run::new(true) };
            run.until_draw(true, true);
            let misses = run.fold(203, Hash::from_bytes([3u8; 32]), &[], &[opening(ESCROW_PK, attention_body())]);
            assert_eq!(misses, vec![(miner(), 2)]);
            assert!(run.ledger.trace_audits.is_empty());
        }

        #[test]
        fn a_bad_attention_opening_enters_the_first_rung_past_the_uniform_gate() {
            let mut run = Run { attention: true, uniform_strikes: true, ..Run::new(true) };
            run.until_draw(true, true);
            let misses = run.fold(203, Hash::from_bytes([3u8; 32]), &[], &[opening(ESCROW_PK, attention_body())]);
            assert_eq!(misses, vec![(miner(), 1)]);
            assert!(run.ledger.trace_audits.is_empty());
        }

        fn phase_body(path: &[u64]) -> Vec<u8> {
            keryx_verifiable_inference::opening::AttnOpening { response_txid: TXID, path: path.to_vec(), partials: vec![path.len() as u8; 4], ..Default::default() }
                .encode()
        }

        type Seen = std::rc::Rc<std::cell::RefCell<Vec<(Vec<u64>, Option<[u8; 32]>, u8)>>>;

        /// Attention phases judged by `step` (by phase) instead of the verifier; returns what each
        /// call saw.
        fn oracle(step: impl Fn(u8) -> Result<keryx_verifiable_inference::chain::AttnStep, &'static str> + 'static) -> Seen {
            let seen: Seen = Default::default();
            let log = seen.clone();
            crate::collateral::ATTN_ORACLE.with(|o| {
                *o.borrow_mut() = Some(Box::new(move |path: &[u64], root: Option<&[u8; 32]>, op: &keryx_verifiable_inference::opening::AttnOpening| {
                    log.borrow_mut().push((path.to_vec(), root.copied(), op.path.len() as u8));
                    step(op.path.len() as u8)
                }))
            });
            seen
        }

        const R0: [u8; 32] = [0x51; 32];
        const R1: [u8; 32] = [0x52; 32];

        const W0: [u16; 4] = [1, 1, 60_000, 1];
        const W1: [u16; 3] = [5, 5, 5];

        fn three_phases(phase: u8) -> Result<keryx_verifiable_inference::chain::AttnStep, &'static str> {
            use keryx_verifiable_inference::chain::AttnStep;
            Ok(match phase {
                0 => AttnStep::Next { root: R0, n: 4, weights: W0.to_vec() },
                1 => AttnStep::Next { root: R1, n: 3, weights: W1.to_vec() },
                _ => AttnStep::Done,
            })
        }

        /// Trace opening and attention phase 0 accepted at 203.
        fn after_phase_0(step: impl Fn(u8) -> Result<keryx_verifiable_inference::chain::AttnStep, &'static str> + 'static) -> (Run, Seen) {
            let seen = oracle(step);
            let mut run = Run { attention: true, ..Run::new(true) };
            let (_, body) = run.until_draw(true, true);
            let h = Hash::from_bytes([3u8; 32]);
            assert!(run.fold(203, h, &[], &[opening(ESCROW_PK, body), opening(ESCROW_PK, phase_body(&[]))]).is_empty());
            (run, seen)
        }

        #[test]
        fn the_child_seed_matches_its_known_answer() {
            let seed = crate::collateral::attn_child_seed(&Hash::from_bytes([1u8; 32]), &[2u8; 32], 1);
            let hex: String = seed.iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(hex, "347b8cd184f5fdf5d3ef1828b99bb28d859b019df6b09ece1ec8167ea62e534b");
        }

        #[test]
        fn an_attention_opening_runs_its_phases_on_drawn_children() {
            use crate::collateral::{AttnProgress, attn_child_seed};
            use keryx_verifiable_inference::attn_blocks::draw_weighted_child;
            let (mut run, seen) = after_phase_0(three_phases);
            let h = Hash::from_bytes([3u8; 32]);
            let progress = |run: &Run| run.ledger.trace_audits.get(&TXID).and_then(|a| a.attn.clone());
            assert_eq!(progress(&run), Some(AttnProgress { path: vec![], root: R0, n: 4, accepted_daa: 203, drawn: false, weights: W0.to_vec() }));
            let (h2, h3) = (Hash::from_bytes([0x61u8; 32]), Hash::from_bytes([0x62u8; 32]));
            let c0 = draw_weighted_child(&attn_child_seed(&h2, &TXID, 0), &W0);
            assert_eq!(run.ledger.awaited_attention_path(&TXID), None, "no child drawn yet");
            assert!(run.fold(250, h, &[], &[opening(ESCROW_PK, phase_body(&[c0]))]).is_empty());
            assert_eq!(seen.borrow().len(), 1, "a phase before its child is drawn is passed over");
            assert!(run.fold(303, h2, &[], &[]).is_empty());
            assert_eq!(run.ledger.awaited_attention_path(&TXID), Some(vec![c0]));
            assert_eq!(progress(&run).map(|p| (p.path, p.drawn)), Some((vec![c0], true)));
            let other = (c0 + 1) % 4;
            let wrong = [phase_body(&[c0, 0]), phase_body(&[]), phase_body(&[other])];
            assert!(run.fold(304, h, &[], &wrong.map(|b| opening(ESCROW_PK, b))).is_empty());
            assert_eq!(seen.borrow().len(), 1, "phases built for another path are passed over");
            assert!(run.fold(305, h, &[], &[opening(ESCROW_PK, phase_body(&[c0]))]).is_empty());
            assert_eq!(progress(&run), Some(AttnProgress { path: vec![c0], root: R1, n: 3, accepted_daa: 305, drawn: false, weights: W1.to_vec() }));
            assert!(run.fold(405, h3, &[], &[]).is_empty());
            let c1 = draw_weighted_child(&attn_child_seed(&h3, &TXID, 1), &W1);
            assert!(run.fold(406, h, &[], &[opening(ESCROW_PK, phase_body(&[c0, c1]))]).is_empty());
            assert!(run.ledger.trace_audits.is_empty(), "the last phase closes the audit");
            assert_eq!(run.ledger.awaited_attention_path(&TXID), None);
            assert_eq!(*seen.borrow(), vec![(vec![], None, 0), (vec![c0], Some(R0), 1), (vec![c0, c1], Some(R1), 2)]);
            assert_eq!(run.ledger.consecutive_misses(&miner()), 0);
        }

        #[test]
        fn a_trace_opening_after_phase_0_keeps_the_attention_progress() {
            use crate::collateral::attn_child_seed;
            use keryx_verifiable_inference::attn_blocks::draw_weighted_child;
            for same_block in [true, false] {
                let seen = oracle(three_phases);
                let mut run = Run { attention: true, ..Run::new(true) };
                let (_, trace) = run.until_draw(true, true);
                let h = Hash::from_bytes([3u8; 32]);
                if same_block {
                    assert!(run.fold(203, h, &[], &[opening(ESCROW_PK, phase_body(&[])), opening(ESCROW_PK, trace)]).is_empty());
                } else {
                    assert!(run.fold(203, h, &[], &[opening(ESCROW_PK, phase_body(&[]))]).is_empty());
                    assert!(run.fold(250, h, &[], &[opening(ESCROW_PK, trace)]).is_empty());
                }
                assert_eq!(run.ledger.trace_audits.get(&TXID).map(|a| a.pieces), Some(crate::collateral::PIECE_TRACE));
                assert_eq!(run.ledger.trace_audits.get(&TXID).and_then(|a| a.attn.as_ref().map(|p| (p.root, p.n))), Some((R0, 4)));
                assert_eq!(run.ledger.awaited_attention_path(&TXID), None, "phase 0 is not awaited again");
                assert!(run.fold(260, h, &[], &[opening(ESCROW_PK, phase_body(&[]))]).is_empty());
                assert_eq!(seen.borrow().len(), 1, "a replayed phase 0 is passed over");
                let (h2, h3) = (Hash::from_bytes([0x61u8; 32]), Hash::from_bytes([0x62u8; 32]));
                assert!(run.fold(303, h2, &[], &[]).is_empty());
                let c0 = draw_weighted_child(&attn_child_seed(&h2, &TXID, 0), &W0);
                assert_eq!(run.ledger.awaited_attention_path(&TXID), Some(vec![c0]));
                assert!(run.fold(305, h, &[], &[opening(ESCROW_PK, phase_body(&[c0]))]).is_empty());
                assert!(run.fold(405, h3, &[], &[]).is_empty());
                let c1 = draw_weighted_child(&attn_child_seed(&h3, &TXID, 1), &W1);
                assert!(run.fold(406, h, &[], &[opening(ESCROW_PK, phase_body(&[c0, c1]))]).is_empty());
                assert!(run.ledger.trace_audits.is_empty(), "same block {same_block}");
                assert_eq!(run.ledger.consecutive_misses(&miner()), 0);
            }
        }

        #[test]
        fn phase_0_is_awaited_once_the_response_is_drawn() {
            let mut run = Run { attention: true, ..Run::new(true) };
            assert_eq!(run.ledger.awaited_attention_path(&TXID), None);
            run.until_draw(true, true);
            assert_eq!(run.ledger.awaited_attention_path(&TXID), Some(vec![]));
        }

        #[test]
        fn a_failed_attention_phase_strikes_immediately() {
            let (mut run, _) = after_phase_0(|phase| if phase == 0 { three_phases(0) } else { Err("attention point") });
            let h = Hash::from_bytes([3u8; 32]);
            assert!(run.fold(303, h, &[], &[]).is_empty());
            let path = run.ledger.trace_audits.get(&TXID).and_then(|a| a.attn.clone()).unwrap().path;
            assert_eq!(run.fold(304, h, &[], &[opening(ESCROW_PK, phase_body(&path))]), vec![(miner(), 2)]);
            assert!(run.ledger.trace_audits.is_empty());
        }

        #[test]
        fn the_attention_phase_window_scales_with_the_replay() {
            assert_eq!(crate::collateral::attn_phase_window_daa(0, 0, 0, 0, Lineup::H18), 3_000);
            assert_eq!(crate::collateral::attn_phase_window_daa(2, 1_000, 30_000, 30_900, Lineup::H18), 7_800);
            assert_eq!(crate::collateral::attn_phase_window_daa(4, 8_000, 0, 5_000, Lineup::H18), 19_384);
            assert_eq!(crate::collateral::attn_phase_window_daa(3, 100, 2_000, 9_000, Lineup::H18), 3_500);
            assert_eq!(crate::collateral::attn_phase_window_daa(4, u32::MAX, u32::MAX, u32::MAX, Lineup::H18), 16_107);
            assert_eq!(crate::collateral::attn_first_prompt_daa(30_000), 9_000);
            assert_eq!(crate::collateral::attn_first_prompt_daa(u32::MAX), 39_321);
        }

        #[test]
        fn a_missing_attention_phase_strikes_after_its_window() {
            use crate::collateral::{TRACE_SEED_DELAY_DAA, attn_phase_window_daa};
            let (mut run, _) = after_phase_0(three_phases);
            let deadline = run.deadline();
            assert!(deadline >= 203 + TRACE_SEED_DELAY_DAA + attn_phase_window_daa(0, 0, 0, 0, Lineup::H14));
            let h = Hash::from_bytes([3u8; 32]);
            assert!(run.fold(deadline, h, &[], &[]).is_empty());
            assert_eq!(run.fold(deadline + 1, h, &[], &[]), vec![(miner(), 1)]);
            assert!(run.ledger.trace_audits.is_empty());
        }

        #[test]
        fn attention_progress_survives_the_snapshot_and_malformed_sections_are_refused() {
            let (mut run, _) = after_phase_0(three_phases);
            let check = |run: &Run| {
                let bytes = run.ledger.snapshot().to_bytes();
                assert_eq!(bytes[0], crate::collateral::SNAPSHOT_ENCODING_VERSION_PHASES);
                let back = ServiceLedgerSnapshot::from_bytes(&bytes).unwrap();
                assert_eq!(back.trace_audits.get(&TXID).and_then(|a| a.attn.clone()), run.ledger.trace_audits.get(&TXID).and_then(|a| a.attn.clone()));
                assert_eq!(back.to_bytes(), bytes);
                bytes
            };
            let bytes = check(&run);
            let n = bytes.len();
            let mut undrawn_with_flag = bytes.clone();
            undrawn_with_flag[n - 9] = 1;
            assert!(ServiceLedgerSnapshot::from_bytes(&undrawn_with_flag).is_err());
            let mut bad_flag = bytes.clone();
            bad_flag[n - 9] = 2;
            assert!(ServiceLedgerSnapshot::from_bytes(&bad_flag).is_err());
            let mut childless = bytes.clone();
            childless[n - 25..n - 17].copy_from_slice(&0u64.to_le_bytes());
            assert!(ServiceLedgerSnapshot::from_bytes(&childless).is_err());
            let mut weightless = bytes.clone();
            weightless[n - 2..].copy_from_slice(&0u16.to_le_bytes());
            assert!(ServiceLedgerSnapshot::from_bytes(&weightless).is_err());
            let mut huge = bytes.clone();
            huge[n - 25..n - 17].copy_from_slice(&u64::MAX.to_le_bytes());
            assert!(ServiceLedgerSnapshot::from_bytes(&huge).is_err());
            assert!(ServiceLedgerSnapshot::from_bytes(&childless).is_err());
            assert!(run.fold(303, Hash::from_bytes([0x61u8; 32]), &[], &[]).is_empty());
            let drawn = check(&run);
            let n = drawn.len();
            let mut out_of_range = drawn.clone();
            out_of_range[n - 65..n - 57].copy_from_slice(&4u64.to_le_bytes());
            assert!(ServiceLedgerSnapshot::from_bytes(&out_of_range).is_err());
        }

        #[test]
        fn a_recurrent_opening_is_passed_over_without_its_rule() {
            use keryx_verifiable_inference::opening::RecurOpening;
            let mut run = Run { attention: true, ..Run::new(true) };
            run.until_draw(true, true);
            let body = RecurOpening { response_txid: TXID, ..Default::default() }.encode();
            assert!(run.fold(203, Hash::from_bytes([3u8; 32]), &[], &[opening(ESCROW_PK, body)]).is_empty());
            assert_eq!(run.ledger.trace_audits.get(&TXID).map(|a| a.pieces), Some(0));
        }

        #[test]
        fn pieces_follow_the_rules() {
            use crate::collateral::{PIECE_ATTN, PIECE_RECUR, PIECE_RESID, PIECE_TRACE, required_pieces};
            use crate::config::params::trace_rules;
            assert_eq!(required_pieces(None), PIECE_TRACE);
            assert_eq!(required_pieces(trace_rules(1, true, true, false, false, Lineup::H14).as_ref()), PIECE_TRACE);
            assert_eq!(required_pieces(trace_rules(1, true, true, true, false, Lineup::H14).as_ref()), PIECE_TRACE | PIECE_RESID);
            assert_eq!(
                required_pieces(trace_rules(1, true, true, true, true, Lineup::H14).as_ref()),
                PIECE_TRACE | PIECE_ATTN | PIECE_RESID
            );
            assert_eq!(
                required_pieces(trace_rules(0, true, true, true, true, Lineup::H14).as_ref()),
                PIECE_TRACE | PIECE_ATTN | PIECE_RECUR | PIECE_RESID
            );
            assert_eq!(
                required_pieces(trace_rules(4, true, true, true, true, Lineup::H14).as_ref()),
                PIECE_TRACE | PIECE_ATTN | PIECE_RECUR | PIECE_RESID
            );            assert_eq!(
                required_pieces(trace_rules(0, true, true, true, true, Lineup::H18).as_ref()),
                PIECE_TRACE | PIECE_ATTN | PIECE_RECUR | PIECE_RESID | crate::collateral::PIECE_DECISION
            );
            assert_eq!(
                required_pieces(trace_rules(1, true, true, true, true, Lineup::H18).as_ref()),
                PIECE_TRACE | PIECE_ATTN | PIECE_RECUR | PIECE_RESID | crate::collateral::PIECE_DECISION
            );
            let mut sparse = trace_rules(1, true, true, true, true, Lineup::H18).unwrap();
            sparse.decision = None;
            sparse.chain.as_mut().unwrap().n_sel = 1;
            assert_eq!(required_pieces(Some(&sparse)), PIECE_TRACE | PIECE_ATTN | PIECE_RECUR | PIECE_RESID | crate::collateral::PIECE_SEL);
            sparse.chain.as_mut().unwrap().n_comp = 4;
            assert_eq!(required_pieces(Some(&sparse)) & crate::collateral::PIECE_COMP, crate::collateral::PIECE_COMP);
            sparse.chain.as_mut().unwrap().n_engram = 2;
            assert_eq!(required_pieces(Some(&sparse)) & crate::collateral::PIECE_ENGRAM, crate::collateral::PIECE_ENGRAM);
            let eng = keryx_verifiable_inference::opening::EngramOpening::default().encode();
            assert_eq!(crate::collateral::opening_body_piece(&eng), crate::collateral::PIECE_ENGRAM);
            let comp = keryx_verifiable_inference::opening::CompOpeningPoint::default().encode();
            assert_eq!(crate::collateral::opening_body_piece(&comp), crate::collateral::PIECE_COMP);
            let body = keryx_verifiable_inference::opening::SelOpeningPoint::default().encode();
            assert_eq!(crate::collateral::opening_body_piece(&body), crate::collateral::PIECE_SEL);
        }

        #[test]
        fn a_trace_opening_carries_the_root_halves_under_the_attention_rules() {
            use crate::collateral::{TraceAudit, resid_opening_valid, trace_opening_valid};
            use crate::config::params::trace_rules;
            use keryx_verifiable_inference::draw::POINTS;
            use keryx_verifiable_inference::opening::{EntryOpening, LeafChunk, LinkOpening, Opening, Point, PrefixPoint, ResidAdd, ResidOpening, ResidPoint, ResidSrc};
            let (pos_root, seq_root) = ([0x11u8; 32], [0x22u8; 32]);
            let audit = TraceAudit {
                request_hash: RH,
                responder: miner(),
                escrow_pubkey: ESCROW_PK,
                trace_root: keryx_verifiable_inference::seq::trace_root(&pos_root, &seq_root),
                n_prompt: 4,
                n_pos: 9,
                accepted_daa: 0,
                tier: 1,
                max_tokens: 16,
                identities: vec![miner()],
                seed: Some([9; 32]),
                deadline_daa: 0,
                pieces: 0,
                attn: None,
                trace_parts: 0,
                sel_parts: 0,
                chain_start: 0,
                answer_root: None,
            };
            let resid = ResidPoint {
                n_ubatch: 1,
                tok: 0,
                pos_path: vec![],
                meta_path: vec![],
                layer: EntryOpening::default(),
                product: EntryOpening::default(),
                dst: LeafChunk::default(),
                src: ResidSrc::Chunk(LeafChunk::default()),
                add: ResidAdd::Chunk(LeafChunk::default()),
            };
            let body = |roots: Option<([u8; 32], [u8; 32])>, resid: Option<ResidPoint>| {
                Opening {
                    response_txid: TXID,
                    points: vec![Point::default(); POINTS as usize],
                    prefix: Some(PrefixPoint::default()),
                    links: vec![(0, LinkOpening::None); POINTS as usize],
                    experts: vec![None; POINTS as usize],
                    resid,
                    roots,
                }
                .encode()
            };
            let (with, without) = (
                trace_rules(1, true, true, true, true, Lineup::H14).unwrap(),
                trace_rules(1, true, true, true, false, Lineup::H14).unwrap(),
            );
            let check = |r, roots| trace_opening_valid(r, &audit, &[9; 32], &TXID, &body(roots, None));
            assert_eq!(check(&with, None), Err("sequence root missing"));
            assert_eq!(check(&with, Some(([0x12; 32], seq_root))), Err("trace root split"));
            assert_eq!(check(&with, Some((pos_root, seq_root))), Err("point 0"));
            assert_eq!(check(&without, Some((pos_root, seq_root))), Err("sequence root before its rule"));
            let inline = body(Some((pos_root, seq_root)), Some(resid.clone()));
            assert_eq!(trace_opening_valid(&with, &audit, &[9; 32], &TXID, &inline), Err("residual point in the trace piece"));

            let piece = |roots| ResidOpening { response_txid: TXID, roots, resid: resid.clone(), feed: Default::default(), expert: None }.encode();
            let check = |r, roots| resid_opening_valid(r, &audit, &[9; 32], &TXID, &piece(roots));
            assert_eq!(check(&with, None), Err("sequence root missing"));
            assert_eq!(check(&with, Some(([0x12; 32], seq_root))), Err("trace root split"));
            assert_eq!(check(&with, Some((pos_root, seq_root))), Err("residual point"));
            assert_eq!(check(&without, Some((pos_root, seq_root))), Err("sequence root before its rule"));
            assert_eq!(resid_opening_valid(&with, &audit, &[9; 32], &[0x33; 32], &piece(Some((pos_root, seq_root)))), Err("response id mismatch"));
            assert_eq!(resid_opening_valid(&with, &audit, &[9; 32], &TXID, &inline), Err("malformed residual body"));
        }

        #[test]
        fn an_attention_opening_is_passed_over_without_its_rule() {
            let mut run = Run::new(true);
            let (deadline, body) = run.until_draw(true, true);
            let h = Hash::from_bytes([3u8; 32]);
            assert!(run.fold(203, h, &[], &[opening(ESCROW_PK, attention_body())]).is_empty());
            assert_eq!(run.ledger.trace_audits.get(&TXID).map(|a| a.pieces), Some(0));
            assert!(run.fold(204, h, &[], &[opening(ESCROW_PK, body)]).is_empty());
            assert!(run.ledger.trace_audits.is_empty());
            assert!(run.fold(deadline + 1, h, &[], &[]).is_empty());
            assert_eq!(run.ledger.consecutive_misses(&miner()), 0);
        }

        /// A stage-2 audit over the synthetic chain tier, drawn at 202: the ledger, the trace and
        /// residual piece bodies, and a fold over that ledger.
        struct Stage2 {
            ledger: ServiceLedger,
            tier: keryx_verifiable_inference::chainkit::Tier,
            trace: keryx_verifiable_inference::chainkit::Trace,
            seed: [u8; 32],
            parts: bool,
        }

        impl Stage2 {
            fn drawn() -> Self {
                use keryx_verifiable_inference::{chain::STAGE_CHAIN, chainkit::{Tier, VOCAB}, prefix::PREFIX_LEN};
                let tier = Tier::new();
                let mut tokens: Vec<u32> = RH.iter().map(|&b| b as u32).collect();
                tokens.extend((0..8u32).map(|i| (i * 37 + 5) % VOCAB as u32));
                let trace = tier.trace(&tokens, PREFIX_LEN);
                let ev = TraceResponseEvent {
                    response_txid: TXID,
                    request_hash: RH,
                    responder: miner(),
                    escrow_pubkey: ESCROW_PK,
                    trace_root: trace.trace_root,
                    n_prompt: trace.n_prompt,
                    n_pos: trace.positions.len() as u32,
                    answer_len: 0,
                    stage: STAGE_CHAIN,
                    tokens: true,
                    tokens_root: None,
                };
                let mut run = Self { ledger: ServiceLedger::default(), tier, trace, seed: [0; 32], parts: false };
                let h0 = Hash::from_bytes([0u8; 32]);
                assert!(run.fold(100, h0, &[], &[]).0.is_empty());
                assert!(run.fold(102, h0, &[ev], &[]).0.is_empty());
                let ch = Hash::from_bytes([9u8; 32]);
                assert!(run.fold(202, ch, &[], &[]).0.is_empty());
                run.seed = trace_seed(&ch, &TXID);
                run
            }

            fn fold(&mut self, daa: u64, chain: Hash, responses: &[TraceResponseEvent], openings: &[TraceOpeningEvent]) -> (Vec<(Hash, u32)>, Vec<Option<&'static str>>) {
                let rules = TraceRules {
                    ctx: self.tier.tier(),
                    prefix: Some(self.tier.prefix_ctx(0)),
                    chain: Some(self.tier.chain_ctx()),
                    audit_all: true,
                    attention: false,
                    decision: None,
                    chain_parts: self.parts,
                };
                let tier = |t: u8, _at: u64| (t == 0).then(|| rules.clone());
                let lens = [(RH, 0)];
                let tr = TraceInputs {
                    chain_hash: chain,
                    responses,
                    openings,
                    tier: &tier,
                    prompt_lens: &lens,
                    shape: false,
                    sanction: false,
                    context: false,
                    draw: false,
                    window_v3: false,
                    dedup: false,
                    seed_bind: false,
                    service_draw: None,
                    control: &[],
                    split_prompts: &[],
                    prompt_parts: &[],
                    prompt_tokens: &[],
                    key_requests: &[],
                    named: &[],
                    key_releases: &[],
                    key_release_valid: &|_, _| false,
                    untraced_silence: false,
                    own_shape: false,
                    one_miss: false,
                    uniform_strikes: false,
                    audit_queue: false,
                };
                let resp: Vec<([u8; 32], Option<Hash>)> = responses.iter().map(|e| (e.request_hash, Some(e.responder))).collect();
                let req: Vec<([u8; 32], u8, u32)> = if daa == 100 { vec![(RH, 0, 256)] } else { vec![] };
                let outcome = self.ledger.on_chain_block_with_traces(daa, &req, &[], &[], &resp, &[], &[], &tr, |_| true, |_| vec![(miner(), miner())]);
                (outcome.misses.iter().map(|m| (m.miner, m.consecutive_misses)).collect(), outcome.verdicts.iter().map(|v| v.cause).collect())
            }

            fn trace_body(&self) -> Vec<u8> {
                use keryx_verifiable_inference::opening::Opening;
                let (points, links): (Vec<_>, Vec<_>) = (0..draw::POINTS)
                    .map(|i| {
                        let (p, tok, link) = self.tier.open_point(&self.trace, &self.seed, i);
                        (p, (tok, link))
                    })
                    .unzip();
                let prefix = Some(self.tier.open_prefix(&self.trace, &self.seed, 0));
                Opening { response_txid: TXID, points, prefix, experts: vec![None; links.len()], links, resid: None, roots: None }.encode()
            }

            /// Trace piece in two parts: point 0, then point 1 with the prefix point.
            fn part_bodies(&self, tamper: bool) -> [Vec<u8>; 2] {
                use keryx_verifiable_inference::opening::{ChainPart, PartPoint};
                let point = |i: u32| {
                    let (mut p, tok, link) = self.tier.open_point(&self.trace, &self.seed, i);
                    if tamper && i == 1 {
                        p.x[0] ^= 1;
                    }
                    PartPoint { index: i as u8, half: keryx_verifiable_inference::opening::HALF_WHOLE, point: p, tok, link, experts: None }
                };
                let prefix = Some(self.tier.open_prefix(&self.trace, &self.seed, 0));
                let a = ChainPart { response_txid: TXID, roots: None, points: vec![point(0)], prefix: None };
                let b = ChainPart { response_txid: TXID, roots: None, points: vec![point(1)], prefix };
                [a.encode(), b.encode()]
            }

            /// Trace piece in three parts: point 0 whole, the weight rows of point 1, then the link
            /// of point 1 with the prefix point.
            fn half_bodies(&self, tamper_link: bool) -> [Vec<u8>; 3] {
                use keryx_verifiable_inference::opening::{ChainPart, LinkOpening, PartPoint, Point, HALF_LINK, HALF_PRODUCT, HALF_WHOLE};
                let (p0, tok0, link0) = self.tier.open_point(&self.trace, &self.seed, 0);
                let (p1, tok1, link1) = self.tier.open_point(&self.trace, &self.seed, 1);
                let mut input = Point { rows: Vec::new(), bias: None, ..p1.clone() };
                if tamper_link {
                    input.x[0] ^= 1;
                }
                let part = |points: Vec<PartPoint>, prefix| ChainPart { response_txid: TXID, roots: None, points, prefix }.encode();
                [
                    part(vec![PartPoint { index: 0, half: HALF_WHOLE, point: p0, tok: tok0, link: link0, experts: None }], None),
                    part(vec![PartPoint { index: 1, half: HALF_PRODUCT, point: p1, tok: tok1, link: LinkOpening::None, experts: None }], None),
                    part(
                        vec![PartPoint { index: 1, half: HALF_LINK, point: input, tok: tok1, link: link1, experts: None }],
                        Some(self.tier.open_prefix(&self.trace, &self.seed, 0)),
                    ),
                ]
            }

            fn resid_body(&self, tamper: bool) -> Vec<u8> {
                let mut r = self.tier.open_resid_piece(&self.trace, &self.seed);
                r.response_txid = TXID;
                if tamper {
                    r.feed.x[0] ^= 1;
                }
                r.encode()
            }

            fn pieces(&self) -> Option<u8> {
                self.ledger.trace_audits.get(&TXID).map(|a| a.pieces)
            }
        }

        #[test]
        fn a_stage2_audit_closes_with_both_pieces_in_either_order() {
            use crate::collateral::{PIECE_RESID, PIECE_TRACE};
            let h = Hash::from_bytes([3u8; 32]);
            let mut run = Stage2::drawn();
            let (misses, verdicts) = run.fold(203, h, &[], &[opening(ESCROW_PK, run.resid_body(false))]);
            assert!(misses.is_empty() && verdicts.is_empty());
            assert_eq!(run.pieces(), Some(PIECE_RESID));
            let (misses, verdicts) = run.fold(204, h, &[], &[opening(ESCROW_PK, run.trace_body())]);
            assert!(misses.is_empty(), "{misses:?}");
            assert_eq!(verdicts, vec![None]);
            assert!(run.ledger.trace_audits.is_empty());

            let mut run = Stage2::drawn();
            let (misses, _) = run.fold(203, h, &[], &[opening(ESCROW_PK, run.trace_body())]);
            assert!(misses.is_empty());
            assert_eq!(run.pieces(), Some(PIECE_TRACE));
            let (misses, verdicts) = run.fold(204, h, &[], &[opening(ESCROW_PK, run.resid_body(false))]);
            assert!(misses.is_empty() && verdicts == vec![None]);
            assert!(run.ledger.trace_audits.is_empty());
        }

        #[test]
        fn a_stage2_trace_piece_in_parts_closes_the_audit_in_any_order() {
            use crate::collateral::{PIECE_RESID, PIECE_TRACE};
            let h = Hash::from_bytes([3u8; 32]);
            for order in [[0usize, 1], [1, 0]] {
                let mut run = Stage2::drawn();
                run.parts = true;
                let parts = run.part_bodies(false);
                let (misses, verdicts) = run.fold(203, h, &[], &[opening(ESCROW_PK, parts[order[0]].clone())]);
                assert!(misses.is_empty() && verdicts.is_empty());
                assert_eq!(run.pieces(), Some(0));
                let (misses, verdicts) = run.fold(204, h, &[], &[opening(ESCROW_PK, parts[order[0]].clone())]);
                assert!(misses.is_empty() && verdicts.is_empty(), "a repeated part is ignored");
                let (misses, verdicts) = run.fold(205, h, &[], &[opening(ESCROW_PK, parts[order[1]].clone())]);
                assert!(misses.is_empty() && verdicts.is_empty());
                assert_eq!(run.pieces(), Some(PIECE_TRACE));
                let (misses, verdicts) = run.fold(206, h, &[], &[opening(ESCROW_PK, run.resid_body(false))]);
                assert!(misses.is_empty(), "{misses:?}");
                assert_eq!(verdicts, vec![None]);
                assert!(run.ledger.trace_audits.is_empty());
            }

            let mut run = Stage2::drawn();
            run.parts = true;
            assert!(run.fold(203, h, &[], &[opening(ESCROW_PK, run.resid_body(false))]).0.is_empty());
            assert_eq!(run.pieces(), Some(PIECE_RESID));
            let parts = run.part_bodies(false);
            let (misses, verdicts) = run.fold(204, h, &[], &[opening(ESCROW_PK, parts[0].clone()), opening(ESCROW_PK, parts[1].clone())]);
            assert!(misses.is_empty() && verdicts == vec![None]);
            assert!(run.ledger.trace_audits.is_empty());
        }

        #[test]
        fn a_point_in_two_halves_closes_the_trace_piece_and_a_forged_half_strikes() {
            use crate::collateral::PIECE_TRACE;
            let h = Hash::from_bytes([3u8; 32]);
            let mut run = Stage2::drawn();
            run.parts = true;
            let parts = run.half_bodies(false);
            for (k, b) in [2usize, 0, 1].into_iter().enumerate() {
                let (misses, verdicts) = run.fold(203 + k as u64, h, &[], &[opening(ESCROW_PK, parts[b].clone())]);
                assert!(misses.is_empty() && verdicts.is_empty(), "part {b}: {verdicts:?}");
            }
            assert_eq!(run.pieces(), Some(PIECE_TRACE));

            let mut run = Stage2::drawn();
            run.parts = true;
            let parts = run.half_bodies(true);
            assert!(run.fold(203, h, &[], &[opening(ESCROW_PK, parts[1].clone())]).0.is_empty());
            let (misses, verdicts) = run.fold(204, h, &[], &[opening(ESCROW_PK, parts[2].clone())]);
            assert_eq!(verdicts, vec![Some("point 1")]);
            assert_eq!(misses.iter().map(|m| m.0).collect::<Vec<_>>(), vec![miner()]);
        }

        #[test]
        fn trace_parts_proven_before_a_snapshot_survive_its_round_trip() {
            use crate::collateral::{ServiceLedgerSnapshot, PIECE_TRACE};
            let h = Hash::from_bytes([3u8; 32]);
            let mut run = Stage2::drawn();
            run.parts = true;
            let parts = run.part_bodies(false);
            assert!(run.fold(203, h, &[], &[opening(ESCROW_PK, parts[0].clone())]).0.is_empty());
            let bytes = run.ledger.snapshot().to_bytes();
            let snap = ServiceLedgerSnapshot::from_bytes(&bytes).unwrap();
            assert_eq!(snap.to_bytes(), bytes);
            let mut restored = ServiceLedger::default();
            restored.restore_snapshot(&snap);
            assert_eq!(restored.trace_audits.get(&TXID).map(|a| a.trace_parts), run.ledger.trace_audits.get(&TXID).map(|a| a.trace_parts));
            run.ledger = restored;
            let (misses, verdicts) = run.fold(204, h, &[], &[opening(ESCROW_PK, parts[0].clone())]);
            assert!(misses.is_empty() && verdicts.is_empty(), "a part proven before the snapshot is still ignored");
            assert!(run.fold(205, h, &[], &[opening(ESCROW_PK, parts[1].clone())]).0.is_empty());
            assert_eq!(run.pieces(), Some(PIECE_TRACE));

            let mut bad = bytes.clone();
            *bad.last_mut().unwrap() = crate::collateral::TRACE_PARTS_ALL;
            assert!(ServiceLedgerSnapshot::from_bytes(&bad).is_err());
        }

        #[test]
        fn selection_halves_proven_before_a_snapshot_survive_its_round_trip() {
            use crate::collateral::ServiceLedgerSnapshot;
            let h = Hash::from_bytes([3u8; 32]);
            let mut run = Stage2::drawn();
            run.parts = true;
            let parts = run.part_bodies(false);
            assert!(run.fold(203, h, &[], &[opening(ESCROW_PK, parts[0].clone())]).0.is_empty());
            assert_eq!(run.ledger.snapshot().to_bytes()[0], 16);
            run.ledger.trace_audits.get_mut(&TXID).unwrap().sel_parts = 1;
            let bytes = run.ledger.snapshot().to_bytes();
            assert_eq!(bytes[0], 17);
            let snap = ServiceLedgerSnapshot::from_bytes(&bytes).unwrap();
            assert_eq!(snap.to_bytes(), bytes);
            let mut restored = ServiceLedger::default();
            restored.restore_snapshot(&snap);
            let a = restored.trace_audits.get(&TXID).unwrap();
            assert_eq!((a.trace_parts, a.sel_parts), (run.ledger.trace_audits[&TXID].trace_parts, 1));
            assert_eq!(restored.awaited_sel_parts(&TXID), Some(1));
            let mut bad = bytes.clone();
            *bad.last_mut().unwrap() = 3;
            assert!(ServiceLedgerSnapshot::from_bytes(&bad).is_err());
        }

        #[test]
        fn a_trace_part_is_ignored_before_its_rule_and_a_forged_one_strikes() {
            let h = Hash::from_bytes([3u8; 32]);
            let mut run = Stage2::drawn();
            let parts = run.part_bodies(false);
            let (misses, verdicts) = run.fold(203, h, &[], &[opening(ESCROW_PK, parts[0].clone()), opening(ESCROW_PK, parts[1].clone())]);
            assert!(misses.is_empty() && verdicts.is_empty());
            assert_eq!(run.ledger.trace_audits.get(&TXID).map(|a| (a.pieces, a.trace_parts)), Some((0, 0)));

            let mut run = Stage2::drawn();
            run.parts = true;
            let parts = run.part_bodies(true);
            assert!(run.fold(203, h, &[], &[opening(ESCROW_PK, parts[0].clone())]).0.is_empty());
            let (misses, verdicts) = run.fold(204, h, &[], &[opening(ESCROW_PK, parts[1].clone())]);
            assert_eq!(verdicts, vec![Some("point 1")]);
            assert_eq!(misses.iter().map(|m| m.0).collect::<Vec<_>>(), vec![miner()]);
            assert!(run.ledger.trace_audits.is_empty());
        }

        #[test]
        fn a_stage2_audit_missing_or_failing_its_residual_piece_strikes() {
            let h = Hash::from_bytes([3u8; 32]);
            let mut run = Stage2::drawn();
            let deadline = run.ledger.trace_audits.get(&TXID).unwrap().deadline_daa;
            assert!(run.fold(203, h, &[], &[opening(ESCROW_PK, run.trace_body())]).0.is_empty());
            let (misses, _) = run.fold(deadline + 1, h, &[], &[]);
            assert_eq!(misses.iter().map(|m| m.0).collect::<Vec<_>>(), vec![miner()], "the trace piece alone does not close the audit");

            let mut run = Stage2::drawn();
            let (misses, verdicts) = run.fold(203, h, &[], &[opening(ESCROW_PK, run.resid_body(true))]);
            assert_eq!(verdicts, vec![Some("residual point")]);
            assert_eq!(misses.iter().map(|m| m.0).collect::<Vec<_>>(), vec![miner()]);
            assert!(run.ledger.trace_audits.is_empty());
        }

        #[test]
        fn fraudulent_opening_slashes_immediately() {
            let mut run = Run::new(true);
            let (_, body) = run.until_draw(false, true);
            let misses = run.fold(203, Hash::from_bytes([3u8; 32]), &[], &[opening(ESCROW_PK, body)]);
            assert_eq!(misses, vec![(miner(), 2)]);
            assert!(run.ledger.trace_audits.is_empty());
        }

        /// Two chain blocks that both draw `TXID`, an honest response, and the ledger before the
        /// draw (accepted at 102, drawn at 202).
        fn reorged_draw(run: &mut Run) -> (Response, Hash, Hash, ServiceLedger) {
            let (r, ev) = run.event(true);
            let h0 = Hash::from_bytes([0u8; 32]);
            assert!(run.fold(100, h0, &[], &[]).is_empty());
            assert!(run.fold(102, h0, &[ev], &[]).is_empty());
            let mut drawn = (0u64..)
                .map(|i| {
                    let mut b = [0u8; 32];
                    b[..8].copy_from_slice(&i.to_le_bytes());
                    Hash::from_bytes(b)
                })
                .filter(|h| draw::audited(&trace_seed(h, &TXID)));
            let (block_a, block_b) = (drawn.next().unwrap(), drawn.next().unwrap());
            (r, block_a, block_b, run.ledger.clone())
        }

        fn seeded_body(run: &Run, r: &Response, built_for: &Hash, named: &Hash) -> Vec<u8> {
            keryx_verifiable_inference::opening::seeded(&run.model.open(r, TXID, &trace_seed(built_for, &TXID)).encode(), &named.as_bytes())
                .unwrap()
        }

        #[test]
        fn unseeded_opening_judged_after_its_seed_block_left_the_chain_strikes() {
            let mut run = Run::new(true);
            let (r, block_a, block_b, fork) = reorged_draw(&mut run);
            assert!(run.fold(202, block_a, &[], &[]).is_empty());
            let body = run.model.open(&r, TXID, &trace_seed(&block_a, &TXID)).encode();

            run.ledger = fork;
            assert!(run.fold(202, block_b, &[], &[]).is_empty());
            assert_eq!(run.ledger.awaited_opening_key(&TXID), Some(ESCROW_PK));
            let mut verdicts = Vec::new();
            let misses = run.fold_with_verdicts(203, Hash::from_bytes([3u8; 32]), &[], &[opening(ESCROW_PK, body)], &mut verdicts);
            assert!(matches!(verdicts[..], [Some(_)]), "{verdicts:?}");
            assert_eq!(misses, vec![(miner(), 2)]);
            assert_eq!(run.ledger.awaited_opening_key(&TXID), None);
        }

        #[test]
        fn seeded_opening_of_a_seed_block_that_left_the_chain_waits_for_the_one_of_the_chain() {
            let mut run = Run { seed_bind: true, ..Run::new(true) };
            let (r, block_a, block_b, fork) = reorged_draw(&mut run);
            assert!(run.fold(202, block_a, &[], &[]).is_empty());
            let stale = seeded_body(&run, &r, &block_a, &block_a);

            run.ledger = fork;
            assert!(run.fold(202, block_b, &[], &[]).is_empty());
            let mut verdicts = Vec::new();
            let misses = run.fold_with_verdicts(203, Hash::from_bytes([3u8; 32]), &[], &[opening(ESCROW_PK, stale)], &mut verdicts);
            assert!(verdicts.is_empty(), "{verdicts:?}");
            assert!(misses.is_empty());
            assert_eq!(run.ledger.awaited_opening_key(&TXID), Some(ESCROW_PK));

            let fresh = seeded_body(&run, &r, &block_b, &block_b);
            let misses = run.fold_with_verdicts(204, Hash::from_bytes([4u8; 32]), &[], &[opening(ESCROW_PK, fresh)], &mut verdicts);
            assert_eq!(verdicts, vec![None]);
            assert!(misses.is_empty());
            assert_eq!(run.ledger.awaited_opening_key(&TXID), None);
        }

        #[test]
        fn seeded_opening_before_its_rule_is_passed_over() {
            let mut run = Run::new(true);
            let (r, block_a, _, _) = reorged_draw(&mut run);
            assert!(run.fold(202, block_a, &[], &[]).is_empty());
            let body = seeded_body(&run, &r, &block_a, &block_a);
            let mut verdicts = Vec::new();
            let misses = run.fold_with_verdicts(203, Hash::from_bytes([3u8; 32]), &[], &[opening(ESCROW_PK, body)], &mut verdicts);
            assert!(verdicts.is_empty(), "{verdicts:?}");
            assert!(misses.is_empty());
            assert_eq!(run.ledger.awaited_opening_key(&TXID), Some(ESCROW_PK));
        }

        #[test]
        fn seeded_opening_naming_the_seed_block_is_judged_on_its_points() {
            let mut run = Run { seed_bind: true, ..Run::new(true) };
            let (r, block_a, block_b, _) = reorged_draw(&mut run);
            assert!(run.fold(202, block_b, &[], &[]).is_empty());
            let forged = seeded_body(&run, &r, &block_a, &block_b);
            let mut verdicts = Vec::new();
            let misses = run.fold_with_verdicts(203, Hash::from_bytes([3u8; 32]), &[], &[opening(ESCROW_PK, forged)], &mut verdicts);
            assert!(matches!(verdicts[..], [Some(_)]), "{verdicts:?}");
            assert_eq!(misses, vec![(miner(), 2)]);
            assert_eq!(run.ledger.awaited_opening_key(&TXID), None);
        }

        #[test]
        fn malformed_opening_is_fraud() {
            let mut run = Run::new(true);
            let (_, mut body) = run.until_draw(true, true);
            body.pop();
            let misses = run.fold(203, Hash::from_bytes([3u8; 32]), &[], &[opening(ESCROW_PK, body)]);
            assert_eq!(misses, vec![(miner(), 2)]);
        }

        #[test]
        fn a_traced_answer_ahead_of_its_request_is_audited_at_admission() {
            let mut run = Run { shape: Some((32, 40)), ..Run::sanctioned() };
            let (_, ev) = run.event(true);
            let h0 = Hash::from_bytes([0u8; 32]);
            assert!(run.fold(99, h0, &[ev], &[]).is_empty());
            assert!(run.ledger.trace_audits.is_empty(), "parked until its request is admitted");
            let snap = run.ledger.snapshot();
            let bytes = snap.to_bytes();
            assert_eq!(bytes[0], crate::collateral::SNAPSHOT_ENCODING_VERSION_EARLY);
            assert_eq!(crate::collateral::ServiceLedgerSnapshot::from_bytes(&bytes).unwrap(), snap);
            assert!(run.fold(100, h0, &[], &[]).is_empty());
            assert!(run.ledger.trace_audits.contains_key(&TXID), "audited at admission");
            assert!(run.ledger.early_traces.is_empty());
            assert_ne!(run.ledger.snapshot().to_bytes()[0], crate::collateral::SNAPSHOT_ENCODING_VERSION_EARLY);
            assert!(run.fold(101, h0, &[], &[]).is_empty());
            assert_eq!(run.ledger.pending.get(&RH).unwrap().audit.as_ref().unwrap().responded, vec![miner()]);
            assert!(run.fold(100 + crate::collateral::TRACE_SEED_DELAY_DAA, chain_hash(true), &[], &[]).is_empty());
            let deadline = run.deadline();
            assert!(deadline > 0, "drawn like any answer");
            run.fold(deadline + 1, h0, &[], &[]);
            assert!(run.ledger.trace_audits.is_empty());
            assert_eq!(run.ledger.consecutive_misses(&miner()), 1, "the missing opening strikes");
        }

        #[test]
        fn missing_opening_strikes_at_the_deadline() {
            let mut run = Run::new(true);
            let (deadline, _) = run.until_draw(true, true);
            let h = Hash::from_bytes([3u8; 32]);
            assert!(run.fold(deadline, h, &[], &[]).is_empty());
            assert_eq!(run.fold(deadline + 1, h, &[], &[]), vec![(miner(), 1)]);
            assert!(run.ledger.trace_audits.is_empty());
        }

        #[test]
        fn missing_opening_is_rate_limited_under_the_audit_rule_alone() {
            let mut run = Run::audited_all();
            run.ledger.strikes.insert(miner(), crate::collateral::StrikeEntry { count: 1, last_daa: 99 });
            let (deadline, _) = run.until_draw(true, false);
            // The served response resets the streak at once.
            assert_eq!(run.ledger.consecutive_misses(&miner()), 0);
            let h = Hash::from_bytes([3u8; 32]);
            // The unanswered second request strikes at its window end.
            assert_eq!(run.fold(run.window_end() + 1, h, &[], &[]), vec![(miner(), 1)]);
            // The unopened audit falls inside the interval guard of that strike.
            assert!(run.fold(deadline + 1, h, &[], &[]).is_empty());
            assert!(run.ledger.trace_audits.is_empty());
        }

        #[test]
        fn missing_opening_ignores_the_interval_guard_under_the_sanction_rule() {
            let mut run = Run::sanctioned();
            run.ledger.strikes.insert(miner(), crate::collateral::StrikeEntry { count: 1, last_daa: 99 });
            let (deadline, _) = run.until_draw(true, false);
            // Served, credited, but the streak waits for the opening.
            assert_eq!(run.ledger.pending.get(&RH).unwrap().audit.as_ref().unwrap().responded, vec![miner()]);
            assert_eq!(run.ledger.consecutive_misses(&miner()), 1);
            let h = Hash::from_bytes([3u8; 32]);
            // Cohort silence on the second request keeps the interval guard.
            assert!(run.fold(run.window_end() + 1, h, &[], &[]).is_empty());
            // The unopened audit strikes anyway and escalates.
            assert_eq!(run.fold(deadline + 1, h, &[], &[]), vec![(miner(), 2)]);
            assert!(run.ledger.trace_audits.is_empty());
        }

        #[test]
        fn accepted_opening_resets_the_streak_under_the_sanction_rule() {
            let mut run = Run::sanctioned();
            run.ledger.strikes.insert(miner(), crate::collateral::StrikeEntry { count: 1, last_daa: 99 });
            let (deadline, body) = run.until_draw(true, false);
            assert_eq!(run.ledger.consecutive_misses(&miner()), 1);
            let h = Hash::from_bytes([3u8; 32]);
            assert!(run.fold(203, h, &[], &[opening(ESCROW_PK, body)]).is_empty());
            assert_eq!(run.ledger.consecutive_misses(&miner()), 0);
            assert!(run.ledger.trace_audits.is_empty());
            // The unanswered second request strikes at its window end; the closed audit does not.
            assert_eq!(run.fold(run.window_end() + 1, h, &[], &[]), vec![(miner(), 1)]);
            assert!(run.fold(deadline + 1, h, &[], &[]).is_empty());
        }

        /// Two traced responses of the miner to `RH` and `RH2`, both drawn: the run and the two
        /// opening deadlines, earliest first.
        fn two_drawn_audits(sanction: bool) -> (Run, u64, u64) {
            let mut run = Run::audited_all();
            run.sanction = sanction;
            let (_, ev) = run.event(true);
            let r2 = run.model.response(3, 10, true);
            let ev2 = TraceResponseEvent {
                response_txid: TXID2,
                request_hash: RH2,
                trace_root: r2.trace_root,
                n_prompt: r2.n_prompt,
                n_pos: r2.n_pos,
                ..ev.clone()
            };
            let h0 = Hash::from_bytes([0u8; 32]);
            assert!(run.fold(100, h0, &[], &[]).is_empty());
            assert!(run.fold(102, h0, &[ev, ev2], &[]).is_empty());
            assert!(run.fold(202, chain_hash(false), &[], &[]).is_empty());
            assert_eq!(run.ledger.trace_audits.len(), 2);
            let first = run.ledger.trace_audits.values().map(|a| a.deadline_daa).min().unwrap();
            let second = run.ledger.trace_audits.values().max_by_key(|a| a.deadline_daa).unwrap();
            let work = super::super::OPEN_AUDIT_WORK_PASSES
                * super::super::service_work_daa(0, second.n_prompt, second.n_pos - second.n_prompt, Lineup::H14);
            let last = second.deadline_daa;
            assert_eq!(last, first + work + super::super::OPENING_BACKLOG_DAA, "the second draw of one key chains behind the first");
            (run, first, last)
        }

        #[test]
        fn two_missing_openings_in_one_fold_strike_once() {
            for sanction in [false, true] {
                let (mut run, _, last) = two_drawn_audits(sanction);
                let misses = run.fold(last + 1, Hash::from_bytes([3u8; 32]), &[], &[]);
                assert_eq!(misses, vec![(miner(), 1)]);
                assert_eq!(run.ledger.strike_state(&miner()), Some(crate::collateral::StrikeEntry { count: 1, last_daa: last + 1 }));
                assert!(run.ledger.trace_audits.is_empty());
            }
        }

        /// First response of the miner drawn at 202, a second one to `RH2` accepted at 150 under
        /// `escrow2` and drawn at 250, with `tweak` applied to the first audit before that draw:
        /// the run, the first deadline before and after the second draw, and the second audit.
        fn queued_second_draw(
            audit_queue: bool,
            escrow2: [u8; 32],
            tweak: impl Fn(&mut crate::collateral::TraceAudit),
        ) -> (Run, u64, u64, crate::collateral::TraceAudit) {
            let mut run = Run::sanctioned();
            run.audit_queue = audit_queue;
            let (_, ev) = run.event(true);
            let r2 = run.model.response(3, 10, true);
            let ev2 = TraceResponseEvent {
                response_txid: TXID2,
                request_hash: RH2,
                escrow_pubkey: escrow2,
                trace_root: r2.trace_root,
                n_prompt: r2.n_prompt,
                n_pos: r2.n_pos,
                ..ev.clone()
            };
            let h0 = Hash::from_bytes([0u8; 32]);
            assert!(run.fold(100, h0, &[], &[]).is_empty());
            assert!(run.fold(102, h0, &[ev], &[]).is_empty());
            assert!(run.fold(150, h0, &[ev2], &[]).is_empty());
            assert!(run.fold(202, chain_hash(false), &[], &[]).is_empty());
            tweak(run.ledger.trace_audits.get_mut(&TXID).unwrap());
            let before = run.deadline();
            assert!(run.fold(250, chain_hash(false), &[], &[]).is_empty());
            let second = run.ledger.trace_audits.get(&TXID2).expect("second audit armed").clone();
            let after = run.deadline();
            (run, before, after, second)
        }

        #[test]
        fn arming_an_audit_pushes_the_open_audits_of_its_key() {
            let (_, before, after, second) = queued_second_draw(false, ESCROW_PK, |_| {});
            assert_eq!(after, before, "no push before the gate");

            let (_, before, after, second_q) = queued_second_draw(true, ESCROW_PK, |_| {});
            assert_eq!(second_q, second, "the armed audit itself is unchanged by the rule");
            let generated = (second.n_pos - second.n_prompt).min(second.max_tokens);
            let push = super::super::AUDIT_QUEUE_PASSES * super::super::service_work_daa(0, second.n_prompt, generated, Lineup::H14);
            assert!(push > 0);
            assert_eq!(after, before + push);
        }

        #[test]
        fn audit_queue_push_stops_at_the_audit_span() {
            let (run, _, after, _) =
                queued_second_draw(true, ESCROW_PK, |a| a.deadline_daa = a.accepted_daa + super::super::AUDIT_SPAN_DAA - 1);
            let first = run.ledger.trace_audits.get(&TXID).unwrap();
            assert_eq!(after, first.accepted_daa + super::super::AUDIT_SPAN_DAA);
        }

        #[test]
        fn audit_queue_leaves_other_keys_alone() {
            let (run, before, after, _) = queued_second_draw(true, [0x99u8; 32], |_| {});
            assert_eq!(run.ledger.trace_audits.len(), 2);
            assert_eq!(after, before);
        }

        #[test]
        fn missing_openings_in_two_folds_escalate_under_the_sanction_rule() {
            let (mut run, first, last) = two_drawn_audits(true);
            let h = Hash::from_bytes([3u8; 32]);
            assert_eq!(run.fold(first + 1, h, &[], &[]), vec![(miner(), 1)]);
            assert_eq!(run.fold(last + 1, h, &[], &[]), vec![(miner(), 2)]);
            assert!(run.ledger.trace_audits.is_empty());
        }

        #[test]
        fn missing_openings_in_two_folds_strike_once_past_the_uniform_gate() {
            let (mut run, first, last) = two_drawn_audits(true);
            run.uniform_strikes = true;
            assert!(last - first < crate::collateral::SERVICE_STRIKE_INTERVAL_DAA);
            let h = Hash::from_bytes([3u8; 32]);
            assert_eq!(run.fold(first + 1, h, &[], &[]), vec![(miner(), 1)]);
            assert_eq!(run.fold(last + 1, h, &[], &[]), vec![]);
            assert!(run.ledger.trace_audits.is_empty());
        }

        #[test]
        fn a_struck_miner_is_not_reset_in_the_same_fold_under_the_sanction_rule() {
            for sanction in [false, true] {
                let mut run = Run::audited_all();
                run.sanction = sanction;
                let (r1, ev) = run.event(false);
                let r2 = run.model.response(3, 10, true);
                let ev2 = TraceResponseEvent {
                    response_txid: TXID2,
                    request_hash: RH2,
                    trace_root: r2.trace_root,
                    n_prompt: r2.n_prompt,
                    n_pos: r2.n_pos,
                    ..ev.clone()
                };
                let h0 = Hash::from_bytes([0u8; 32]);
                assert!(run.fold(100, h0, &[], &[]).is_empty());
                assert!(run.fold(102, h0, &[ev, ev2], &[]).is_empty());
                let ch = chain_hash(false);
                assert!(run.fold(202, ch, &[], &[]).is_empty());
                let bad = opening(ESCROW_PK, run.model.open(&r1, TXID, &trace_seed(&ch, &TXID)).encode());
                let good = TraceOpeningEvent {
                    response_txid: TXID2,
                    escrow_pubkey: ESCROW_PK,
                    body: run.model.open(&r2, TXID2, &trace_seed(&ch, &TXID2)).encode(),
                };
                assert_eq!(run.fold(203, Hash::from_bytes([3u8; 32]), &[], &[bad, good]), vec![(miner(), 2)]);
                if sanction {
                    assert_eq!(run.ledger.strike_state(&miner()), Some(crate::collateral::StrikeEntry { count: 2, last_daa: 203 }));
                }
                assert!(run.ledger.trace_audits.is_empty());
            }
        }

        #[test]
        fn a_response_is_admissible_until_its_responder_answered() {
            let mut run = Run::audited_all();
            let (member, stranger) = (miner().as_bytes(), [9u8; 32]);
            let h0 = Hash::from_bytes([0u8; 32]);
            assert!(!run.ledger.response_admissible(&RH, &member), "unknown request");
            assert!(run.fold(100, h0, &[], &[]).is_empty());
            assert!(run.ledger.response_admissible(&RH, &stranger), "pending, not armed");
            assert!(run.fold(101, h0, &[], &[]).is_empty());
            assert!(run.ledger.response_admissible(&RH, &member));
            assert!(!run.ledger.response_admissible(&RH, &stranger), "armed, not a member");
            let (_, ev) = run.event(true);
            assert!(run.fold(102, h0, &[ev], &[]).is_empty());
            assert!(!run.ledger.response_admissible(&RH, &member), "already answered");
        }

        #[test]
        fn a_repeated_response_opens_one_audit_under_the_sanction_rule() {
            for sanction in [false, true] {
                let mut run = Run::audited_all();
                run.sanction = sanction;
                let (_, ev) = run.event(true);
                let dup = TraceResponseEvent { response_txid: TXID2, ..ev.clone() };
                let h0 = Hash::from_bytes([0u8; 32]);
                assert!(run.fold(100, h0, &[], &[]).is_empty());
                assert!(run.fold(102, h0, &[ev.clone()], &[]).is_empty());
                assert!(run.fold(103, h0, &[dup], &[]).is_empty());
                assert_eq!(run.ledger.trace_audits.len(), if sanction { 1 } else { 2 });
                assert!(run.ledger.trace_audits.contains_key(&TXID));
            }
        }

        #[test]
        fn opening_under_another_key_is_ignored() {
            let mut run = Run::new(true);
            let (deadline, body) = run.until_draw(false, true);
            let h = Hash::from_bytes([3u8; 32]);
            assert!(run.fold(203, h, &[], &[opening([0x11u8; 32], body)]).is_empty());
            assert_eq!(run.ledger.trace_audits.len(), 1);
            assert_eq!(run.fold(deadline + 1, h, &[], &[]), vec![(miner(), 1)]);
        }

        #[test]
        fn undrawn_response_is_dropped() {
            let mut run = Run::new(true);
            let (deadline, body) = run.until_draw(false, false);
            assert_eq!(deadline, 0);
            assert!(run.ledger.trace_audits.is_empty());
            assert!(run.fold(203, Hash::from_bytes([3u8; 32]), &[], &[opening(ESCROW_PK, body)]).is_empty());
        }

        #[test]
        fn every_trace_is_audited_under_the_audit_rule() {
            let mut run = Run::audited_all();
            let (deadline, body) = run.until_draw(true, false);
            assert!(deadline > 203);
            assert_eq!(run.ledger.trace_audits.len(), 1);
            let h = Hash::from_bytes([3u8; 32]);
            let mut verdicts = Vec::new();
            assert!(run.fold_with_verdicts(203, h, &[], &[opening(ESCROW_PK, body)], &mut verdicts).is_empty());
            assert_eq!(verdicts, vec![None]);
            assert!(run.ledger.trace_audits.is_empty());
            // The second request of the run was never answered.
            assert_eq!(run.fold(run.window_end() + 1, h, &[], &[]), vec![(miner(), 1)]);
        }

        #[test]
        fn fraud_verdict_names_the_failing_check() {
            let mut run = Run::prefixed(8, RH);
            let (r, seed) = run.drawn(true, true);
            let body = run.model.open(&r, TXID, &seed).encode();
            let mut verdicts = Vec::new();
            let misses = run.fold_with_verdicts(203, Hash::from_bytes([3u8; 32]), &[], &[opening(ESCROW_PK, body)], &mut verdicts);
            assert_eq!(misses, vec![(miner(), 2)]);
            assert_eq!(verdicts, vec![Some("prefix point missing")]);
        }

        #[test]
        fn a_reused_trace_root_is_audited_on_each_response() {
            let mut run = Run::audited_all();
            let (_, ev) = run.event(true);
            let ev2 = TraceResponseEvent { response_txid: TXID2, request_hash: RH2, ..ev.clone() };
            let h0 = Hash::from_bytes([0u8; 32]);
            assert!(run.fold(100, h0, &[], &[]).is_empty());
            assert!(run.fold(102, h0, &[ev, ev2], &[]).is_empty());
            assert_eq!(run.ledger.trace_audits.len(), 2);
            assert!(run.ledger.trace_audits.contains_key(&TXID) && run.ledger.trace_audits.contains_key(&TXID2));
            assert!(run.ledger.trace_roots.is_empty(), "remembered once drawn");
            assert_eq!(run.ledger.pending.get(&RH2).unwrap().audit.as_ref().unwrap().responded, vec![miner()]);
        }

        #[test]
        fn a_response_accepted_again_after_its_verdict_is_not_audited_again() {
            let mut runs = [Run::sanctioned(), Run::sanctioned()];
            let mut outcomes = Vec::new();
            for (i, run) in runs.iter_mut().enumerate() {
                let (deadline, body) = run.until_draw(true, true);
                let ev = run.event(true).1;
                assert!(run.fold(203, chain_hash(false), &[], &[opening(ESCROW_PK, body)]).is_empty());
                assert!(!run.ledger.trace_audits.contains_key(&TXID), "the verdict closes the audit");
                let replay = if i == 1 { vec![ev] } else { Vec::new() };
                run.fold(300, chain_hash(false), &replay, &[]);
                assert!(!run.ledger.trace_audits.contains_key(&TXID), "a replayed response opens no audit");
                outcomes.push(run.fold(deadline + 2_000, chain_hash(true), &[], &[]));
            }
            assert_eq!(outcomes[0], outcomes[1], "a replay strikes no one");
        }

        #[test]
        fn tier_without_manifest_is_not_audited() {
            let mut run = Run::new(false);
            let (deadline, _) = run.until_draw(false, true);
            assert_eq!(deadline, 0);
            assert!(run.ledger.trace_audits.is_empty());
        }

        #[test]
        fn prefix_opening_closes_the_audit() {
            let mut run = Run::prefixed(8, RH);
            let (deadline, body) = run.until_draw(true, true);
            assert!(deadline > 203);
            let h = Hash::from_bytes([3u8; 32]);
            assert!(run.fold(203, h, &[], &[opening(ESCROW_PK, body)]).is_empty());
            assert!(run.ledger.trace_audits.is_empty());
            assert!(run.fold(deadline + 1, h, &[], &[]).is_empty());
            assert_eq!(run.ledger.consecutive_misses(&miner()), 0);
        }

        #[test]
        fn opening_without_the_prefix_point_is_fraud_under_the_prefix_rule() {
            let mut run = Run::prefixed(8, RH);
            let (r, seed) = run.drawn(true, true);
            let body = run.model.open(&r, TXID, &seed).encode();
            let misses = run.fold(203, Hash::from_bytes([3u8; 32]), &[], &[opening(ESCROW_PK, body)]);
            assert_eq!(misses, vec![(miner(), 2)]);
            assert!(run.ledger.trace_audits.is_empty());
        }

        #[test]
        fn trace_of_another_request_is_fraud_under_the_prefix_rule() {
            let mut run = Run::prefixed(8, [0x99u8; 32]);
            let (_, body) = run.until_draw(true, true);
            let misses = run.fold(203, Hash::from_bytes([3u8; 32]), &[], &[opening(ESCROW_PK, body)]);
            assert_eq!(misses, vec![(miner(), 2)]);
            assert!(run.ledger.trace_audits.is_empty());
        }

        #[test]
        fn prompt_too_short_for_the_prefix_is_misshaped() {
            // 40 prompt positions hold a prefix at offset 8, not at offset 9.
            let mut run = Run::prefixed(9, RH);
            let (_, ev) = run.event(true);
            let h0 = Hash::from_bytes([0u8; 32]);
            assert!(run.fold(100, h0, &[], &[]).is_empty());
            assert!(run.fold(102, h0, &[ev], &[]).is_empty());
            assert!(run.ledger.trace_audits.is_empty());
            let end = run.window_end();
            assert_eq!(run.fold(end + 1, chain_hash(false), &[], &[]), vec![(miner(), 1)]);
        }

        #[test]
        fn misshaped_trace_is_neither_credited_nor_audited() {
            // 64 prompt bytes need 4 prompt positions; the trace commits 3.
            let mut run = Run::shaped(64, 8);
            let (_, ev) = run.event(true);
            let h0 = Hash::from_bytes([0u8; 32]);
            assert!(run.fold(100, h0, &[], &[]).is_empty());
            assert!(run.fold(102, h0, &[ev], &[]).is_empty());
            assert!(run.ledger.trace_audits.is_empty());
            let end = run.window_end();
            assert_eq!(run.fold(end + 1, chain_hash(false), &[], &[]), vec![(miner(), 1)]);
        }

        /// Trace audits a response committing `n_prompt` prompt positions to a 48-byte prompt opens.
        fn audits_of_prompt_positions(n_prompt: u32, own_shape: bool) -> usize {
            let mut run = Run::shaped(48, 60);
            run.own_shape = own_shape;
            run.positions = Some((n_prompt, n_prompt + 6));
            let (_, ev) = run.event(true);
            let h0 = Hash::from_bytes([0u8; 32]);
            assert!(run.fold(100, h0, &[], &[]).is_empty());
            run.fold(102, h0, &[ev], &[]);
            run.ledger.trace_audits.len()
        }

        #[test]
        fn prompt_position_shape_bounds() {
            for own_shape in [false, true] {
                assert_eq!(audits_of_prompt_positions(48 + crate::config::params::CONTEXT_OVERHEAD_TOKENS + 5_000, own_shape), 1);
                assert_eq!(audits_of_prompt_positions(2, own_shape), 0);
            }
        }

        #[test]
        fn well_shaped_trace_is_credited_and_audited() {
            // 48 prompt bytes need 3 prompt positions, 60 answer bytes need 6 generated ones.
            let mut run = Run::shaped(48, 60);
            let (_, ev) = run.event(true);
            let h0 = Hash::from_bytes([0u8; 32]);
            assert!(run.fold(100, h0, &[], &[]).is_empty());
            assert!(run.fold(102, h0, &[ev], &[]).is_empty());
            assert_eq!(run.ledger.trace_audits.len(), 1);
            let end = run.window_end();
            assert!(run.fold(end + 1, chain_hash(false), &[], &[]).is_empty());
            assert_eq!(run.ledger.consecutive_misses(&miner()), 0);
        }

        #[test]
        fn answer_over_the_token_budget_is_misshaped() {
            // max_tokens 256 allows 8 192 answer bytes.
            let mut run = Run::shaped(0, 8_193);
            let (_, ev) = run.event(true);
            let h0 = Hash::from_bytes([0u8; 32]);
            assert!(run.fold(100, h0, &[], &[]).is_empty());
            assert!(run.fold(102, h0, &[ev], &[]).is_empty());
            assert!(run.ledger.trace_audits.is_empty());
            let end = run.window_end();
            assert_eq!(run.fold(end + 1, chain_hash(false), &[], &[]), vec![(miner(), 1)]);
        }

        #[test]
        fn early_misshaped_trace_is_dropped_when_its_request_arrives() {
            let mut run = Run::shaped(64, 8);
            let (_, ev) = run.event(true);
            let h0 = Hash::from_bytes([0u8; 32]);
            assert!(run.fold(98, h0, &[ev], &[]).is_empty());
            assert_eq!(run.ledger.early_shapes.len(), 1);
            assert!(run.fold(100, h0, &[], &[]).is_empty());
            assert!(run.ledger.early_shapes.is_empty());
            assert!(run.fold(101, h0, &[], &[]).is_empty());
            let end = run.window_end();
            assert_eq!(run.fold(end + 1, chain_hash(false), &[], &[]), vec![(miner(), 1)]);

            let mut run = Run::shaped(48, 60);
            let (_, ev) = run.event(true);
            assert!(run.fold(98, h0, &[ev], &[]).is_empty());
            assert!(run.fold(100, h0, &[], &[]).is_empty());
            assert!(run.fold(101, h0, &[], &[]).is_empty());
            let end = run.window_end();
            assert!(run.fold(end + 1, chain_hash(false), &[], &[]).is_empty());
            assert_eq!(run.ledger.consecutive_misses(&miner()), 0);
        }

        #[test]
        fn shapes_round_trip_through_the_snapshot() {
            let mut run = Run::shaped(48, 60);
            let (_, ev) = run.event(true);
            let h0 = Hash::from_bytes([0u8; 32]);
            assert!(run.fold(98, h0, &[ev], &[]).is_empty());
            let bytes = run.ledger.snapshot().to_bytes();
            assert_eq!(bytes[0], 4);
            assert_eq!(ServiceLedgerSnapshot::from_bytes(&bytes).unwrap(), run.ledger.snapshot());
            assert!(run.fold(100, h0, &[], &[]).is_empty());
            let snap = run.ledger.snapshot();
            let bytes = snap.to_bytes();
            assert_eq!(bytes[0], 4);
            let parsed = ServiceLedgerSnapshot::from_bytes(&bytes).unwrap();
            assert_eq!(parsed, snap);
            assert!(ServiceLedgerSnapshot::from_bytes(&bytes[..bytes.len() - 1]).is_err());
            let mut restored = Run::shaped(48, 60);
            restored.ledger.restore_snapshot(&parsed);
            assert_eq!(restored.ledger.pending.get(&RH).unwrap().prompt_len, 48);
            assert!(restored.fold(101, h0, &[], &[]).is_empty());
            let end = restored.window_end();
            assert!(restored.fold(end + 1, chain_hash(false), &[], &[]).is_empty());
        }

        #[test]
        fn trace_audits_round_trip_through_the_snapshot() {
            let mut run = Run::new(true);
            assert_eq!(run.ledger.snapshot().to_bytes()[0], 1);
            let (deadline, body) = run.until_draw(true, true);
            let snap = run.ledger.snapshot();
            let bytes = snap.to_bytes();
            assert_eq!(bytes[0], super::super::SNAPSHOT_ENCODING_VERSION_ROOT);
            let parsed = ServiceLedgerSnapshot::from_bytes(&bytes).unwrap();
            assert_eq!(parsed, snap);
            assert!(ServiceLedgerSnapshot::from_bytes(&bytes[..bytes.len() - 1]).is_err());

            let mut restored = Run::new(true);
            restored.ledger.restore_snapshot(&parsed);
            assert_eq!(restored.ledger.trace_audits.get(&TXID).unwrap().deadline_daa, deadline);
            let h = Hash::from_bytes([3u8; 32]);
            assert!(restored.fold(203, h, &[], &[opening(ESCROW_PK, body)]).is_empty());
            assert_eq!(restored.ledger.snapshot().to_bytes()[0], super::super::SNAPSHOT_ENCODING_VERSION_ROOT, "the response stays remembered");
        }
    }

    mod draw_and_window {
        use super::super::*;
        use keryx_hashes::Hash;

        const RH: [u8; 32] = [7u8; 32];
        const RH2: [u8; 32] = [8u8; 32];
        const REWARD: u64 = 1_000;

        fn id(b: u8) -> Hash {
            Hash::from_bytes([b; 32])
        }

        fn chain(b: u8) -> Hash {
            Hash::from_bytes([b; 32])
        }

        /// One answer: request, responder, traced `(n_prompt, n_pos)`.
        type Answer = ([u8; 32], Hash, Option<(u32, u32)>);

        struct Net {
            ledger: ServiceLedger,
            cohort: Vec<Hash>,
            draw: bool,
            window_v3: bool,
            /// Every traced answer carries the same trace root.
            same_root: bool,
            /// Dedup rule: a response accepted twice by one block is judged once.
            dedup: bool,
            /// Audit rule: every traced response is audited.
            audit_all: bool,
            /// Sanction rule.
            sanction: bool,
            /// Keys every request of the run is sealed to; empty for a public request.
            recipients: Vec<Hash>,
            /// Untraced-response rule.
            untraced_silence: bool,
            /// Own-shape window rule.
            own_shape: bool,
            /// One-miss-per-request rule.
            one_miss: bool,
            /// Uniform-strike rule.
            uniform_strikes: bool,
            /// Service draw rule, with the blocks each cohort member produced.
            service_draw: Option<u64>,
            /// Control requests of the run.
            control: Vec<[u8; 32]>,
            /// Sealed prompt length of the requests; the shape rule is on when set.
            prompt_len: Option<u32>,
            /// Reward of the requests.
            reward: u64,
            /// Part hashes of the requests sent in parts.
            split_prompts: Vec<([u8; 32], Vec<[u8; 32]>)>,
            /// Parts accepted by the next folds.
            prompt_parts: Vec<PromptPartEvent>,
            /// Tokens the requests announce.
            prompt_tokens: Vec<([u8; 32], u32)>,
            /// Commitments of the keyless requests; a release is valid when its block starts with
            /// the same byte.
            key_requests: Vec<([u8; 32], KeyCommitmentBytes)>,
            /// Keys given by the requests themselves.
            named: Vec<([u8; 32], Vec<Hash>, Hash)>,
            /// Releases accepted by the next folds.
            key_releases: Vec<KeyReleaseEvent>,
            /// Tier of the requests.
            tier: u8,
        }

        impl Net {
            fn new(draw: bool, window_v3: bool, cohort: Vec<Hash>) -> Self {
                let mut ledger = ServiceLedger::default();
                ledger.set_window_v2_activation(0);
                ledger.set_reward_routing_activation(0);
                Self {
                    ledger,
                    cohort,
                    draw,
                    window_v3,
                    same_root: false,
                    dedup: false,
                    audit_all: false,
                    sanction: false,
                    recipients: Vec::new(),
                    untraced_silence: false,
                    own_shape: false,
                    one_miss: false,
                    uniform_strikes: false,
                    service_draw: None,
                    control: Vec::new(),
                    prompt_len: None,
                    reward: REWARD,
                    split_prompts: Vec::new(),
                    prompt_parts: Vec::new(),
                    prompt_tokens: Vec::new(),
                    key_requests: Vec::new(),
                    named: Vec::new(),
                    key_releases: Vec::new(),
                    tier: 0,
                }
            }

            /// Folds one chain block accepting `requests` as `(hash, max_tokens)` on tier 0 and
            /// `answers`.
            fn fold(&mut self, daa: u64, chain: Hash, requests: &[([u8; 32], u32)], answers: &[Answer]) -> FoldOutcome {
                self.fold_with(daa, chain, requests, answers, false)
            }

            /// [`Self::fold`] as a warmup fold when `warm`; the outcome is then empty.
            fn fold_with(&mut self, daa: u64, chain: Hash, requests: &[([u8; 32], u32)], answers: &[Answer], warm: bool) -> FoldOutcome {
                let audit_all = self.audit_all;
                let tier = |_: u8, _: u64| -> Option<crate::config::params::TraceRules> {
                    audit_all.then(|| crate::config::params::TraceRules {
                        ctx: keryx_verifiable_inference::verify::TierCtx { r_t: [0; 32], n_chunks: 0, m_t: [0; 32], n_entries: 0, n_products: 0 },
                        prefix: None,
                        chain: None,
                        audit_all: true,
                        attention: false,
                        decision: None,
                        chain_parts: false,
                    })
                };
                let events: Vec<TraceResponseEvent> = answers
                    .iter()
                    .filter_map(|(rh, r, s)| {
                        s.map(|(n_prompt, n_pos)| {
                            let mut txid = r.as_bytes();
                            txid[0] ^= rh[0];
                            TraceResponseEvent {
                                response_txid: txid,
                                request_hash: *rh,
                                responder: *r,
                                escrow_pubkey: [0u8; 32],
                                trace_root: if self.same_root { [0xEEu8; 32] } else { txid },
                                n_prompt,
                                n_pos,
                                answer_len: 0,
                                stage: 1,
                                tokens: false,
                                tokens_root: None,
                            }
                        })
                    })
                    .collect();
                let pool: Vec<(Hash, Hash, u64)> = self.cohort.iter().map(|m| (*m, *m, self.service_draw.unwrap_or(0))).collect();
                let drawable = |_: u8| pool.clone();
                let lens: Vec<([u8; 32], u32)> = requests.iter().filter_map(|(h, _)| Some((*h, self.prompt_len?))).collect();
                let tr = TraceInputs {
                    chain_hash: chain,
                    responses: &events,
                    openings: &[],
                    tier: &tier,
                    prompt_lens: &lens,
                    shape: self.prompt_len.is_some(),
                    sanction: self.sanction,
                    context: false,
                    draw: self.draw,
                    window_v3: self.window_v3,
                    dedup: self.dedup,
                    seed_bind: false,
                    service_draw: self.service_draw.map(|_| &drawable as &dyn Fn(u8) -> Vec<(Hash, Hash, u64)>),
                    control: &self.control,
                    split_prompts: &self.split_prompts,
                    prompt_parts: &self.prompt_parts,
                    prompt_tokens: &self.prompt_tokens,
                    key_requests: &self.key_requests,
                    named: &self.named,
                    key_releases: &self.key_releases,
                    key_release_valid: &|commitment, i| commitment[0] == self.key_releases[i].block.as_bytes()[0],
                    untraced_silence: self.untraced_silence,
                    own_shape: self.own_shape,
                    one_miss: self.one_miss,
                    uniform_strikes: self.uniform_strikes,
                    audit_queue: false,
                };
                let reqs: Vec<([u8; 32], u8, u32)> = requests.iter().map(|(h, m)| (*h, self.tier, *m)).collect();
                let rewards: Vec<([u8; 32], u64)> = requests.iter().map(|(h, _)| (*h, self.reward)).collect();
                let sealed: Vec<([u8; 32], PrivateCohortSeed, Vec<Hash>)> = if self.recipients.is_empty() {
                    Vec::new()
                } else {
                    requests.iter().map(|(h, _)| (*h, [0u8; 36], self.recipients.clone())).collect()
                };
                let resp: Vec<([u8; 32], Option<Hash>)> = answers.iter().map(|(rh, r, _)| (*rh, Some(*r))).collect();
                let set = self.cohort.clone();
                if warm {
                    self.ledger.on_chain_block_warmup_with_traces(
                        daa,
                        &reqs,
                        &rewards,
                        &sealed,
                        &resp,
                        &[],
                        &[],
                        &tr,
                        &|_: &crate::tx::TransactionOutpoint| false,
                        |_| set.iter().map(|m| (*m, *m)).collect(),
                    );
                    return FoldOutcome::default();
                }
                self.ledger.on_chain_block_with_traces(
                    daa,
                    &reqs,
                    &rewards,
                    &sealed,
                    &resp,
                    &[],
                    &[],
                    &tr,
                    |_| true,
                    |_| set.iter().map(|m| (*m, *m)).collect(),
                )
            }

            fn window_end(&self, rh: &[u8; 32]) -> u64 {
                self.ledger.pending.get(rh).unwrap().audit.as_ref().unwrap().window_end_daa
            }

            fn struck(outcome: &FoldOutcome) -> Vec<Hash> {
                let mut v: Vec<Hash> = outcome.misses.iter().map(|m| m.miner).collect();
                v.sort_unstable();
                v
            }
        }

        /// Ten producers under every H18 rule of the harness and the service draw.
        fn draw_net(n: u8) -> Net {
            let mut net = Net::new(true, true, (1..=n).map(id).collect());
            net.sanction = true;
            net.one_miss = true;
            net.uniform_strikes = true;
            net.service_draw = Some(1);
            net
        }

        fn cohort(net: &Net, rh: &[u8; 32]) -> Vec<Hash> {
            net.ledger.audit_cohort(rh).unwrap_or_default()
        }

        #[test]
        fn service_draw_follows_the_blocks_produced_without_replacement() {
            let weights: std::collections::BTreeMap<Hash, u64> = [(id(1), 900), (id(2), 50), (id(3), 25), (id(4), 25)].into();
            let mut first = 0;
            let mut seen = [0u32; 5];
            for i in 0..4_000u32 {
                let mut rh = [0u8; 32];
                rh[..4].copy_from_slice(&i.to_le_bytes());
                let drawn = draw_service_miners(&chain(1), &rh, 1, &weights, &Default::default());
                assert_eq!(drawn, draw_service_miners(&chain(1), &rh, 1, &weights, &Default::default()));
                assert_eq!(drawn.len(), SERVICE_DRAW_MINERS);
                assert!(drawn.is_sorted_by(|a, b| a < b));
                drawn.iter().for_each(|d| seen[d.as_bytes()[0] as usize] += 1);
                let one: std::collections::BTreeSet<Hash> = [id(2), id(3), id(4)].into();
                assert!(draw_service_miners(&chain(1), &rh, 1, &weights, &one).contains(&id(1)), "the others are busy");
                let x = u64::from_le_bytes(service_draw_seed(&chain(1), &rh, 1, 0)[..8].try_into().unwrap()) % 1_000;
                first += (x < 900) as u32;
            }
            assert!((3_500..3_700).contains(&first), "{first}");
            assert!(seen[1] > 3_950 && seen[2] > seen[3], "{seen:?}");
            let busy: std::collections::BTreeSet<Hash> = [id(1)].into();
            assert_eq!(draw_service_miners(&chain(1), &RH, 1, &weights, &busy), vec![id(2), id(3), id(4)]);
            assert!(draw_service_miners(&chain(1), &RH, 1, &Default::default(), &busy).is_empty());
            let round = |r| (0..40u8).map(|c| draw_service_miners(&chain(c), &RH, r, &weights, &Default::default())).collect::<Vec<_>>();
            assert_ne!(round(1), round(2));
        }

        #[test]
        fn weighted_pairs_count_the_blocks_of_the_tier() {
            let recent = [(id(1), 0u8, id(9)), (id(2), 1, id(9)), (id(1), 0, id(9)), (id(1), 0, id(8)), (id(3), 0, id(3))];
            let pairs = weighted_pairs(&recent, 0);
            assert_eq!(pairs, vec![(id(1), id(8), 1), (id(1), id(9), 2), (id(3), id(3), 1)]);
            assert_eq!(pairs.iter().map(|(a, b, _)| (*a, *b)).collect::<Vec<_>>(), eligible_pairs(&recent, 0));
        }

        #[test]
        fn only_the_drawn_miners_owe_and_are_credited() {
            let mut net = draw_net(10);
            net.fold(100, chain(1), &[(RH, 256)], &[]);
            for daa in 101..100 + SERVICE_DRAW_DELAY_DAA {
                net.fold(daa, chain(daa as u8), &[], &[]);
                assert_eq!(net.ledger.audit_cohort(&RH), None, "the seed block is not there yet");
            }
            net.fold(100 + SERVICE_DRAW_DELAY_DAA, chain(9), &[], &[]);
            let drawn = cohort(&net, &RH);
            let weights = net.cohort.iter().map(|m| (*m, 1)).collect();
            assert_eq!(drawn, draw_service_miners(&chain(9), &RH, 1, &weights, &Default::default()));
            let other = *net.cohort.iter().find(|m| !drawn.contains(m)).unwrap();
            net.fold(112, chain(2), &[], &[(RH, other, Some((100, 300))), (RH, drawn[0], Some((100, 300)))]);
            assert_eq!(net.ledger.pending.get(&RH).unwrap().audit.as_ref().unwrap().responded, vec![drawn[0]]);
            assert!(net.ledger.trace_audits.values().all(|a| a.responder == drawn[0]), "only a drawn answer is audited");
            let end = net.window_end(&RH);
            let out = net.fold(end + 1, chain(3), &[], &[]);
            assert_eq!(Net::struck(&out), drawn[1..].to_vec());
            assert_eq!(net.ledger.pending_len(), 0, "an answered request is not relayed");
        }

        #[test]
        fn a_control_request_obligates_the_whole_cohort() {
            let mut net = draw_net(10);
            net.control = vec![RH];
            net.fold(100, chain(1), &[(RH, 256), (RH2, 256)], &[]);
            assert!(!net.ledger.request_is_drawn(&RH));
            assert!(net.ledger.request_is_drawn(&RH2));
            net.fold(101, chain(2), &[], &[]);
            assert_eq!(cohort(&net, &RH), net.cohort);
            assert!(cohort(&net, &RH2).is_empty(), "the other request waits for its draw");
            net.fold(102, chain(3), &[], &[(RH, id(4), Some((100, 300)))]);
            let end = net.window_end(&RH);
            let out = net.fold(end + 1, chain(4), &[], &[]);
            let of_control: Vec<Hash> = out.misses.iter().filter(|m| m.request_hash == RH).map(|m| m.miner).collect();
            assert_eq!(of_control, net.cohort.iter().copied().filter(|m| *m != id(4)).collect::<Vec<_>>());
            assert!(!net.ledger.pending.contains_key(&RH), "never relayed");
        }

        #[test]
        fn from_h19_the_window_counts_the_prompt_tokens() {
            for h19 in [false, true] {
                let mut net = draw_net(2);
                net.own_shape = true;
                net.prompt_len = Some(1_000);
                net.reward = 1_000_000;
                net.ledger.set_h18_activation(0);
                net.ledger.set_h19_activation(if h19 { 0 } else { u64::MAX });
                net.fold(100, chain(1), &[(RH, 256)], &[]);
                net.fold(101, chain(2), &[], &[]);
                let end = net.window_end(&RH);
                let lineup = if h19 { Lineup::H19 } else { Lineup::H18 };
                assert_eq!(end, 101 + service_window_daa_v3(0, if h19 { 10_000 } else { 1_000 }, 256, lineup));
                let answers: Vec<Answer> = net.cohort.iter().map(|m| (RH, *m, Some((9_000, 9_200)))).collect();
                let mut struck = Net::struck(&net.fold(801, chain(3), &[], &answers));
                struck.extend(Net::struck(&net.fold(end.max(801) + 1, chain(4), &[], &[])));
                assert_eq!(struck.is_empty(), h19, "h19 {h19}: {struck:?}");
            }
        }

        fn part(index: u8) -> PromptPartEvent {
            PromptPartEvent { request_hash: RH, index, part_hash: [0xA0 + index; 32], block: chain(0x70 + index) }
        }

        /// A net whose request of DAA 100 is sent in `n` parts.
        fn split_net(n: u8) -> Net {
            let mut net = draw_net(10);
            net.split_prompts = vec![(RH, (0..n).map(|i| part(i).part_hash).collect())];
            net.fold(100, chain(1), &[(RH, 256)], &[]);
            net
        }

        #[test]
        fn a_request_sent_in_parts_is_drawn_once_they_are_all_accepted() {
            let mut net = split_net(3);
            let wrong = PromptPartEvent { part_hash: [9; 32], ..part(1) };
            let unknown = PromptPartEvent { index: 3, ..part(0) };
            net.prompt_parts = vec![part(2), wrong, unknown, part(0)];
            net.fold(150, chain(2), &[], &[]);
            assert_eq!(net.ledger.prompt_part_blocks(&RH), Some(vec![Some(part(0).block), None, Some(part(2).block)]));
            assert_eq!(net.ledger.prompt_part_awaited(&RH, 1, &part(1).part_hash), Some(true));
            assert_eq!(net.ledger.prompt_part_awaited(&RH, 0, &part(0).part_hash), Some(false));
            assert_eq!(net.ledger.prompt_part_awaited(&RH, 1, &[9; 32]), Some(false));
            assert_eq!(net.ledger.prompt_part_awaited(&RH2, 0, &part(0).part_hash), None);
            assert!(cohort(&net, &RH).is_empty());

            // The first carrier of a part is kept.
            net.prompt_parts = vec![PromptPartEvent { block: chain(0x60), ..part(0) }, part(1)];
            net.fold(400, chain(3), &[], &[]);
            net.prompt_parts.clear();
            assert_eq!(net.ledger.prompt_part_blocks(&RH).unwrap()[0], Some(part(0).block));
            net.fold(400 + SERVICE_DRAW_DELAY_DAA - 1, chain(4), &[], &[]);
            assert!(cohort(&net, &RH).is_empty(), "the draw waits from the last part");
            net.fold(400 + SERVICE_DRAW_DELAY_DAA, chain(5), &[], &[]);
            assert_eq!(cohort(&net, &RH).len(), SERVICE_DRAW_MINERS);
        }

        #[test]
        fn a_request_missing_a_part_is_dropped_without_a_strike() {
            let mut net = split_net(2);
            net.prompt_parts = vec![part(0)];
            net.fold(101, chain(2), &[], &[]);
            net.prompt_parts.clear();
            net.fold(100 + PROMPT_PARTS_WINDOW_DAA, chain(3), &[], &[]);
            assert_eq!(net.ledger.pending_len(), 1);
            let out = net.fold(101 + PROMPT_PARTS_WINDOW_DAA, chain(4), &[], &[]);
            assert_eq!(net.ledger.pending_len(), 0);
            assert!(out.misses.is_empty() && out.rewards.is_empty());
        }

        #[test]
        fn a_request_sent_in_parts_resumes_from_a_snapshot() {
            let mut net = split_net(2);
            let mut other = draw_net(10);
            other.split_prompts = net.split_prompts.clone();
            let reserve = Some(crate::coinbase::TierReserve { reserve: 1, ask_average: 1 });
            for (step, accepted) in [vec![], vec![part(1)], vec![part(0)], vec![], vec![]].into_iter().enumerate() {
                let snap = ServiceLedgerSnapshot { tier_reserve: reserve, ..net.ledger.snapshot() };
                let bytes = snap.to_bytes();
                assert_eq!(bytes[0], SNAPSHOT_ENCODING_VERSION_PROMPT_PARTS);
                assert_eq!(ServiceLedgerSnapshot::from_bytes(&bytes).unwrap(), snap);
                assert!(ServiceLedgerSnapshot::from_bytes(&bytes[..bytes.len() - 1]).is_err());
                other.ledger.restore_snapshot(&snap);
                let daa = 110 + 20 * step as u64;
                net.prompt_parts = accepted.clone();
                other.prompt_parts = accepted;
                net.fold(daa, chain(2 + step as u8), &[], &[]);
                other.fold(daa, chain(2 + step as u8), &[], &[]);
                assert_eq!(net.ledger.pending, other.ledger.pending);
            }
            assert_eq!(cohort(&net, &RH).len(), SERVICE_DRAW_MINERS);
        }

        /// One producer at H19 from `gate`.
        fn tier_net(gate: u64) -> Net {
            let mut net = draw_net(1);
            net.own_shape = true;
            net.prompt_len = Some(1_000);
            net.ledger.set_h18_activation(0);
            net.ledger.set_h19_activation(gate);
            net
        }

        /// Asks `rh` on `tier` at `at`; folds until the request is judged. The misses, and the daa
        /// of the judgement.
        fn tier_miss(net: &mut Net, at: u64, rh: [u8; 32], tier: u8) -> (Vec<ServiceMiss>, u64) {
            net.tier = tier;
            net.reward = 1_000_000;
            net.fold(at, chain(1), &[(rh, 256)], &[]);
            for daa in at + 1..at + 400_000 {
                let out = net.fold(daa, chain((daa % 200) as u8 + 2), &[], &[]);
                if !out.misses.is_empty() || net.ledger.pending_len() == 0 {
                    return (out.misses, daa);
                }
            }
            panic!("never judged");
        }

        /// Asks `rh` on `tier` at `at`; the producer answers once drawn.
        fn tier_serve(net: &mut Net, at: u64, rh: [u8; 32], tier: u8) -> FoldOutcome {
            net.tier = tier;
            net.reward = 1_000_000;
            net.fold(at, chain(1), &[(rh, 256)], &[]);
            net.fold(at + 1, chain(2), &[], &[]);
            net.fold(at + 11, chain(3), &[], &[]);
            assert_eq!(cohort(net, &rh), vec![id(1)]);
            net.fold(at + 12, chain(4), &[], &[(rh, id(1), None)])
        }

        #[test]
        fn strikes_are_kept_per_tier_from_the_gate() {
            let a = id(1);
            let (k0, k3) = (strike_key(&a, 0), strike_key(&a, 3));
            assert!(k0 != k3 && k0 != a && k3 != a);
            // the vector the miner and the explorer pin too
            assert_eq!(strike_key(&Hash::from_bytes([1u8; 32]), 3).to_string(), "1797eaf32ff9d286377bd555d415438beb94b93f114cb1251d160f1e07dbf71f");
            let mut net = tier_net(0);
            let (misses, at) = tier_miss(&mut net, 100, [1u8; 32], 3);
            assert_eq!((misses[0].miner, misses[0].strike_id, misses[0].consecutive_misses), (a, k3, 1));
            assert_eq!(net.ledger.strike_entries(), vec![(k3, 1, at)]);

            // a response on another tier leaves the streak of tier 3 alone
            let far = at + 4 * SERVICE_LEDGER_HORIZON_DAA;
            assert!(tier_serve(&mut net, far, [2u8; 32], 0).resets.is_empty());
            assert_eq!(net.ledger.consecutive_misses(&k3), 1);

            // a response on tier 3 resets it
            let far = far + 4 * SERVICE_LEDGER_HORIZON_DAA;
            assert_eq!(tier_serve(&mut net, far, [3u8; 32], 3).resets.iter().map(|r| r.0).collect::<Vec<_>>(), vec![k3]);
            assert!(net.ledger.strike_entries().is_empty());
        }

        #[test]
        fn a_miss_on_another_tier_strikes_inside_the_interval() {
            let a = id(1);
            let mut net = tier_net(0);
            let (first, at3) = tier_miss(&mut net, 100, [1u8; 32], 3);
            let (second, at0) = tier_miss(&mut net, at3 + 1, [2u8; 32], 0);
            assert!(at0 < at3 + SERVICE_STRIKE_INTERVAL_DAA);
            assert_eq!((first[0].strike_id, first[0].consecutive_misses), (strike_key(&a, 3), 1));
            assert_eq!((second[0].strike_id, second[0].consecutive_misses), (strike_key(&a, 0), 1));
            // the same tier stays covered by its own interval
            let (third, again) = tier_miss(&mut net, at0 + 1, [3u8; 32], 0);
            assert!(again < at0 + SERVICE_STRIKE_INTERVAL_DAA && third.is_empty(), "{at0} {again} {third:?}");
            assert_eq!(net.ledger.consecutive_misses(&strike_key(&a, 0)), 1);
        }

        #[test]
        fn a_streak_from_before_the_gate_does_not_carry_over() {
            let a = id(1);
            let mut net = tier_net(u64::MAX);
            let (misses, at) = tier_miss(&mut net, 100, [1u8; 32], 3);
            assert_eq!((misses[0].strike_id, misses[0].consecutive_misses), (a, 1));
            let gate = at + 4 * SERVICE_LEDGER_HORIZON_DAA;
            net.ledger.set_h19_activation(gate);
            let (misses, _) = tier_miss(&mut net, gate + 100, [2u8; 32], 3);
            assert_eq!((misses[0].strike_id, misses[0].consecutive_misses), (strike_key(&a, 3), 1));
        }

        /// A net at H19 whose request of DAA 100 seals 1 000 bytes and announces `tokens`.
        fn sized_net(miners: u8, tokens: u32) -> Net {
            let mut net = draw_net(miners);
            net.own_shape = true;
            net.prompt_len = Some(1_000);
            net.prompt_tokens = if tokens > 0 { vec![(RH, tokens)] } else { Vec::new() };
            net.reward = 1_000_000;
            net.ledger.set_h18_activation(0);
            net.ledger.set_h19_activation(0);
            net.fold(100, chain(1), &[(RH, 256)], &[]);
            net
        }

        #[test]
        fn the_window_follows_the_announced_tokens() {
            let overhead = crate::config::params::CONTEXT_OVERHEAD_TOKENS;
            let floor = crate::config::params::context_floor(0, Lineup::H19).unwrap();
            for (tokens, counted) in [(0, 10_000), (2_000, 2_000 + overhead), (50_000, 50_000 + overhead), (u32::MAX, floor - 256)] {
                let mut net = sized_net(2, tokens);
                net.fold(101, chain(2), &[], &[]);
                assert_eq!(net.window_end(&RH), 101 + service_window_daa_v3(0, counted, 256, Lineup::H19), "{tokens}");
                let req = net.ledger.pending.get(&RH).unwrap();
                assert_eq!(req.may_exceed_context(Lineup::H19), tokens > floor - 256 - overhead);
            }
        }

        #[test]
        fn an_answer_reads_no_more_than_the_announced_tokens() {
            let overhead = crate::config::params::CONTEXT_OVERHEAD_TOKENS;
            let shape = |n_prompt| TraceShape { n_prompt, n_pos: n_prompt + 5, answer_len: 10 };
            let ok = |net: &Net, n, lineup| trace_shape_ok(net.ledger.pending.get(&RH).unwrap(), &shape(n), None, lineup);
            // 1 000 sealed bytes take 62 positions at least, unless fewer tokens are announced.
            let (plain, short, long) = (sized_net(2, 0), sized_net(2, 20), sized_net(2, 5_000));
            assert!(ok(&plain, 62, Lineup::H19) && !ok(&plain, 61, Lineup::H19));
            assert!(ok(&short, 20, Lineup::H19) && !ok(&short, 19, Lineup::H19));
            assert!(ok(&long, 5_000 + overhead, Lineup::H19) && !ok(&long, 5_001 + overhead, Lineup::H19));
            assert!(ok(&plain, 262_139, Lineup::H19) && !ok(&plain, 262_140, Lineup::H19));
            assert!(ok(&plain, 131_067, Lineup::H18) && !ok(&plain, 131_068, Lineup::H18));
        }

        #[test]
        fn an_announced_size_resumes_from_a_snapshot() {
            let net = sized_net(2, 2_000);
            let reserve = Some(crate::coinbase::TierReserve { reserve: 1, ask_average: 1 });
            let snap = ServiceLedgerSnapshot { tier_reserve: reserve, ..net.ledger.snapshot() };
            let bytes = snap.to_bytes();
            assert_eq!(bytes[0], SNAPSHOT_ENCODING_VERSION_PROMPT_PARTS);
            assert_eq!(ServiceLedgerSnapshot::from_bytes(&bytes).unwrap(), snap);
            assert_eq!(snap.pending.get(&RH).unwrap().prompt_tokens, 2_000);
            assert!(ServiceLedgerSnapshot::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        }

        /// Longest prompt and answer of `tier` at H19; a decision generates nothing.
        fn longest(tier: u8) -> (u32, u32) {
            use crate::config::params::{POM_TIERS_H19, context_floor, is_decision_model};
            let decision = is_decision_model(&POM_TIERS_H19[tier as usize].model_id, Lineup::H19);
            let g = if decision { 0 } else { max_tokens_cap(tier, Lineup::H19) };
            (context_floor(tier, Lineup::H19).unwrap() - g, g)
        }

        /// The whole audit of the longest answer of every tier fits the span, as the deadlines count it.
        #[test]
        fn the_longest_audit_fits_the_span() {
            for tier in 0..crate::config::params::H19_TIER_COUNT as u8 {
                let (p, g) = longest(tier);
                let first = TRACE_SEED_DELAY_DAA + first_opening_window_daa(tier, g, g, true, Lineup::H19) + attn_first_prompt_daa(p);
                let phase = TRACE_SEED_DELAY_DAA + attn_phase_window_daa(tier, g, p, p + g, Lineup::H19);
                let whole = first + ATTN_PHASES_RESERVED * phase;
                assert!(whole + 2 * ATTN_PHASE_BASE_DAA < AUDIT_SPAN_DAA, "tier {tier}: {whole}");
            }
        }

        #[test]
        fn from_h19_an_audit_follows_the_tokens_generated() {
            let (h18, h19) = (Lineup::H18, Lineup::H19);
            assert_eq!(first_opening_window_daa(2, 4_096, 100, true, h18), service_window_daa_at(2, 4_096, true));
            assert_eq!(first_opening_window_daa(2, 4_096, 100, true, h19), 3_000 + 3 * 85);
            assert_eq!(first_opening_window_daa(2, 50, 100, true, h19), 3_000 + 3 * 43);
            assert_eq!(attn_phase_window_daa(2, 4_096, 1_000, 1_100, h19), 3_000 + 100 + 2 * 85);
            assert_eq!(service_work_daa(5, 0, u32::MAX, h19), 2_868);
            assert_eq!(service_work_daa(5, 0, u32::MAX, h18), 1_434);
        }

        #[test]
        fn the_answer_cap_is_the_same_on_every_tier() {
            use crate::config::params::{DEEPSEEK_V4_1_FLASH_1214_MODEL_ID, INKLING_2_MINI_Q6_MODEL_ID, QWEN4_35B_A3B_MODEL_ID};
            for model in [INKLING_2_MINI_Q6_MODEL_ID, QWEN4_35B_A3B_MODEL_ID, DEEPSEEK_V4_1_FLASH_1214_MODEL_ID, [0xEE; 32]] {
                assert_eq!(model_max_tokens_cap(&model, Lineup::H19), 4_096);
                assert_eq!(model_max_tokens_cap(&model, Lineup::H18), 4_096);
            }
        }

        #[test]
        fn from_h19_a_compressed_answer_fits_its_trace() {
            for (h19, kept) in [(true, true), (false, false)] {
                let mut net = sized_net(2, 2_000);
                net.ledger.set_h19_activation(if h19 { 0 } else { u64::MAX });
                net.fold(101, chain(2), &[], &[]);
                let ev = |answer_len| {
                    let n = net.ledger.early_shapes.len();
                    let event = TraceResponseEvent {
                        response_txid: [n as u8; 32],
                        request_hash: RH,
                        responder: id(1),
                        escrow_pubkey: [0; 32],
                        trace_root: [1; 32],
                        n_prompt: 100,
                        n_pos: 300,
                        answer_len,
                        stage: 1,
                        tokens: true,
                        tokens_root: None,
                    };
                    let unsized_len = if net.ledger.lineup_at(100) == Lineup::H19 { 0 } else { u32::MAX };
                    let len = keryx_verifiable_inference::answer::text_len(event.answer_len, 200).unwrap_or(unsized_len);
                    let shape = TraceShape { n_prompt: 100, n_pos: 300, answer_len: len };
                    trace_shape_ok(net.ledger.pending.get(&RH).unwrap(), &shape, None, Lineup::H19)
                };
                assert_eq!(ev(500), kept, "200 tokens in 500 bytes");
                assert!(ev(1_608), "uncompressed");
                assert!(!ev(20_000), "far more text than its tokens");
            }
        }

        #[test]
        fn a_miner_whose_audits_leave_no_room_is_not_drawn() {
            let mut net = sized_net(4, 0);
            let room = 110 + AUDIT_SPAN_DAA;
            for m in 1..=2 {
                open_audit(&mut net, m, id(m), room);
                net.ledger.trace_audits.get_mut(&[m; 32]).unwrap().chain_start = room;
            }
            open_audit(&mut net, 3, id(3), 10_000);
            net.ledger.trace_audits.get_mut(&[3; 32]).unwrap().chain_start = 10_000;
            net.fold(101, chain(2), &[], &[]);
            net.fold(110, chain(3), &[], &[]);
            assert_eq!(cohort(&net, &RH), vec![id(3), id(4)]);
        }

        #[test]
        fn a_request_waits_while_every_miner_is_audit_bound() {
            let mut net = sized_net(2, 0);
            for m in 1..=2 {
                open_audit(&mut net, m, id(m), 100 + AUDIT_SPAN_DAA);
                net.ledger.trace_audits.get_mut(&[m; 32]).unwrap().chain_start = 100 + AUDIT_SPAN_DAA;
            }
            net.fold(101, chain(2), &[], &[]);
            net.fold(200, chain(3), &[], &[]);
            assert!(cohort(&net, &RH).is_empty() && net.ledger.pending_len() == 1);
            net.ledger.trace_audits.clear();
            net.fold(201, chain(4), &[], &[]);
            assert_eq!(cohort(&net, &RH), net.cohort);
        }

        #[test]
        fn the_answer_is_paid_and_the_silence_is_a_miss() {
            let mut net = draw_net(2);
            net.prompt_len = Some(1_000);
            net.ledger.set_h18_activation(0);
            net.ledger.set_h19_activation(0);
            net.fold(100, chain(1), &[(RH, 256)], &[]);
            net.fold(101, chain(2), &[], &[]);
            let end = net.window_end(&RH);
            let mut paid = net.fold(102, chain(3), &[], &[(RH, id(1), Some((100, 300)))]).rewards;
            let out = net.fold(end + 1, chain(4), &[], &[]);
            assert_eq!(Net::struck(&out), vec![id(2)]);
            paid.extend(out.rewards);
            assert_eq!(paid.iter().map(|r| (r.winner, r.amount)).collect::<Vec<_>>(), vec![(id(1), REWARD)]);
        }

        #[test]
        fn a_small_cohort_is_drawn_whole_at_once() {
            let mut net = draw_net(SERVICE_DRAW_MINERS as u8);
            net.fold(100, chain(1), &[(RH, 256)], &[]);
            net.fold(101, chain(2), &[], &[]);
            assert_eq!(cohort(&net, &RH), net.cohort);
            let end = net.window_end(&RH);
            assert_eq!(Net::struck(&net.fold(end + 1, chain(3), &[], &[])), net.cohort);
            net.fold(end + 2, chain(4), &[], &[]);
            assert_eq!(net.ledger.pending_len(), 0, "nobody is left to draw");
        }

        #[test]
        fn a_silent_round_is_relayed_to_other_miners_three_times_at_most() {
            let mut net = draw_net(20);
            net.fold(100, chain(1), &[(RH, 256)], &[]);
            net.fold(101, chain(2), &[], &[]);
            let mut daa = 110;
            let mut seen: Vec<Hash> = Vec::new();
            for round in 1..=SERVICE_DRAW_ROUNDS {
                net.fold(daa, chain(daa as u8), &[], &[]);
                let drawn = cohort(&net, &RH);
                assert_eq!(drawn.len(), SERVICE_DRAW_MINERS);
                assert!(drawn.iter().all(|m| !seen.contains(m)));
                seen.extend(drawn.iter().copied());
                assert_eq!(net.ledger.pending.get(&RH).unwrap().service_draw.as_ref().unwrap().round, round);
                let end = net.window_end(&RH);
                let out = net.fold(end + 1, chain(3), &[], &[]);
                assert_eq!(Net::struck(&out), drawn);
                assert!(out.rewards.is_empty());
                daa = end + 2;
            }
            assert_eq!(net.ledger.pending_len(), 0);
            assert!(daa < 100 + SERVICE_LEDGER_HORIZON_DAA);
        }

        #[test]
        fn a_relayed_request_pays_the_miner_that_answers_it() {
            let mut net = draw_net(20);
            net.fold(100, chain(1), &[(RH, 256)], &[]);
            net.fold(101, chain(2), &[], &[]);
            net.fold(110, chain(3), &[], &[]);
            let end = net.window_end(&RH);
            net.fold(end + 1, chain(4), &[], &[]);
            net.fold(end + 2, chain(5), &[], &[]);
            let drawn = cohort(&net, &RH);
            net.fold(end + 3, chain(6), &[], &[(RH, drawn[1], None)]);
            let end = net.window_end(&RH);
            let out = net.fold(end + 1, chain(7), &[], &[]);
            assert_eq!(out.rewards.iter().map(|r| (r.winner, r.amount)).collect::<Vec<_>>(), vec![(drawn[1], REWARD)]);
            assert_eq!(Net::struck(&out), vec![drawn[0], drawn[2]]);
            assert_eq!(net.ledger.pending_len(), 0);
        }

        #[test]
        fn a_relay_the_horizon_would_cut_is_not_asked() {
            let mut net = draw_net(20);
            net.fold(100, chain(1), &[(RH, 256)], &[]);
            net.fold(101, chain(2), &[], &[]);
            net.fold(110, chain(3), &[], &[]);
            let late = 100 + SERVICE_LEDGER_HORIZON_DAA - 5;
            assert_eq!(net.fold(late, chain(4), &[], &[]).misses.len(), SERVICE_DRAW_MINERS);
            assert!(net.fold(late + 1, chain(5), &[], &[]).misses.is_empty());
            assert_eq!(net.ledger.pending_len(), 0);
        }

        #[test]
        fn a_miner_owing_two_answers_is_drawn_last() {
            let mut net = draw_net(5);
            let request = |i: u8| [i; 32];
            for i in 1..=4u8 {
                net.fold(100 + i as u64, chain(i), &[(request(i), 256)], &[]);
            }
            for daa in 105..=114 {
                net.fold(daa, chain(daa as u8), &[], &[]);
            }
            let mut owed: std::collections::BTreeMap<Hash, usize> = Default::default();
            for i in 1..=4u8 {
                let drawn = cohort(&net, &request(i));
                let free: Vec<Hash> =
                    net.cohort.iter().filter(|m| owed.get(m).copied().unwrap_or(0) < SERVICE_DRAW_BUSY_REQUESTS).copied().collect();
                let expected = free.len().min(SERVICE_DRAW_MINERS);
                assert_eq!(drawn.iter().filter(|m| free.contains(m)).count(), expected, "request {i}");
                drawn.iter().for_each(|m| *owed.entry(*m).or_default() += 1);
            }
        }

        #[test]
        fn a_private_request_is_drawn_among_its_recipients() {
            let mut net = draw_net(12);
            net.recipients = (1..=10).map(id).collect();
            net.fold(100, chain(1), &[(RH, 256)], &[]);
            net.fold(101, chain(2), &[], &[]);
            net.cohort = (3..=14).map(id).collect();
            net.fold(110, chain(3), &[], &[]);
            let drawn = cohort(&net, &RH);
            assert_eq!(drawn.len(), SERVICE_DRAW_MINERS);
            assert!(drawn.iter().all(|m| (3..=10).map(id).any(|r| r == *m)), "sealed to it and still eligible");

            let mut net = draw_net(12);
            net.recipients = (1..=8).map(id).collect();
            net.fold(100, chain(1), &[(RH, 256)], &[]);
            assert!(net.fold(101, chain(2), &[], &[]).misses.is_empty());
            assert_eq!(net.ledger.pending_len(), 0, "more members left out than the tolerance");
        }

        #[test]
        fn a_miner_learns_whether_it_is_drawn() {
            let keys: Vec<[u8; 32]> = (1..=8u8).map(|i| [0x40 + i; 32]).collect();
            let mut net = draw_net(0);
            net.cohort = keys.iter().map(escrow_miner_key).collect();
            net.fold(100, chain(1), &[(RH, 256)], &[]);
            assert!(net.ledger.request_is_drawn(&RH));
            for k in &keys {
                assert_eq!(net.ledger.request_await_status(&RH, k), Some(RequestAwait::Undrawn));
                assert!(!net.ledger.response_admissible(&RH, k), "not before the draw");
            }
            net.fold(101, chain(2), &[], &[]);
            net.fold(110, chain(3), &[], &[]);
            let drawn = cohort(&net, &RH);
            let window_end_daa = net.window_end(&RH);
            let is_drawn = |k: &[u8; 32]| drawn.contains(&escrow_miner_key(k));
            for k in &keys {
                let expected = if is_drawn(k) { RequestAwait::Awaited { window_end_daa } } else { RequestAwait::Undrawn };
                assert_eq!(net.ledger.request_await_status(&RH, k), Some(expected));
                assert_eq!(net.ledger.response_admissible(&RH, k), is_drawn(k));
            }
            net.fold(111, chain(4), &[], &[(RH, drawn[0], None)]);
            for k in &keys {
                let waits = is_drawn(k) && escrow_miner_key(k) != drawn[0];
                let expected = if waits { RequestAwait::Awaited { window_end_daa } } else { RequestAwait::Closed };
                assert_eq!(net.ledger.request_await_status(&RH, k), Some(expected));
            }
        }

        #[test]
        fn a_request_from_before_the_draw_rule_keeps_its_whole_cohort() {
            let mut net = draw_net(10);
            net.service_draw = None;
            net.fold(100, chain(1), &[(RH, 256)], &[]);
            net.service_draw = Some(1);
            net.fold(101, chain(2), &[], &[]);
            assert_eq!(cohort(&net, &RH), net.cohort);
            assert!(net.ledger.snapshot().to_bytes()[0] < SNAPSHOT_ENCODING_VERSION_SERVICE_DRAW);
            let end = net.window_end(&RH);
            assert_eq!(Net::struck(&net.fold(end + 1, chain(3), &[], &[])), net.cohort);
            assert_eq!(net.ledger.pending_len(), 0, "never relayed");
        }

        #[test]
        fn a_service_draw_resumes_from_a_snapshot_at_every_step() {
            let reserve = Some(crate::coinbase::TierReserve { reserve: 1, ask_average: 1 });
            let mut net = draw_net(20);
            net.fold(100, chain(1), &[(RH, 256)], &[]);
            let mut other = draw_net(20);
            let mut daa = 100;
            for step in 0..24u8 {
                let snap = ServiceLedgerSnapshot { tier_reserve: reserve, ..net.ledger.snapshot() };
                let bytes = snap.to_bytes();
                let parsed = ServiceLedgerSnapshot::from_bytes(&bytes).unwrap();
                assert_eq!(parsed, snap);
                if net.ledger.pending_len() > 0 {
                    assert_eq!(bytes[0], SNAPSHOT_ENCODING_VERSION_SERVICE_DRAW);
                    assert!(ServiceLedgerSnapshot::from_bytes(&bytes[..bytes.len() - 1]).is_err());
                    let mut older = bytes.clone();
                    older[0] = SNAPSHOT_ENCODING_VERSION_SEL_PARTS;
                    assert!(ServiceLedgerSnapshot::from_bytes(&older).is_err());
                }
                other.ledger.restore_snapshot(&parsed);
                daa = net.ledger.pending.get(&RH).and_then(|r| r.audit.as_ref()).map_or(daa + 4, |a| a.window_end_daa + 1);
                let (a, b) = (net.fold(daa, chain(step), &[], &[]), other.fold(daa, chain(step), &[], &[]));
                assert_eq!(Net::struck(&a), Net::struck(&b));
                assert_eq!(net.ledger.pending, other.ledger.pending);
            }
            assert_eq!(net.ledger.pending_len(), 0);
        }

        fn keyless_net(n: u8) -> Net {
            let mut net = draw_net(n);
            net.key_requests = vec![(RH, [7; 66])];
            net
        }

        fn release(net: &Net, valid: bool) -> KeyReleaseEvent {
            let key = net.ledger.awaited_key(&RH).unwrap();
            KeyReleaseEvent { request_hash: RH, round: key.round, escrows: key.escrows, block: Hash::from_bytes([if valid { 7 } else { 8 }; 32]) }
        }

        #[test]
        fn a_keyless_request_is_armed_by_the_release_of_its_key() {
            for n in [2u8, 10] {
                let mut net = keyless_net(n);
                net.fold(100, chain(1), &[(RH, 256)], &[]);
                assert_eq!(net.ledger.awaited_key(&RH), None, "drawn by a later block");
                (101..=111).for_each(|daa| { net.fold(daa, chain(2), &[], &[]); });
                let key = net.ledger.awaited_key(&RH).unwrap();
                assert_eq!((key.round, key.escrows.len()), (1, (n as usize).min(SERVICE_DRAW_MINERS)));
                assert!(cohort(&net, &RH).is_empty());
                assert_eq!(net.ledger.key_release_block(&RH), None);

                // Neither an invalid release, nor one of another round or set, arms it.
                let good = release(&net, true);
                let mut refused = vec![release(&net, false), KeyReleaseEvent { round: 2, ..good.clone() }];
                refused.push(KeyReleaseEvent { escrows: good.escrows[1..].to_vec(), ..good.clone() });
                refused.push(KeyReleaseEvent { escrows: (1..=n + 1).map(id).collect(), ..good.clone() });
                net.key_releases = refused;
                net.fold(200, chain(3), &[], &[]);
                assert_eq!(net.ledger.awaited_key(&RH), Some(key.clone()));

                net.key_releases = vec![release(&net, false), good.clone(), good.clone()];
                net.fold(300, chain(4), &[], &[]);
                assert_eq!(cohort(&net, &RH), key.escrows);
                assert!(net.window_end(&RH) > 300, "the window starts at the release");
                assert_eq!(net.ledger.awaited_key(&RH), None);
                assert_eq!(net.ledger.key_release_block(&RH), Some((1, good.block)));
                assert_eq!(net.ledger.key_release_awaited(&RH, 1, &good.escrows), Some(false));
            }
        }

        fn weighted(n: u8) -> Vec<(Hash, Hash, u64)> {
            (1..=n).map(|i| (id(i), id(i), 1)).collect()
        }

        /// Names the miners ranked `at` for the next request of `net`.
        fn name(net: &mut Net, n: u8, at: &[usize]) -> Vec<Hash> {
            let ranked = rank_named_miners(&[0; 36], &weighted(n));
            let mut named: Vec<Hash> = at.iter().map(|i| ranked[*i]).collect();
            named.sort_unstable();
            net.recipients = Vec::new();
            net.named = vec![(RH, named.clone(), Hash::from_bytes([7; 32]))];
            named
        }

        #[test]
        fn a_named_request_is_armed_by_the_next_block_whatever_its_hash() {
            for hash in [2u8, 3, 4] {
                let mut net = keyless_net(10);
                let named = name(&mut net, 10, &[0, 1, 2]);
                net.fold(100, chain(hash), &[(RH, 256)], &[]);
                assert_eq!(net.ledger.awaited_key(&RH), None, "nothing to release");
                assert_eq!(net.ledger.next_key_round(&RH), None);
                let pending = net.ledger.pending.clone();
                let snap = ServiceLedgerSnapshot::from_bytes(&net.ledger.snapshot().to_bytes()).unwrap();
                net.ledger.restore_snapshot(&snap);
                assert_eq!(net.ledger.pending, pending);
                net.named.clear();
                net.fold(101, chain(hash + 10), &[], &[]);
                assert_eq!(cohort(&net, &RH), named);
                assert_eq!(net.ledger.key_release_block(&RH), None);
                // Nobody answers: other miners are drawn, and await their key.
                let mut daa = net.window_end(&RH) + 1;
                assert_eq!(Net::struck(&net.fold(daa, chain(hash), &[], &[])), named);
                while net.ledger.awaited_key(&RH).is_none() {
                    daa += 1;
                    net.fold(daa, chain(hash), &[], &[]);
                }
                let next = net.ledger.awaited_key(&RH).unwrap();
                assert_eq!(next.round, 2);
                assert!(next.escrows.iter().all(|e| !named.contains(e)));
            }
        }

        #[test]
        fn a_list_its_requester_may_not_name_is_left_to_the_draw() {
            // Two of three, or others of the first ranks, still stand.
            for (at, stands) in [
                (&[0usize, 1][..], true),
                (&[1, 4, 5], true),
                (&[0], false),
                (&[0, 1, 9], false),
                (&[0, 1, 2, 3], false),
            ] {
                let mut net = keyless_net(10);
                let named = name(&mut net, 10, at);
                net.fold(100, chain(2), &[(RH, 256)], &[]);
                net.named.clear();
                net.fold(101, chain(3), &[], &[]);
                assert_eq!(cohort(&net, &RH), if stands { named } else { Vec::new() }, "{at:?}");
                (102..=112).for_each(|daa| { net.fold(daa, chain(3), &[], &[]); });
                assert_eq!(net.ledger.awaited_key(&RH).map(|k| k.round), (!stands).then_some(1), "{at:?}");
            }
        }

        #[test]
        fn a_named_miner_answers_for_every_key_it_was_named_with_only() {
            let seed = [1; 36];
            let mut pool = weighted(6);
            pool.push((id(1), id(101), 9));
            pool.push((id(2), id(102), 9));
            let named = named_miners(&seed, &pool);
            let mut escrows: Vec<Hash> = named.iter().map(|(_, e)| *e).collect();
            escrows.sort_unstable();
            assert_eq!(accepted_named_miners(&seed, pool.clone(), &escrows), Some(named.clone()));
            // A miner with a key left out is not bound; with two left out the list falls.
            let twofold = vec![(id(1), id(1), 50), (id(1), id(101), 50), (id(2), id(2), 50), (id(3), id(3), 50)];
            let without = |gone: &[Hash]| {
                let mut kept: Vec<Hash> = twofold.iter().map(|p| p.1).filter(|e| !gone.contains(e)).collect();
                kept.sort_unstable();
                accepted_named_miners(&seed, twofold.clone(), &kept)
            };
            assert_eq!(without(&[]).unwrap().len(), 4);
            assert_eq!(without(&[id(101)]), Some(vec![(id(2), id(2)), (id(3), id(3))]));
            assert_eq!(without(&[id(101), id(2)]), None);
        }

        #[test]
        fn the_rank_follows_the_blocks_produced_and_moves_little() {
            let pool: Vec<(Hash, Hash, u64)> = vec![(id(1), id(1), 300), (id(2), id(2), 100), (id(3), id(3), 100), (id(4), id(4), 100)];
            let grown: Vec<(Hash, Hash, u64)> = pool.iter().map(|(a, b, n)| (*a, *b, n + 3)).collect();
            let split: Vec<(Hash, Hash, u64)> = pool.iter().flat_map(|(a, b, n)| [(*a, *b, n / 2), (*a, id(99), n - n / 2)]).collect();
            let (mut first, mut moved) = (0, 0);
            for i in 0..600u32 {
                let mut seed = [0u8; 36];
                seed[..4].copy_from_slice(&i.to_le_bytes());
                let ranked = rank_named_miners(&seed, &pool);
                first += (ranked[0] == id(1)) as u32;
                moved += (ranked != rank_named_miners(&seed, &grown)) as u32;
                assert_eq!(ranked, rank_named_miners(&seed, &split), "keys do not add weight");
            }
            assert!((240..360).contains(&first), "{first}");
            assert!(moved < 60, "{moved}");
        }

        #[test]
        fn a_busy_miner_is_not_bound_by_its_name() {
            let mut net = keyless_net(10);
            let named = name(&mut net, 10, &[0, 1, 2]);
            let held: Vec<[u8; 32]> = (1..=SERVICE_DRAW_BUSY_REQUESTS as u8).map(|i| [0xB0 + i; 32]).collect();
            for rh in &held {
                let audit = Audit { cohort: vec![named[0]], delegations: vec![(named[0], named[0])], responded: vec![], window_end_daa: 1_000, v3: None };
                net.fold(99, chain(1), &[(*rh, 256)], &[]);
                net.ledger.pending.get_mut(rh).unwrap().audit = Some(audit);
            }
            net.fold(100, chain(2), &[(RH, 256)], &[]);
            net.named.clear();
            net.fold(101, chain(3), &[], &[]);
            assert_eq!(cohort(&net, &RH), named[1..]);
        }

        #[test]
        fn nobody_is_struck_when_the_key_is_never_released() {
            let mut net = keyless_net(10);
            net.fold(100, chain(1), &[(RH, 256)], &[]);
            let mut struck = 0;
            for daa in 101..=100 + SERVICE_DRAW_DELAY_DAA + KEY_RELEASE_WINDOW_DAA + 5 {
                struck += net.fold(daa, chain(2), &[], &[]).misses.len();
            }
            assert_eq!((struck, net.ledger.pending_len()), (0, 0));
        }

        #[test]
        fn a_silent_round_awaits_the_key_for_other_miners() {
            let mut net = keyless_net(10);
            net.fold(100, chain(1), &[(RH, 256)], &[]);
            let (mut daa, mut seen) = (101, std::collections::BTreeSet::new());
            for round in 1..=SERVICE_DRAW_ROUNDS {
                while net.ledger.awaited_key(&RH).is_none() {
                    net.fold(daa, chain(round), &[], &[]);
                    daa += 1;
                }
                let good = release(&net, true);
                assert_eq!(good.round, round);
                assert!(good.escrows.iter().all(|e| seen.insert(*e)), "never drawn twice");
                net.key_releases = vec![good.clone()];
                net.fold(daa, chain(round), &[], &[]);
                net.key_releases.clear();
                assert_eq!(cohort(&net, &RH), good.escrows);
                daa = net.window_end(&RH) + 1;
                assert_eq!(Net::struck(&net.fold(daa, chain(round), &[], &[])), good.escrows);
                daa += 1;
            }
            assert_eq!(net.ledger.pending_len(), 0);
        }

        #[test]
        fn a_keyless_control_request_awaits_its_key_for_the_whole_cohort() {
            let mut net = keyless_net(10);
            net.control = vec![RH];
            net.fold(100, chain(1), &[(RH, 256)], &[]);
            net.fold(101, chain(2), &[], &[]);
            assert_eq!(net.ledger.awaited_key(&RH).unwrap().escrows, (1..=10).map(id).collect::<Vec<_>>());
            net.key_releases = vec![release(&net, true)];
            net.fold(102, chain(2), &[], &[]);
            assert_eq!(cohort(&net, &RH).len(), 10);
        }

        #[test]
        fn a_keyless_request_resumes_from_a_snapshot_at_every_step() {
            let reserve = Some(crate::coinbase::TierReserve { reserve: 1, ask_average: 1 });
            let (mut net, mut other) = (keyless_net(20), keyless_net(20));
            net.fold(100, chain(1), &[(RH, 256)], &[]);
            let mut daa = 100;
            let (mut awaited, mut armed) = (0, 0);
            for step in 0..60u8 {
                let rates = (step % 2 == 0).then(crate::krx_rate::KrxRates::default);
                let snap = ServiceLedgerSnapshot { tier_reserve: reserve, krx_rates: rates, ..net.ledger.snapshot() };
                let bytes = snap.to_bytes();
                let parsed = ServiceLedgerSnapshot::from_bytes(&bytes).unwrap();
                assert_eq!(parsed, snap);
                if net.ledger.pending_len() > 0 {
                    assert_eq!(bytes[0], SNAPSHOT_ENCODING_VERSION_KEYS);
                    (1..60).for_each(|cut| assert!(ServiceLedgerSnapshot::from_bytes(&bytes[..bytes.len() - cut]).is_err()));
                }
                other.ledger.restore_snapshot(&parsed);
                let releases = net.ledger.awaited_key(&RH).map(|_| release(&net, true));
                awaited += releases.is_some() as u32;
                net.key_releases = releases.into_iter().collect();
                other.key_releases = net.key_releases.clone();
                daa = net.ledger.pending.get(&RH).and_then(|r| r.audit.as_ref()).map_or(daa + 4, |a| { armed += 1; a.window_end_daa + 1 });
                let (a, b) = (net.fold(daa, chain(step), &[], &[]), other.fold(daa, chain(step), &[], &[]));
                assert_eq!(Net::struck(&a), Net::struck(&b));
                assert_eq!(net.ledger.pending, other.ledger.pending);
            }
            assert_eq!((net.ledger.pending_len(), awaited, armed), (0, 3, 3));
        }

        #[test]
        fn an_awaited_key_keeps_the_audit_room_of_its_miners() {
            let taken = |keyless: bool| {
                let mut net = draw_net(3);
                (net.tier, net.prompt_len) = (5, Some(60_000));
                let requests: Vec<([u8; 32], u32)> = (1..=60u8).map(|i| ([i; 32], 4_096)).collect();
                if keyless {
                    net.key_requests = requests.iter().map(|(rh, _)| (*rh, [7; 66])).collect();
                }
                net.fold(100, chain(1), &requests, &[]);
                (101..=100 + SERVICE_DRAW_DELAY_DAA + 5).for_each(|daa| { net.fold(daa, chain(2), &[], &[]); });
                requests.iter().filter(|(rh, _)| if keyless { net.ledger.awaited_key(rh).is_some() } else { !cohort(&net, rh).is_empty() }).count()
            };
            let armed = taken(false);
            assert!(armed > 0 && armed < 60, "{armed}");
            assert_eq!(taken(true), armed);
        }

        #[test]
        fn only_the_miners_awaited_may_answer_before_the_key_is_taken() {
            let mut net = keyless_net(10);
            net.fold(100, chain(1), &[(RH, 256)], &[]);
            let strangers: Vec<Answer> = (50..=250).map(|i| (RH, id(i), Some((10, 200)))).collect();
            net.fold(101, chain(2), &[], &strangers);
            (102..=111).for_each(|daa| { net.fold(daa, chain(2), &[], &[]); });
            let drawn = net.ledger.awaited_key(&RH).unwrap().escrows;
            net.fold(112, chain(2), &[], &strangers);
            assert!(net.ledger.pending[&RH].early_responders.is_empty() && net.ledger.trace_audits.is_empty());

            net.key_releases = vec![release(&net, true)];
            net.fold(113, chain(2), &[], &[(RH, drawn[0], Some((10, 200)))]);
            assert_eq!(net.ledger.pending[&RH].audit.as_ref().unwrap().responded, vec![drawn[0]], "one block carries the key and the answer");
        }

        #[test]
        fn a_release_never_goes_past_its_escrow_keys() {
            let key = |i: u16, k: u16| Hash::from_u64_word(((i as u64) << 32) | k as u64 + 1);
            let pool = |ids: u16, keys: u16| -> Vec<(Hash, Hash, u64)> {
                (0..ids).flat_map(|i| (0..keys).map(move |k| (key(i, 9_999), key(i, k), k as u64))).collect()
            };
            assert_eq!(key_holders(pool(3, 5)).len(), 15);
            let kept = key_holders(pool(3, 200));
            assert_eq!(kept.len(), 126);
            assert!((0..3).all(|i| kept.contains(&(key(i, 9_999), key(i, 199))) && !kept.contains(&(key(i, 9_999), key(i, 0)))));
            assert_eq!(key_holders(pool(200, 2)).len(), KEY_RELEASE_MAX_ESCROWS);
            assert!(key_holders(Vec::new()).is_empty());
            for n in [0, 3, 128] {
                assert_eq!(control_key_holders(&RH, pool(n, 2)), key_holders(pool(n, 2)));
            }
        }

        #[test]
        fn control_requests_reach_every_miner_of_a_large_tier() {
            let mut seen: std::collections::BTreeSet<Hash> = Default::default();
            for r in 1..=40u8 {
                let rh = [r; 32];
                let mut net = draw_net(200);
                net.key_requests = vec![(rh, [7; 66])];
                net.control = vec![rh];
                net.fold(100, chain(r), &[(rh, 256)], &[]);
                net.fold(101, chain(r + 1), &[], &[]);
                let escrows = net.ledger.awaited_key(&rh).unwrap().escrows;
                assert_eq!(escrows.len(), KEY_RELEASE_MAX_ESCROWS);
                seen.extend(escrows);
            }
            assert_eq!(seen.len(), 200);
        }

        #[test]
        fn a_warmup_fold_draws_the_same_miners() {
            let (mut live, mut warm) = (draw_net(20), draw_net(20));
            let mut daa = 100;
            for step in 0..24u8 {
                let requests: &[([u8; 32], u32)] = if step == 0 { &[(RH, 256)] } else { &[] };
                live.fold(daa, chain(step), requests, &[]);
                warm.fold_with(daa, chain(step), requests, &[], true);
                assert_eq!(live.ledger.pending, warm.ledger.pending);
                daa = live.ledger.pending.get(&RH).and_then(|r| r.audit.as_ref()).map_or(daa + 4, |a| a.window_end_daa + 1);
            }
            assert_eq!(live.ledger.pending_len(), 0);
        }

        /// The same traced response accepted twice by one chain block, as an input-less
        /// transaction merged from two blocks of the mergeset.
        fn twice(a: Hash) -> Vec<Answer> {
            vec![(RH, a, Some((100, 300))), (RH, a, Some((100, 300)))]
        }

        #[test]
        fn a_response_accepted_twice_after_the_arming_is_credited_once() {
            let a = id(1);
            let mut net = Net::new(false, false, vec![a]);
            net.dedup = true;
            net.fold(100, chain(0), &[(RH, 256)], &[]);
            net.fold(101, chain(0), &[], &[]);
            net.fold(102, chain(0), &[], &twice(a));
            assert_eq!(net.ledger.pending.get(&RH).unwrap().audit.as_ref().unwrap().responded, vec![a]);
            assert_eq!(net.ledger.trace_audits.len(), 1);
            let end = net.window_end(&RH);
            assert!(net.fold(end + 1, chain(0), &[], &[]).misses.is_empty());
        }

        #[test]
        fn a_response_accepted_twice_with_its_request_is_credited_at_the_arming() {
            let a = id(1);
            let mut net = Net::new(false, false, vec![a]);
            net.dedup = true;
            net.fold(100, chain(0), &[(RH, 256)], &twice(a));
            net.fold(101, chain(0), &[], &[]);
            assert_eq!(net.ledger.pending.get(&RH).unwrap().audit.as_ref().unwrap().responded, vec![a]);
            let end = net.window_end(&RH);
            assert!(net.fold(end + 1, chain(0), &[], &[]).misses.is_empty());
        }

        #[test]
        fn a_response_is_awaited_until_its_member_is_credited() {
            let pk = [0x5Bu8; 32];
            let a = escrow_miner_key(&pk);
            let mut net = Net::new(false, false, vec![a]);
            assert_eq!(net.ledger.awaited_response_deadline(&RH, &pk), None);
            net.fold(100, chain(0), &[(RH, 256)], &[]);
            net.fold(101, chain(0), &[], &[]);
            let end = net.window_end(&RH);
            assert_eq!(net.ledger.awaited_response_deadline(&RH, &pk), Some(end));
            assert_eq!(net.ledger.awaited_response_deadline(&RH, &[0x5Cu8; 32]), None);
            net.fold(102, chain(0), &[], &[(RH, a, None)]);
            assert_eq!(net.ledger.awaited_response_deadline(&RH, &pk), None);
        }

        #[test]
        fn request_await_status_tells_unknown_from_closed() {
            let pk = [0x5Bu8; 32];
            let a = escrow_miner_key(&pk);
            let mut net = Net::new(false, false, vec![a]);
            assert_eq!(net.ledger.request_await_status(&RH, &pk), None);
            net.fold(100, chain(0), &[(RH, 256)], &[]);
            assert_eq!(net.ledger.request_await_status(&RH, &pk), Some(RequestAwait::Awaited { window_end_daa: 0 }));
            net.fold(101, chain(0), &[], &[]);
            let end = net.window_end(&RH);
            assert_eq!(net.ledger.request_await_status(&RH, &pk), Some(RequestAwait::Awaited { window_end_daa: end }));
            assert_eq!(net.ledger.request_await_status(&RH, &[0x5Cu8; 32]), Some(RequestAwait::Closed));
            net.fold(102, chain(0), &[], &[(RH, a, None)]);
            assert_eq!(net.ledger.request_await_status(&RH, &pk), Some(RequestAwait::Closed));
        }

        #[test]
        fn responders_with_the_same_trace_root_are_both_credited() {
            let (a, b) = (id(1), id(2));
            let mut net = Net::new(false, false, vec![a, b]);
            net.same_root = true;
            net.fold(100, chain(0), &[(RH, 256)], &[]);
            net.fold(101, chain(0), &[], &[]);
            net.fold(102, chain(0), &[], &[(RH, a, Some((100, 300)))]);
            net.fold(103, chain(0), &[], &[(RH, b, Some((100, 300)))]);
            let end = net.window_end(&RH);
            assert!(Net::struck(&net.fold(end + 1, chain(0), &[], &[])).is_empty());
        }

        #[test]
        fn v3_work_matches_the_measured_coefficients() {
            assert_eq!(service_work_daa(2, 5_000, 2_048, Lineup::H14), 100 + 1_741);
            assert_eq!(service_window_daa_v3(2, 5_000, 2_048, Lineup::H14), 1_991);
            assert_eq!(reward_draw_window_daa(2, 5_000, 2_048, Lineup::H14), 996);
            assert_eq!(service_window_daa_v3(4, 5_000, 2_048, Lineup::H14), 150 + 100 + 717);
            assert_eq!(reward_draw_window_daa(4, 5_000, 2_048, Lineup::H14), 484);
            assert_eq!(service_work_daa(1, 0, 4_096, Lineup::H14), service_work_daa(1, 0, 10_000, Lineup::H14));
            assert_eq!(service_work_daa(2, 5_000, 2_048, Lineup::H19), 250 + 1_741);
            assert_eq!(service_work_daa(2, 5_000, 2_048, Lineup::H18), 100 + 1_741);
            assert_eq!(super::super::prompt_tokens_bound(3, 500, Lineup::H18), 500);
            assert_eq!(super::super::prompt_tokens_bound(3, 500, Lineup::H19), 5_000);
            assert_eq!(super::super::prompt_tokens_bound(3, 66_000, Lineup::H19), 65_536);
            assert_eq!(super::super::prompt_tokens_bound(3, 0, Lineup::H19), 0);
            // Three rounds at full context and budget fit the ledger horizon.
            for tier in 0..crate::config::params::H19_TIER_COUNT as u8 {
                let (p, g) = longest(tier);
                let rounds = 3 * (service_window_daa_v3(tier, p, g, Lineup::H19) + SERVICE_DRAW_DELAY_DAA);
                assert!(PROMPT_PARTS_WINDOW_DAA + rounds < SERVICE_LEDGER_HORIZON_DAA, "tier {tier}");
            }
        }

        #[test]
        fn without_the_draw_the_first_credit_wins() {
            let (a, b) = (id(1), id(2));
            let mut net = Net::new(false, false, vec![a, b]);
            net.fold(100, chain(0), &[(RH, 256)], &[]);
            net.fold(101, chain(0), &[], &[]);
            let out = net.fold(102, chain(0), &[], &[(RH, b, None)]);
            assert_eq!(out.rewards.iter().map(|r| r.winner).collect::<Vec<_>>(), vec![b]);
        }

        #[test]
        fn the_draw_picks_among_members_credited_within_its_window() {
            let (a, b, c) = (id(1), id(2), id(3));
            let mut net = Net::new(true, false, vec![a, b, c]);
            net.fold(100, chain(0), &[(RH, 256)], &[]);
            net.fold(101, chain(0), &[], &[]);
            assert!(net.fold(102, chain(0), &[], &[(RH, b, None)]).rewards.is_empty());
            let close = 102 + reward_draw_window_daa(0, 0, 256, Lineup::H14);
            assert_eq!(close, 102 + 191);
            assert!(net.fold(close - 1, chain(0), &[], &[(RH, a, None)]).rewards.is_empty());
            let closing = chain(9);
            let out = net.fold(close, closing, &[], &[(RH, c, None)]);
            let winner = [a, b, c][assign_index(&reward_draw_seed(&closing, &RH), 3).unwrap()];
            assert_eq!(out.rewards.len(), 1);
            assert_eq!(out.rewards[0].winner, winner);
            assert_eq!(out.rewards[0].amount, REWARD);
            assert_eq!(net.ledger.pending.get(&RH).unwrap().winner, Some(winner));
            assert!(net.ledger.pending.get(&RH).unwrap().draw.is_none());
        }

        #[test]
        fn a_member_credited_after_the_close_is_not_a_candidate() {
            let (a, b) = (id(1), id(2));
            let mut net = Net::new(true, false, vec![a, b]);
            net.fold(100, chain(0), &[(RH, 256)], &[]);
            net.fold(101, chain(0), &[], &[]);
            net.fold(102, chain(0), &[], &[(RH, a, None)]);
            let close = 102 + reward_draw_window_daa(0, 0, 256, Lineup::H14);
            let out = net.fold(close, chain(9), &[], &[]);
            assert_eq!(out.rewards[0].winner, a);
            assert!(net.fold(close + 1, chain(9), &[], &[(RH, b, None)]).rewards.is_empty());
        }

        #[test]
        fn early_answers_open_the_draw_at_the_arming() {
            let (a, b) = (id(1), id(2));
            let mut net = Net::new(true, false, vec![a, b]);
            net.fold(100, chain(0), &[(RH, 256)], &[(RH, a, None), (RH, b, None)]);
            assert!(net.fold(101, chain(0), &[], &[]).rewards.is_empty());
            let draw = net.ledger.pending.get(&RH).unwrap().draw.clone().unwrap();
            assert_eq!(draw.open_daa, 101);
            assert_eq!(draw.candidates.len(), 2);
        }

        fn open_audit(net: &mut Net, key: u8, responder: Hash, deadline_daa: u64) {
            let audit = super::super::TraceAudit {
                request_hash: RH,
                responder,
                escrow_pubkey: [0u8; 32],
                trace_root: [0u8; 32],
                n_prompt: 4,
                n_pos: 9,
                accepted_daa: 102,
                tier: 0,
                max_tokens: 256,
                identities: vec![responder],
                seed: Some([9; 32]),
                deadline_daa,
                pieces: 0,
                attn: None,
                trace_parts: 0,
                sel_parts: 0,
                chain_start: 0,
                answer_root: None,
            };
            net.ledger.trace_audits.insert([key; 32], audit);
        }

        #[test]
        fn a_request_answered_before_its_model_changes_is_still_paid() {
            use crate::model_schedule::{ModelSchedule, h19_model};
            let params = crate::reward_grid::RewardGridParams { key: Default::default(), tier_notice: 0, holder_notice: 0, model_notice: 4, model_lock: 0 };
            let mut model = h19_model(0).unwrap();
            model.model_id = [0xa1; 32];
            let schedule = ModelSchedule::record(None, 100, &params, &model);
            let (a, b) = (id(1), id(2));
            for answered in [false, true] {
                let mut net = Net::new(true, true, vec![a, b]);
                net.ledger.set_h19_activation(0);
                net.ledger.set_models(schedule);
                net.fold(100, chain(0), &[(RH, 256)], &[]);
                net.fold(101, chain(0), &[], &[]);
                let answers = [(RH, a, None), (RH, b, None)];
                net.fold(102, chain(0), &[], if answered { &answers } else { &[] });
                let close = net.ledger.pending.get(&RH).unwrap().draw.as_ref().map_or(200, |d| d.close_daa);
                assert!(close > 104);
                assert!(net.fold(104, chain(9), &[], &[]).rewards.is_empty());
                assert!(!net.ledger.pending.contains_key(&RH));
                assert_eq!(net.ledger.held_draws.len(), answered as usize);
                assert!(net.fold(close - 1, chain(9), &[], &[]).rewards.is_empty());
                let out = net.fold(close, chain(9), &[], &[]);
                assert_eq!(out.rewards.iter().map(|r| r.amount).collect::<Vec<_>>(), if answered { vec![REWARD] } else { vec![] });
                assert!(net.ledger.held_draws.is_empty());
            }
        }

        #[test]
        fn a_draw_waits_for_the_audit_of_its_candidates() {
            let (a, b) = (id(1), id(2));
            let mut net = Net::new(true, true, vec![a, b]);
            net.fold(100, chain(0), &[(RH, 256)], &[]);
            net.fold(101, chain(0), &[], &[]);
            net.fold(102, chain(0), &[], &[(RH, a, None), (RH, b, None)]);
            open_audit(&mut net, 0xAA, a, 9_999);
            let end = net.window_end(&RH);
            assert!(net.fold(end + 1, chain(9), &[], &[]).rewards.is_empty());
            assert!(!net.ledger.pending.contains_key(&RH), "the request leaves at the end of its window");
            assert_eq!(net.ledger.held_draws.len(), 1, "an audit still open holds the draw");

            let snap = net.ledger.snapshot();
            let bytes = snap.to_bytes();
            assert_eq!(bytes[0], super::super::SNAPSHOT_ENCODING_VERSION_HELD);
            assert_eq!(ServiceLedgerSnapshot::from_bytes(&bytes).unwrap(), snap);
            assert!(net.fold(end + 2, chain(9), &[], &[]).rewards.is_empty());

            // The audit sanctions its responder: only the other candidate remains.
            net.ledger.trace_audits.clear();
            net.ledger.drop_draw_candidates(&RH, &[a]);
            let out = net.fold(end + 3, chain(9), &[], &[]);
            assert_eq!(out.rewards.iter().map(|r| (r.winner, r.amount)).collect::<Vec<_>>(), vec![(b, REWARD)]);
            assert!(net.ledger.held_draws.is_empty());
            assert_ne!(net.ledger.snapshot().to_bytes()[0], super::super::SNAPSHOT_ENCODING_VERSION_HELD);
        }

        #[test]
        fn a_traced_answer_with_its_request_holds_a_short_draw_until_drawn() {
            let a = id(1);
            let mut net = Net::new(true, true, vec![a]);
            net.fold(100, chain(0), &[(RH, 16)], &[(RH, a, Some((4, 20)))]);
            net.fold(101, chain(0), &[], &[]);
            let close = net.ledger.pending.get(&RH).unwrap().draw.as_ref().unwrap().close_daa;
            assert!(close < 100 + TRACE_SEED_DELAY_DAA);
            let paid = (net.window_end(&RH) + 1).max(100 + TRACE_SEED_DELAY_DAA);
            for daa in 102..paid {
                assert!(net.fold(daa, chain(9), &[], &[]).rewards.is_empty(), "paid at {daa} before its window ends and its audit is drawn");
            }
            let out = net.fold(paid, chain(9), &[], &[]);
            assert_eq!(out.rewards.iter().map(|r| r.winner).collect::<Vec<_>>(), vec![a]);
        }

        #[test]
        fn an_untraced_answer_under_the_audit_rule_is_no_draw_candidate() {
            let (a, b) = (id(1), id(2));
            let mut net = Net::new(true, true, vec![a, b]);
            net.audit_all = true;
            net.fold(100, chain(0), &[(RH, 256)], &[(RH, a, None)]);
            net.fold(101, chain(0), &[], &[]);
            assert!(net.ledger.pending.get(&RH).unwrap().draw.is_none(), "an early untraced answer opens no draw");
            net.fold(102, chain(0), &[], &[(RH, b, None)]);
            assert!(net.ledger.pending.get(&RH).unwrap().draw.is_none(), "nor a later one");
        }

        #[test]
        fn an_answer_accepted_long_before_its_request_counts_only_once_sent_again() {
            let a = id(1);
            let mut net = Net::new(true, true, vec![a]);
            net.audit_all = true;
            net.sanction = true;
            net.fold(0, chain(0), &[], &[(RH, a, Some((4, 20)))]);
            for daa in 1..150 {
                net.fold(daa, chain(0), &[], &[]);
            }
            assert!(net.ledger.trace_audits.is_empty(), "no request to bind the audit to");
            net.fold(150, chain(0), &[(RH, 256)], &[]);
            net.fold(151, chain(0), &[], &[]);
            let req = net.ledger.pending.get(&RH).unwrap();
            assert!(req.audit.as_ref().unwrap().responded.is_empty(), "an answer that escaped its audit does not count");
            assert!(req.draw.is_none(), "an answer that escaped its audit draws nothing");
            net.fold(152, chain(0), &[], &[(RH, a, Some((4, 20)))]);
            assert_eq!(net.ledger.pending.get(&RH).unwrap().audit.as_ref().unwrap().responded, vec![a], "sent again, it counts");
        }

        #[test]
        fn a_held_draw_drops_the_candidates_still_unjudged_at_its_horizon() {
            let (a, b) = (id(1), id(2));
            let mut net = Net::new(true, true, vec![a, b]);
            net.fold(100, chain(0), &[(RH, 256)], &[]);
            net.fold(101, chain(0), &[], &[]);
            net.fold(102, chain(0), &[], &[(RH, a, None), (RH, b, None)]);
            open_audit(&mut net, 0xAA, a, u64::MAX / 2);
            let end = net.window_end(&RH);
            net.fold(end + 1, chain(9), &[], &[]);
            let open = net.ledger.held_draws.get(&RH).unwrap().draw.open_daa;
            assert!(net.fold(open + super::super::HELD_DRAW_HORIZON_DAA - 1, chain(9), &[], &[]).rewards.is_empty());
            let out = net.fold(open + super::super::HELD_DRAW_HORIZON_DAA, chain(9), &[], &[]);
            assert_eq!(out.rewards.iter().map(|r| r.winner).collect::<Vec<_>>(), vec![b]);
        }

        #[test]
        fn a_draw_with_no_candidate_left_burns_the_reward() {
            let (a, b) = (id(1), id(2));
            let mut net = Net::new(true, false, vec![a, b]);
            net.fold(100, chain(0), &[(RH, 256)], &[]);
            net.fold(101, chain(0), &[], &[]);
            net.fold(102, chain(0), &[], &[(RH, a, None)]);
            net.ledger.drop_draw_candidates(&RH, &[a]);
            let close = 102 + reward_draw_window_daa(0, 0, 256, Lineup::H14);
            assert!(net.fold(close, chain(9), &[], &[]).rewards.is_empty());
            let req = net.ledger.pending.get(&RH).unwrap();
            assert_eq!((req.winner, req.reward), (None, 0));
            assert!(net.fold(close + 1, chain(9), &[], &[(RH, b, None)]).rewards.is_empty());
        }

        #[test]
        fn an_open_draw_closes_before_its_request_is_judged() {
            let a = id(1);
            let mut net = Net::new(true, true, vec![a]);
            net.fold(100, chain(0), &[(RH, 256)], &[]);
            net.fold(101, chain(0), &[], &[]);
            let end = net.window_end(&RH);
            net.fold(end, chain(0), &[], &[(RH, a, Some((0, 256)))]);
            assert!(net.fold(end + 1, chain(9), &[], &[]).rewards.is_empty(), "the traced answer is not drawn yet");
            assert!(net.ledger.pending.is_empty());
            let ripe = end + TRACE_SEED_DELAY_DAA;
            assert!(net.fold(ripe - 1, chain(9), &[], &[]).rewards.is_empty());
            let out = net.fold(ripe, chain(9), &[], &[]);
            assert_eq!(out.rewards.iter().map(|r| r.winner).collect::<Vec<_>>(), vec![a]);
            assert!(net.ledger.held_draws.is_empty());
        }

        #[test]
        fn a_response_from_outside_the_recipients_counts_for_nothing_under_the_sanction_rule() {
            let (a, b) = (id(1), id(2));
            let mut net = Net::new(false, true, vec![a, b]);
            net.audit_all = true;
            net.sanction = true;
            net.recipients = vec![a];
            net.fold(100, chain(0), &[(RH, 256)], &[]);
            net.fold(101, chain(0), &[], &[]);
            net.fold(102, chain(0), &[], &[(RH, a, Some((0, 10))), (RH, b, Some((0, 10)))]);
            let audit = net.ledger.pending.get(&RH).unwrap().audit.clone().unwrap();
            assert_eq!(audit.responded, vec![a]);
            assert_eq!(net.ledger.trace_audits.values().map(|t| t.responder).collect::<Vec<_>>(), vec![a]);
        }

        #[test]
        fn a_traced_response_to_a_request_not_accepted_opens_no_audit_under_the_sanction_rule() {
            for sanction in [false, true] {
                let a = id(1);
                let mut net = Net::new(false, true, vec![a]);
                net.audit_all = true;
                net.sanction = sanction;
                net.fold(100, chain(0), &[], &[(RH, a, Some((0, 10)))]);
                assert_eq!(net.ledger.trace_audits.len(), if sanction { 0 } else { 1 });
                assert_eq!(net.ledger.early_responses.get(&RH).unwrap().1, vec![a], "the answer is still credited at the arming");
            }
        }

        #[test]
        fn early_responders_are_capped_under_the_sanction_rule() {
            for sanction in [false, true] {
                let mut net = Net::new(false, true, vec![id(1)]);
                net.sanction = sanction;
                let answers: Vec<Answer> = (0..=EARLY_KEYS_PER_REQUEST as u32).map(|i| {
                    let mut k = [0u8; 32];
                    k[..4].copy_from_slice(&i.to_le_bytes());
                    k[31] = 0xAB;
                    (RH, Hash::from_bytes(k), None)
                }).collect();
                net.fold(100, chain(0), &[], &answers);
                let kept = net.ledger.early_responses.get(&RH).unwrap().1.len();
                assert_eq!(kept, if sanction { EARLY_KEYS_PER_REQUEST } else { EARLY_KEYS_PER_REQUEST + 1 });
            }
        }

        #[test]
        fn audits_beyond_the_chain_cap_of_one_key_are_not_opened() {
            let a = id(1);
            let mut net = Net::new(false, true, vec![a]);
            net.audit_all = true;
            let requests: Vec<([u8; 32], u32)> = (0..6u8).map(|i| ([i + 10; 32], 4_096)).collect();
            net.fold(100, chain(0), &requests, &[]);
            net.fold(101, chain(0), &[], &[]);
            let answers: Vec<Answer> = requests.iter().map(|(h, _)| (*h, a, Some((0, 4_096)))).collect();
            net.fold(102, chain(0), &[], &answers);
            assert_eq!(net.ledger.trace_audits.len(), 6);
            net.fold(102 + TRACE_SEED_DELAY_DAA, chain(0), &[], &[]);
            let work = super::super::OPEN_AUDIT_WORK_PASSES * service_work_daa(0, 0, 4_096, Lineup::H14);
            let opened = (super::super::OPENING_BACKLOG_CAP_DAA / work + 1) as usize;
            assert!(opened < 6);
            assert_eq!(net.ledger.trace_audits.len(), opened);
            assert_eq!(net.ledger.trace_roots.len(), 6, "every answer stays remembered");
            let mut deadlines: Vec<u64> = net.ledger.trace_audits.values().map(|a| a.deadline_daa).collect();
            deadlines.sort_unstable();
            assert!(deadlines.windows(2).all(|w| w[1] >= w[0] + work));
        }

        #[test]
        fn audits_beyond_the_span_strike_under_the_sanction_rule() {
            let a = id(1);
            let mut net = Net::new(false, true, vec![a]);
            net.audit_all = true;
            net.sanction = true;
            let work = super::super::OPEN_AUDIT_WORK_PASSES * service_work_daa(0, 0, 4_096, Lineup::H14);
            let fit = (super::super::AUDIT_SPAN_DAA / work) as usize;
            let requests: Vec<([u8; 32], u32)> = (0..fit as u8 + 3).map(|i| ([i + 10; 32], 4_096)).collect();
            net.fold(100, chain(0), &requests, &[]);
            net.fold(101, chain(0), &[], &[]);
            let answers: Vec<Answer> = requests.iter().map(|(h, _)| (*h, a, Some((0, 4_096)))).collect();
            net.fold(102, chain(0), &[], &answers);
            let out = net.fold(102 + TRACE_SEED_DELAY_DAA, chain(0), &[], &[]);
            let kept: Vec<&super::super::TraceAudit> = net.ledger.trace_audits.values().collect();
            assert!(kept.len() < requests.len(), "the audits past the span are judged at once");
            assert!(kept.iter().all(|t| t.deadline_daa <= t.accepted_daa + super::super::AUDIT_SPAN_DAA));
            let mut starts: Vec<u64> = kept.iter().map(|t| t.chain_start).collect();
            starts.sort_unstable();
            assert!(starts.windows(2).all(|w| w[1] == w[0] + work), "the chain carries no network backlog");
            let snap = net.ledger.snapshot();
            let bytes = snap.to_bytes();
            assert_eq!(bytes[0], super::super::SNAPSHOT_ENCODING_VERSION_CHAIN);
            assert_eq!(super::super::ServiceLedgerSnapshot::from_bytes(&bytes).unwrap(), snap);
            // The tier reserve rides a v14 trailer on top of a chained snapshot.
            let reserved = super::super::ServiceLedgerSnapshot {
                tier_reserve: Some(crate::coinbase::TierReserve { reserve: 42, ask_average: 7 }),
                ..snap.clone()
            };
            let rbytes = reserved.to_bytes();
            assert_eq!(rbytes[0], super::super::SNAPSHOT_ENCODING_VERSION_RESERVE);
            assert_eq!(&rbytes[1..rbytes.len() - 16], &bytes[1..]);
            assert_eq!(super::super::ServiceLedgerSnapshot::from_bytes(&rbytes).unwrap(), reserved);
            assert_eq!(out.misses.len(), 1, "one strike per block");
            assert!(out.misses.iter().all(|m| m.miner == a && m.opening_missing));
        }

        #[test]
        fn the_audit_span_leaves_the_vault_burnable() {
            use super::super::{
                AUDIT_SPAN_DAA, SERVICE_BURNABLE_WINDOW_DAA, SERVICE_EARLY_RESPONSE_HORIZON_DAA, SERVICE_ELIGIBILITY_WINDOW_DAA,
                SERVICE_LEDGER_HORIZON_DAA,
            };
            let reach = SERVICE_LEDGER_HORIZON_DAA.max(SERVICE_EARLY_RESPONSE_HORIZON_DAA);
            assert!(AUDIT_SPAN_DAA + reach + SERVICE_ELIGIBILITY_WINDOW_DAA < SERVICE_BURNABLE_WINDOW_DAA);
        }

        #[test]
        fn an_inflated_shape_is_bounded_by_the_budget() {
            let (a, b) = (id(1), id(2));
            let mut net = Net::new(false, true, vec![a, b]);
            net.fold(100, chain(0), &[(RH, 256)], &[]);
            net.fold(101, chain(0), &[], &[]);
            net.fold(102, chain(0), &[], &[(RH, a, Some((10, 100_000))), (RH, b, Some((10, 110)))]);
            assert_eq!(net.ledger.pending.get(&RH).unwrap().reference_shape(Lineup::H14), (10, 256));
        }

        /// One member with a strike, audit rule on: `(answer with the request, answer later)`.
        fn streak_after(sanction: bool, early: bool) -> u32 {
            let a = id(1);
            let mut net = Net::new(false, false, vec![a]);
            net.audit_all = true;
            net.sanction = sanction;
            net.ledger.strikes.insert(a, StrikeEntry { count: 1, last_daa: 99 });
            let answer = [(RH, a, None)];
            net.fold(100, chain(0), &[(RH, 256)], if early { &answer } else { &[] });
            net.fold(101, chain(0), &[], &[]);
            if !early {
                net.fold(102, chain(0), &[], &answer);
            }
            net.ledger.consecutive_misses(&a)
        }

        #[test]
        fn an_answer_without_its_opening_keeps_the_streak_under_the_sanction_rule() {
            assert_eq!(streak_after(false, false), 0);
            assert_eq!(streak_after(true, false), 1);
        }

        #[test]
        fn an_answer_ahead_of_its_audit_without_a_trace_keeps_the_streak() {
            assert_eq!(streak_after(false, true), 0);
            assert_eq!(streak_after(true, true), 1);
        }

        #[test]
        fn a_late_member_is_no_candidate_under_the_v3_window() {
            let (a, b, c) = (id(1), id(2), id(3));
            let mut net = Net::new(true, true, vec![a, b, c]);
            net.fold(100, chain(0), &[(RH, 4_096)], &[]);
            net.fold(101, chain(0), &[], &[]);
            net.fold(102, chain(0), &[], &[(RH, a, None), (RH, c, None)]);
            let close = 102 + reward_draw_window_daa(0, 0, 4_096, Lineup::H14);
            let allowed = 101 + service_window_daa_v3(0, 0, 1, Lineup::H14);
            assert!(allowed + 1 < close);
            net.fold(allowed - 1, chain(0), &[], &[(RH, a, Some((0, 1))), (RH, c, Some((0, 1)))]);
            net.fold(allowed + 1, chain(0), &[], &[(RH, b, Some((0, 1)))]);
            assert!(net.fold(close, chain(9), &[], &[]).rewards.is_empty(), "the draw waits for the window end");
            let out = net.fold(net.window_end(&RH) + 1, chain(9), &[], &[]);
            assert_eq!(out.late, vec![(RH, b)]);
            assert!(out.rewards.iter().all(|r| r.winner != b));
        }

        #[test]
        fn an_open_draw_survives_the_snapshot() {
            let (a, b) = (id(1), id(2));
            let mut net = Net::new(true, false, vec![a, b]);
            net.fold(100, chain(0), &[(RH, 256)], &[]);
            net.fold(101, chain(0), &[], &[]);
            net.fold(102, chain(0), &[], &[(RH, b, None)]);
            let snap = net.ledger.snapshot();
            let bytes = snap.to_bytes();
            assert_eq!(bytes[0], SNAPSHOT_ENCODING_VERSION_QUEUE);
            let parsed = ServiceLedgerSnapshot::from_bytes(&bytes).unwrap();
            assert_eq!(parsed, snap);
            assert!(ServiceLedgerSnapshot::from_bytes(&bytes[..bytes.len() - 1]).is_err());
            let mut restored = Net::new(true, false, vec![a, b]);
            restored.ledger.restore_snapshot(&parsed);
            let close = 102 + reward_draw_window_daa(0, 0, 256, Lineup::H14);
            assert_eq!(restored.fold(close, chain(9), &[], &[]).rewards, net.fold(close, chain(9), &[], &[]).rewards);
        }

        #[test]
        fn the_v3_deadline_is_judged_on_the_median_answer() {
            let (a, b, c, d) = (id(1), id(2), id(3), id(4));
            let mut net = Net::new(false, true, vec![a, b, c, d]);
            net.fold(100, chain(0), &[(RH, 256)], &[]);
            net.fold(101, chain(0), &[], &[]);
            // full budget, no prompt bytes: 150 + 231
            assert_eq!(net.window_end(&RH), 101 + 381);
            // 200 generated tokens on 100 prompt tokens: allowed until 101 + 150 + 2 + 180
            let allowed = 101 + service_window_daa_v3(0, 100, 200, Lineup::H14);
            assert_eq!(allowed, 433);
            net.fold(150, chain(0), &[], &[(RH, a, Some((100, 300)))]);
            net.fold(allowed, chain(0), &[], &[(RH, b, Some((100, 300)))]);
            // a padded answer does not move the median nor buy its author time
            net.fold(allowed + 1, chain(0), &[], &[(RH, c, Some((100, 356)))]);
            let out = net.fold(net.window_end(&RH) + 1, chain(0), &[], &[]);
            assert_eq!(Net::struck(&out), vec![c, d]);
            assert_eq!(out.late, vec![(RH, c)]);
            assert_eq!(net.ledger.consecutive_misses(&a), 0);
            assert_eq!(net.ledger.consecutive_misses(&b), 0);
        }

        #[test]
        fn without_any_answer_the_v3_window_runs_the_full_budget() {
            let a = id(1);
            let mut net = Net::new(false, true, vec![a]);
            net.fold(100, chain(0), &[(RH, 256)], &[]);
            net.fold(101, chain(0), &[], &[]);
            let end = net.window_end(&RH);
            assert!(net.fold(end, chain(0), &[], &[]).misses.is_empty());
            assert_eq!(Net::struck(&net.fold(end + 1, chain(0), &[], &[])), vec![a]);
        }

        #[test]
        fn an_untraced_answer_is_judged_on_the_full_budget() {
            let a = id(1);
            let mut net = Net::new(false, true, vec![a]);
            net.fold(100, chain(0), &[(RH, 256)], &[]);
            net.fold(101, chain(0), &[], &[]);
            let end = net.window_end(&RH);
            net.fold(end, chain(0), &[], &[(RH, a, None)]);
            assert!(net.fold(end + 1, chain(0), &[], &[]).misses.is_empty());
        }

        /// Misses taken by `a` at the window close after one answer once the audit is armed.
        fn misses_after_an_armed_answer(untraced_silence: bool, traced: bool) -> usize {
            let a = id(1);
            let mut net = Net::new(false, true, vec![a]);
            net.audit_all = true;
            net.sanction = true;
            net.untraced_silence = untraced_silence;
            net.fold(100, chain(0), &[(RH, 256)], &[]);
            net.fold(101, chain(0), &[], &[]);
            assert!(net.ledger.pending.get(&RH).unwrap().audit.is_some(), "the audit must be armed before the answer");
            net.fold(102, chain(0), &[], &[(RH, a, traced.then_some((4, 20)))]);
            let end = net.window_end(&RH);
            net.fold(end + 1, chain(0), &[], &[]).misses.iter().filter(|m| m.miner == a && m.request_hash == RH).count()
        }

        #[test]
        fn untraced_response_rule() {
            assert_eq!(misses_after_an_armed_answer(false, false), 0);
            assert_eq!(misses_after_an_armed_answer(true, false), 1);
            assert_eq!(misses_after_an_armed_answer(true, true), 0);
        }

        /// Misses at the window close when three members answer short and `long` answers a full
        /// description after the short-answer window but within its own.
        fn misses_with_a_long_answer_after_short_ones(own_shape: bool) -> (usize, usize) {
            let (a, b, c, long) = (id(1), id(2), id(3), id(4));
            let mut net = Net::new(false, true, vec![a, b, c, long]);
            net.own_shape = own_shape;
            net.fold(100, chain(0), &[(RH, 2048)], &[]);
            net.fold(101, chain(0), &[], &[]);
            let arm = 101;
            net.fold(102, chain(0), &[], &[(RH, a, Some((10, 60))), (RH, b, Some((10, 60))), (RH, c, Some((10, 60)))]);
            let short_window = service_window_daa_v3(0, 10, 50, Lineup::H14);
            let own_window = service_window_daa_v3(0, 10, 2000, Lineup::H14);
            let at = arm + short_window + 30;
            assert!(at < arm + own_window, "the long answer must land inside its own window");
            assert!(at < net.window_end(&RH), "the long answer must land before the audit closes");
            net.fold(at, chain(0), &[], &[(RH, long, Some((10, 2010)))]);
            let end = net.window_end(&RH);
            let misses = net.fold(end + 1, chain(0), &[], &[]).misses;
            let of = |who: Hash| misses.iter().filter(|m| m.miner == who && m.request_hash == RH).count();
            (of(long), of(a) + of(b) + of(c))
        }

        #[test]
        fn a_long_answer_is_judged_on_its_own_shape_past_the_gate() {
            assert_eq!(misses_with_a_long_answer_after_short_ones(false), (1, 0));
            assert_eq!(misses_with_a_long_answer_after_short_ones(true), (0, 0));
        }

        /// Misses `a` takes on one request when its traced answer is late and its opening never
        /// comes, in the order they fall.
        fn misses_of_a_late_unopened_answer(one_miss: bool) -> Vec<bool> {
            let a = id(1);
            let mut net = Net::new(false, true, vec![a]);
            net.audit_all = true;
            net.sanction = true;
            net.one_miss = one_miss;
            net.fold(100, chain(0), &[(RH, 2048)], &[]);
            net.fold(101, chain(0), &[], &[]);
            let late_at = 101 + service_window_daa_v3(0, 10, 50, Lineup::H14) + 50;
            assert!(late_at < net.window_end(&RH), "the answer must land before the audit closes");
            for daa in 102..late_at {
                net.fold(daa, chain((daa % 7) as u8), &[], &[]);
            }
            let mut misses = Vec::new();
            net.fold(late_at, chain(1), &[], &[(RH, a, Some((10, 60)))]);
            for daa in late_at + 1..late_at + 60_000 {
                let out = net.fold(daa, chain((daa % 7) as u8), &[], &[]);
                misses.extend(out.misses.iter().filter(|m| m.miner == a && m.request_hash == RH).map(|m| m.opening_missing));
            }
            misses
        }

        #[test]
        fn a_late_unopened_answer_strikes_once_past_the_gate() {
            assert_eq!(misses_of_a_late_unopened_answer(false).len(), 2);
            assert_eq!(misses_of_a_late_unopened_answer(true).len(), 1);
        }

        /// Identities the trace audits of `RH` still judge once its window resolved, the window
        /// blocks folded in warmup when `warm`.
        fn audited_after_the_window(one_miss: bool, warm: bool) -> Vec<Hash> {
            let a = id(1);
            let mut net = Net::new(false, true, vec![a]);
            net.audit_all = true;
            net.sanction = true;
            net.one_miss = one_miss;
            net.fold(100, chain(0), &[(RH, 2048)], &[]);
            net.fold(101, chain(0), &[], &[]);
            let late_at = 101 + service_window_daa_v3(0, 10, 50, Lineup::H14) + 50;
            for daa in 102..late_at {
                net.fold(daa, chain((daa % 7) as u8), &[], &[]);
            }
            net.fold(late_at, chain(1), &[], &[(RH, a, Some((10, 60)))]);
            let end = net.window_end(&RH);
            for daa in late_at + 1..=end + 1 {
                net.fold_with(daa, chain((daa % 7) as u8), &[], &[], warm);
            }
            assert!(!net.ledger.pending.contains_key(&RH), "the window must have resolved");
            net.ledger.trace_audits.values().filter(|t| t.request_hash == RH).flat_map(|t| t.identities.clone()).collect()
        }

        #[test]
        fn a_resolved_audit_with_no_identity_resolves_again_before_the_gate() {
            let a = id(1);
            let mut net = Net::new(false, true, vec![a]);
            net.audit_all = true;
            net.fold(100, chain(0), &[(RH, 256)], &[]);
            net.fold(101, chain(0), &[], &[]);
            net.fold(102, chain(0), &[], &[(RH, a, Some((0, 256)))]);
            let mut t = net.ledger.trace_audits.values().find(|t| t.request_hash == RH).unwrap().clone();
            assert_eq!(t.identities, vec![a]);
            assert_ne!(t.tier, TRACE_TIER_UNKNOWN);
            t.identities.clear();
            let mut gated = t.clone();
            net.ledger.resolve_trace_audit(&mut t, false);
            assert_eq!(t.identities, vec![a]);
            net.ledger.resolve_trace_audit(&mut gated, true);
            assert!(gated.identities.is_empty());
        }

        #[test]
        fn a_miss_folded_in_warmup_leaves_the_other_judgements_past_the_gate() {
            let a = id(1);
            assert_eq!(audited_after_the_window(false, false), vec![a]);
            assert_eq!(audited_after_the_window(false, true), vec![a]);
            assert!(audited_after_the_window(true, false).is_empty());
            assert!(audited_after_the_window(true, true).is_empty(), "a warmup fold must forget like an incremental one");
        }

        #[test]
        fn open_audits_extend_the_queue_of_their_responder() {
            let (a, b) = (id(1), id(2));
            let mut net = Net::new(false, true, vec![a, b]);
            net.audit_all = true;
            net.fold(100, chain(0), &[(RH, 256)], &[]);
            net.fold(101, chain(0), &[], &[]);
            net.fold(102, chain(0), &[(RH2, 256)], &[(RH, b, Some((0, 256)))]);
            net.fold(103, chain(0), &[], &[]);
            let replays = 3 * service_work_daa(0, 0, 256, Lineup::H14);
            let w = net.ledger.pending.get(&RH2).unwrap().audit.as_ref().unwrap().v3.clone().unwrap();
            assert_eq!(w.queue[1], (replays, false), "b's open audit is work ahead of the next request");
            assert!(net.window_end(&RH2) >= 103 + replays);
        }

        #[test]
        fn the_queue_ahead_extends_the_deadline() {
            let (a, b) = (id(1), id(2));
            let mut net = Net::new(false, true, vec![a, b]);
            net.fold(100, chain(0), &[(RH, 256)], &[]);
            net.fold(101, chain(0), &[], &[]);
            let first_end = net.window_end(&RH);
            // b already served the first request: only a has it queued
            net.fold(102, chain(0), &[(RH2, 256)], &[(RH, b, None)]);
            net.fold(103, chain(0), &[], &[]);
            let queued = service_work_daa(0, 0, 256, Lineup::H14);
            assert_eq!(net.window_end(&RH2), 103 + 381 + queued);
            assert_eq!(net.window_end(&RH), first_end);
            let w = net.ledger.pending.get(&RH2).unwrap().audit.as_ref().unwrap().v3.clone().unwrap();
            assert_eq!(w.queue, vec![(queued, false), (0, false)]);
            net.fold(300, chain(0), &[], &[(RH, a, None)]);
            // past its own work, inside its own work plus the queue
            net.fold(103 + 381 + queued, chain(0), &[], &[(RH2, a, Some((0, 256))), (RH2, b, Some((0, 256)))]);
            assert!(!net.ledger.pending.contains_key(&RH));
            let out = net.fold(net.window_end(&RH2) + 1, chain(0), &[], &[]);
            assert_eq!(Net::struck(&out), vec![b]);
            assert_eq!(out.late, vec![(RH2, b)]);
        }

        #[test]
        fn no_lateness_past_the_queue_cap() {
            let a = id(1);
            let mut net = Net::new(false, true, vec![a]);
            let requests: Vec<([u8; 32], u32)> =
                (0..SERVICE_QUEUE_CAP as u8 + 2).map(|i| ([i + 10; 32], 256)).collect();
            net.fold(100, chain(0), &requests, &[]);
            net.fold(101, chain(0), &[], &[]);
            let rh = requests[0].0;
            let w = net.ledger.pending.get(&rh).unwrap().audit.as_ref().unwrap().v3.clone().unwrap();
            assert_eq!(w.queue, vec![(service_work_daa(0, 0, 256, Lineup::H14) * (SERVICE_QUEUE_CAP as u64 + 1), true)]);
            let end = net.window_end(&rh);
            let answers: Vec<Answer> = requests.iter().map(|(h, _)| (*h, a, Some((0, 1)))).collect();
            net.fold(end, chain(0), &[], &answers);
            assert!(net.fold(end + 1, chain(0), &[], &[]).misses.is_empty());
        }

        #[test]
        fn the_v3_deadline_stays_under_the_ledger_horizon() {
            let a = id(1);
            let mut net = Net::new(false, true, vec![a]);
            let requests: Vec<([u8; 32], u32)> = (0..40u8).map(|i| ([i + 10; 32], 4_096)).collect();
            net.fold(100, chain(0), &requests, &[]);
            net.fold(101, chain(0), &[], &[]);
            assert_eq!(net.window_end(&requests[0].0), 100 + SERVICE_LEDGER_HORIZON_DAA - 2);
            let out = net.fold(100 + SERVICE_LEDGER_HORIZON_DAA - 1, chain(0), &[], &[]);
            assert_eq!(out.misses.len(), 1);
        }

        #[test]
        fn a_v3_window_survives_the_snapshot() {
            let (a, b) = (id(1), id(2));
            let mut net = Net::new(false, true, vec![a, b]);
            net.fold(100, chain(0), &[(RH, 256)], &[]);
            net.fold(101, chain(0), &[], &[]);
            net.fold(150, chain(0), &[], &[(RH, a, Some((100, 300))), (RH, b, None)]);
            let snap = net.ledger.snapshot();
            let bytes = snap.to_bytes();
            assert_eq!(bytes[0], SNAPSHOT_ENCODING_VERSION_QUEUE);
            let parsed = ServiceLedgerSnapshot::from_bytes(&bytes).unwrap();
            assert_eq!(parsed, snap);
            let mut restored = Net::new(false, true, vec![a, b]);
            restored.ledger.restore_snapshot(&parsed);
            assert_eq!(restored.ledger.snapshot().to_bytes(), bytes);
        }
    }
}
