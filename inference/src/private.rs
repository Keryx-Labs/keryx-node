//! Private (end-to-end encrypted) inference.
//!
//! A requester encrypts its prompt to the whole cohort of the requested tier — miners identified
//! by the x-only escrow pubkey they announce in their coinbases (`/escrow:<hex>`) and sign V2
//! `AiResponse`s with — and a responder encrypts its answer back to the requester. Only the
//! requester and the recipients can read the prompt, and only the requester and the responder
//! that wrote it can read an answer; every other node sees ciphertext in the transaction payloads.
//!
//! Everything the chain needs stays public and is bound into the ciphertext as associated data:
//! the request header (`model_id`, `max_tokens`, `inference_reward`, `priority_fee`), the
//! envelope header (ephemeral key, nonce, recipient list) and, for the answer, the request hash
//! and the responder key. A relayer cannot re-parameterize a prompt, re-address an answer or
//! swap ciphertexts between requests without breaking authentication.
//!
//! ## Wire formats (all integers little-endian)
//!
//! Request envelope — the whole `prompt` field of an [`AiRequestPayload`]:
//!
//! ```text
//! [magic: 4 = 00 'K' 'X' 'P'] [version: 1 = 0x01] [ephemeral_pubkey: 33 compressed secp256k1]
//! [nonce: 12] [n_recipients: 1, 1..=128]
//! n × { [escrow_pubkey: 32 x-only, strictly ascending] [wrapped_root_key: 48] }
//! [ciphertext: ChaCha20-Poly1305(k_prompt, nonce, prompt) — at least the 16-byte tag]
//! ```
//!
//! Version 2 writes `[prompt_tokens: 4]` before the ciphertext: the most tokens of the prompt a
//! responder reads, the rest being dropped. Version 3 further replaces the ciphertext by
//! `[sealed_len: 4] ceil(sealed_len / 32768) × [SHA-256: 32]`: the ciphertext follows on chain in
//! `AiRequestPart` transactions, sliced every 32 KiB.
//!
//! Response envelope — the `private_body` of an `AiResponsePayload` (or an IPFS blob):
//!
//! ```text
//! [magic: 4] [version: 1] [nonce: 12] [ciphertext: ChaCha20-Poly1305(k_response, nonce, answer)]
//! ```
//!
//! The leading NUL byte of the magic never starts a UTF-8 prompt, so a plaintext request is
//! never mistaken for an envelope.
//!
//! ## Keys (key schedule 2, what [`seal_request`] produces)
//!
//! * `seed` — 32 random bytes drawn by the requester per request; the one secret it keeps
//!   ([`PrivateRequestSecret`]). `root_key = HKDF-SHA256(salt = "KeryxPrivateInferenceV2",
//!   ikm = seed, info = "root")` and the ephemeral secret `e` is the first valid scalar of
//!   `HKDF(salt, ikm = seed, info = "ephemeral" || ctr)`, `ctr = 0, 1, …`, so the requester can
//!   recompute `e` when the answers arrive. The recipients learn `root_key`, never `seed` or `e`.
//! * Per recipient `i`: `ss_i = ECDH(e, lift_x(R_i))` (libsecp default: SHA-256 of the compressed
//!   shared point), `kek_i = HKDF(salt, ikm = ss_i, info = "kek" || E || R_i)`, and
//!   `wrapped_root_key_i = ChaCha20-Poly1305(kek_i, nonce, root_key, aad = request header)`.
//!   `lift_x` is the BIP-340 even-Y lift, so a responder whose full key has odd Y negates its
//!   secret before the ECDH.
//! * `k_prompt = HKDF(salt, ikm = root_key, info = "prompt")`.
//! * `k_response_i = HKDF(salt, ikm = ss_i || root_key, info = "response" || R_i)`. Every
//!   recipient unwraps the same `root_key`, but only responder `i` and the requester know `ss_i`:
//!   no recipient can read another responder's answer and re-seal it as its own. A fresh random
//!   nonce per envelope keeps a re-published answer safe too.
//!
//! Key schedule 1, sealed by clients that predate it, drew `root_key` and `e` at random, used the
//! salt `"KeryxPrivateInferenceV1"` and `k_response = HKDF(salt, ikm = root_key,
//! info = "response" || R_i)`, a key every recipient can derive. Schedule-1 requests are still
//! opened and answered so they stay servable; [`seal_request_v1`] seals them for cohorts that
//! may not open schedule 2 yet.
//!
//! The key schedule is not on the wire: consensus parses request envelopes and accepts version
//! 1 only, so a new version byte would be a hard fork. A responder learns the schedule from the
//! key wrap (exactly one schedule's KEK authenticates its wrapped root key), the requester from
//! its secret.
//!
//! Correctness of the answer is not verified on-chain today (see `utxo_validation.rs`); this
//! module only adds confidentiality and integrity between the two parties.

use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{ChaCha20Poly1305, Key, Nonce};
use hmac::{Hmac, Mac};
use rand::{CryptoRng, RngCore};
use secp256k1::ecdh::SharedSecret;
use secp256k1::{Parity, PublicKey, SECP256K1, SecretKey, XOnlyPublicKey};
use sha2::{Digest, Sha256};

use crate::key_release::{KEY_PROOF_LEN, KeyCommitment, KeyRelease, ReleaseContext};
use crate::ai_payload::{
    AI_REQUEST_HEADER_LEN, AiRequestPayload, MAX_AI_REQUEST_PAYLOAD_LEN_H19, MAX_AI_REQUEST_PRIVATE_PAYLOAD_LEN, MAX_PROMPT_PARTS,
    PROMPT_PART_LEN,
};

/// Envelope marker: a leading NUL so no UTF-8 prompt can collide with it.
pub const PRIVATE_MAGIC: [u8; 4] = [0x00, b'K', b'X', b'P'];
/// Envelope format version. The key schedule is not part of the format (see the module docs).
pub const PRIVATE_VERSION: u8 = 1;
/// Version of a request envelope that bounds the tokens of its prompt.
pub const PRIVATE_VERSION_SIZED: u8 = 2;
/// Version of a sized request envelope whose ciphertext is sent in parts.
pub const PRIVATE_VERSION_SPLIT: u8 = 3;
/// Version of a sized request envelope that names no responder: its key is released to the drawn ones.
pub const PRIVATE_VERSION_KEYLESS: u8 = 4;
/// [`PRIVATE_VERSION_KEYLESS`] with the ciphertext sent in parts.
pub const PRIVATE_VERSION_KEYLESS_SPLIT: u8 = 5;
/// [`PRIVATE_VERSION_KEYLESS`] whose header ends with a first release of the key, to named miners.
pub const PRIVATE_VERSION_NAMED: u8 = 6;
/// Header of a keyless envelope: magic, version, ephemeral key, nonce, response key, key
/// commitment, owner proof.
pub const PRIVATE_KEYLESS_HEADER_LEN: usize = PRIVATE_MAGIC.len() + 1 + 33 + PRIVATE_NONCE_LEN + 33 + 33 + KEY_PROOF_LEN;
/// Responders a single request may name: a whole tier cohort, with headroom.
pub const MAX_PRIVATE_RECIPIENTS: usize = 128;
/// ChaCha20-Poly1305 nonce length.
pub const PRIVATE_NONCE_LEN: usize = 12;
/// Poly1305 tag length.
pub const PRIVATE_TAG_LEN: usize = 16;
/// Root key length.
pub const PRIVATE_ROOT_KEY_LEN: usize = 32;
/// A wrapped root key: the key plus its tag.
pub const PRIVATE_WRAPPED_KEY_LEN: usize = PRIVATE_ROOT_KEY_LEN + PRIVATE_TAG_LEN;
/// One recipient entry: escrow pubkey plus wrapped root key.
pub const PRIVATE_RECIPIENT_ENTRY_LEN: usize = 32 + PRIVATE_WRAPPED_KEY_LEN;
/// Fixed request-envelope header: magic, version, ephemeral key, nonce, recipient count.
pub const PRIVATE_REQUEST_HEADER_LEN: usize = PRIVATE_MAGIC.len() + 1 + 33 + PRIVATE_NONCE_LEN + 1;
/// Fixed response-envelope header: magic, version, nonce.
pub const PRIVATE_RESPONSE_HEADER_LEN: usize = PRIVATE_MAGIC.len() + 1 + PRIVATE_NONCE_LEN;

/// Leading byte of the hex form of a key-schedule-2 [`PrivateRequestSecret`].
const SECRET_V2_TAG: u8 = 0x02;
/// The same for the secret of a keyless request.
const SECRET_V3_TAG: u8 = 0x03;

const KDF_SALT_V1: &[u8] = b"KeryxPrivateInferenceV1";
const KDF_SALT_V2: &[u8] = b"KeryxPrivateInferenceV2";
const INFO_ROOT: &[u8] = b"root";
const INFO_EPHEMERAL: &[u8] = b"ephemeral";
const INFO_RESPONSE_EPHEMERAL: &[u8] = b"response-ephemeral";
const INFO_KEY_POINT: &[u8] = b"key-point";
const INFO_KEK: &[u8] = b"kek";
const INFO_PROMPT: &[u8] = b"prompt";
const INFO_RESPONSE: &[u8] = b"response";

/// How a request derives its keys (see the module docs). Not on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeySchedule {
    /// Random root key; every recipient can derive every responder's key.
    V1,
    /// Seed-derived root key and ephemeral secret; a responder's key needs its ECDH secret.
    V2,
    /// Schedule 2 with a root key derived from the released key point, and an ephemeral secret of
    /// its own for the answers.
    V3,
}

impl KeySchedule {
    fn salt(self) -> &'static [u8] {
        match self {
            Self::V1 => KDF_SALT_V1,
            Self::V2 | Self::V3 => KDF_SALT_V2,
        }
    }
}

/// Errors of the private-inference envelopes.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PrivateError {
    #[error("not a private-inference envelope")]
    NotPrivate,
    #[error("malformed private-inference envelope: {0}")]
    Malformed(&'static str),
    #[error("too many recipients: {0} (maximum {MAX_PRIVATE_RECIPIENTS})")]
    TooManyRecipients(usize),
    #[error("prompt of {0} bytes does not fit the request payload (maximum {1} for this recipient count)")]
    PromptTooLarge(usize, usize),
    #[error("invalid secp256k1 key")]
    InvalidKey,
    #[error("this escrow key is not among the envelope recipients")]
    NotARecipient,
    #[error("authentication failed: wrong key or tampered data")]
    Authentication,
}

/// One named responder of a request: its escrow pubkey and the root key wrapped to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrivateRecipient {
    pub escrow_pubkey: [u8; 32],
    pub wrapped_root_key: [u8; PRIVATE_WRAPPED_KEY_LEN],
}

/// Hash a request commits a part of its sealed prompt to.
pub fn part_hash(data: &[u8]) -> [u8; 32] {
    Sha256::digest(data).into()
}

/// The sealed prompt of a request sent in parts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitPrompt {
    /// Length of the whole ciphertext.
    pub sealed_len: u32,
    /// [`part_hash`] of every part, in order.
    pub parts: Vec<[u8; 32]>,
}

impl SplitPrompt {
    /// The commitment to `sealed`, cut every [`PROMPT_PART_LEN`] bytes.
    pub fn of(sealed: &[u8]) -> Self {
        Self { sealed_len: sealed.len() as u32, parts: sealed.chunks(PROMPT_PART_LEN).map(part_hash).collect() }
    }

    fn parse(bytes: &[u8]) -> Result<Self, PrivateError> {
        let Some((len, hashes)) = bytes.split_first_chunk::<4>() else {
            return Err(PrivateError::Malformed("truncated part list"));
        };
        let sealed_len = u32::from_le_bytes(*len);
        let n = (sealed_len as usize).div_ceil(PROMPT_PART_LEN);
        if sealed_len as usize <= PRIVATE_TAG_LEN || n > MAX_PROMPT_PARTS || hashes.len() != n * 32 {
            return Err(PrivateError::Malformed("bad part list"));
        }
        Ok(Self { sealed_len, parts: hashes.chunks_exact(32).map(|h| h.try_into().unwrap()).collect() })
    }
}

/// What a request envelope carries in place of its recipients when its key is released later.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeylessHeader {
    /// Ephemeral key of the answers.
    pub response_ephemeral: [u8; 33],
    pub commitment: KeyCommitment,
    /// Proof that the requester holds the ephemeral secret of `commitment`.
    pub owner_proof: [u8; KEY_PROOF_LEN],
}

/// A parsed request envelope (the `prompt` field of a private `AiRequestPayload`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrivateRequestEnvelope {
    pub ephemeral_pubkey: [u8; 33],
    pub nonce: [u8; PRIVATE_NONCE_LEN],
    /// Strictly ascending by escrow pubkey — the canonical order, enforced by [`Self::parse`].
    pub recipients: Vec<PrivateRecipient>,
    /// The sealed prompt; empty when it is sent in parts.
    pub ciphertext: Vec<u8>,
    /// Most tokens of the prompt a responder reads; `None` in a version 1 envelope.
    pub prompt_tokens: Option<u32>,
    /// Present when the sealed prompt is sent in parts.
    pub split: Option<SplitPrompt>,
    /// Present when the envelope names no recipient.
    pub keyless: Option<KeylessHeader>,
    /// First release of the key of a keyless envelope, to the miners the requester names.
    pub first_release: Option<KeyRelease>,
}

impl PrivateRequestEnvelope {
    /// Whether a prompt field carries the envelope marker. Cheap; says nothing about validity.
    pub fn is_private(prompt: &[u8]) -> bool {
        prompt.len() >= PRIVATE_MAGIC.len() && prompt[..PRIVATE_MAGIC.len()] == PRIVATE_MAGIC
    }

    /// Whether a prompt field announces a sealed prompt sent in parts. As cheap as
    /// [`Self::is_private`].
    pub fn is_split(prompt: &[u8]) -> bool {
        Self::is_private(prompt)
            && matches!(prompt.get(PRIVATE_MAGIC.len()), Some(&(PRIVATE_VERSION_SPLIT | PRIVATE_VERSION_KEYLESS_SPLIT)))
    }

    /// Length of the sealed prompt, wherever it is carried.
    pub fn sealed_len(&self) -> usize {
        self.split.as_ref().map_or(self.ciphertext.len(), |s| s.sealed_len as usize)
    }

    /// Strict parse: exact layout, supported version, valid ephemeral point, 1..=128 valid x-only
    /// recipient keys in strictly ascending order (or a keyless header), and room for the ciphertext tag. Consensus
    /// classifies a request as private iff this succeeds, so it must stay a pure function of
    /// the bytes.
    pub fn parse(prompt: &[u8]) -> Result<Self, PrivateError> {
        if !Self::is_private(prompt) {
            return Err(PrivateError::NotPrivate);
        }
        if prompt.len() < PRIVATE_REQUEST_HEADER_LEN {
            return Err(PrivateError::Malformed("truncated header"));
        }
        let (sized, in_parts) = match prompt[4] {
            PRIVATE_VERSION => (false, false),
            PRIVATE_VERSION_SIZED => (true, false),
            PRIVATE_VERSION_SPLIT => (true, true),
            PRIVATE_VERSION_KEYLESS | PRIVATE_VERSION_KEYLESS_SPLIT | PRIVATE_VERSION_NAMED => return Self::parse_keyless(prompt),
            _ => return Err(PrivateError::Malformed("unsupported version")),
        };
        let ephemeral_pubkey: [u8; 33] = prompt[5..38].try_into().unwrap();
        PublicKey::from_slice(&ephemeral_pubkey).map_err(|_| PrivateError::InvalidKey)?;
        let nonce: [u8; PRIVATE_NONCE_LEN] = prompt[38..50].try_into().unwrap();
        let n = prompt[50] as usize;
        if n == 0 {
            return Err(PrivateError::Malformed("no recipients"));
        }
        if n > MAX_PRIVATE_RECIPIENTS {
            return Err(PrivateError::TooManyRecipients(n));
        }
        let entries_end = PRIVATE_REQUEST_HEADER_LEN + n * PRIVATE_RECIPIENT_ENTRY_LEN;
        if prompt.len() < entries_end + PRIVATE_TAG_LEN {
            return Err(PrivateError::Malformed("truncated recipients or ciphertext"));
        }
        let mut recipients = Vec::with_capacity(n);
        let mut prev: Option<[u8; 32]> = None;
        for i in 0..n {
            let at = PRIVATE_REQUEST_HEADER_LEN + i * PRIVATE_RECIPIENT_ENTRY_LEN;
            let escrow_pubkey: [u8; 32] = prompt[at..at + 32].try_into().unwrap();
            XOnlyPublicKey::from_slice(&escrow_pubkey).map_err(|_| PrivateError::InvalidKey)?;
            if prev.is_some_and(|p| p >= escrow_pubkey) {
                return Err(PrivateError::Malformed("recipients not strictly ascending"));
            }
            prev = Some(escrow_pubkey);
            let wrapped_root_key: [u8; PRIVATE_WRAPPED_KEY_LEN] =
                prompt[at + 32..at + PRIVATE_RECIPIENT_ENTRY_LEN].try_into().unwrap();
            recipients.push(PrivateRecipient { escrow_pubkey, wrapped_root_key });
        }
        let mut rest = &prompt[entries_end..];
        let mut prompt_tokens = None;
        if sized {
            let (tokens, sealed) = Self::parse_prompt_size(rest, in_parts)?;
            prompt_tokens = Some(tokens);
            rest = sealed;
        }
        let (ciphertext, split) = if in_parts { (Vec::new(), Some(SplitPrompt::parse(rest)?)) } else { (rest.to_vec(), None) };
        Ok(Self { ephemeral_pubkey, nonce, recipients, ciphertext, prompt_tokens, split, keyless: None, first_release: None })
    }

    fn parse_prompt_size(rest: &[u8], in_parts: bool) -> Result<(u32, &[u8]), PrivateError> {
        let (tokens, sealed) = rest.split_first_chunk::<4>().ok_or(PrivateError::Malformed("truncated prompt size"))?;
        let tokens = u32::from_le_bytes(*tokens);
        if tokens == 0 || (!in_parts && sealed.len() < PRIVATE_TAG_LEN) {
            return Err(PrivateError::Malformed("bad prompt size"));
        }
        Ok((tokens, sealed))
    }

    fn parse_keyless(prompt: &[u8]) -> Result<Self, PrivateError> {
        if prompt.len() < PRIVATE_KEYLESS_HEADER_LEN {
            return Err(PrivateError::Malformed("truncated header"));
        }
        let (header, rest) = prompt.split_at(PRIVATE_KEYLESS_HEADER_LEN);
        let in_parts = header[4] == PRIVATE_VERSION_KEYLESS_SPLIT;
        let point = |at: usize| PublicKey::from_slice(&header[at..at + 33]).map_err(|_| PrivateError::InvalidKey);
        let (ephemeral, response, commitment) = (point(5)?, point(50)?, point(83)?);
        let (first_release, rest) = if header[4] == PRIVATE_VERSION_NAMED {
            let len = KeyRelease::serialized_len(*rest.first().ok_or(PrivateError::Malformed("truncated release"))? as usize);
            let (release, rest) = rest.split_at_checked(len).ok_or(PrivateError::Malformed("truncated release"))?;
            (Some(KeyRelease::parse(release)?), rest)
        } else {
            (None, rest)
        };
        let (tokens, rest) = Self::parse_prompt_size(rest, in_parts)?;
        let (ciphertext, split) = if in_parts { (Vec::new(), Some(SplitPrompt::parse(rest)?)) } else { (rest.to_vec(), None) };
        Ok(Self {
            ephemeral_pubkey: ephemeral.serialize(),
            nonce: header[38..50].try_into().unwrap(),
            recipients: Vec::new(),
            ciphertext,
            prompt_tokens: Some(tokens),
            split,
            keyless: Some(KeylessHeader {
                response_ephemeral: response.serialize(),
                commitment: KeyCommitment { ephemeral, commitment },
                owner_proof: header[116..].try_into().unwrap(),
            }),
            first_release,
        })
    }

    /// Canonical bytes; `parse(serialize(e)) == e`.
    pub fn serialize(&self) -> Vec<u8> {
        let mut out = self.header_bytes();
        if let Some(tokens) = self.prompt_tokens {
            out.extend_from_slice(&tokens.to_le_bytes());
        }
        match &self.split {
            Some(split) => {
                out.extend_from_slice(&split.sealed_len.to_le_bytes());
                split.parts.iter().for_each(|h| out.extend_from_slice(h));
            }
            None => out.extend_from_slice(&self.ciphertext),
        }
        out
    }

    fn header_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.header_len());
        out.extend_from_slice(&PRIVATE_MAGIC);
        if let Some(keyless) = &self.keyless {
            out.push(match (&self.first_release, &self.split) {
                (Some(_), _) => PRIVATE_VERSION_NAMED,
                (None, Some(_)) => PRIVATE_VERSION_KEYLESS_SPLIT,
                (None, None) => PRIVATE_VERSION_KEYLESS,
            });
            out.extend_from_slice(&self.ephemeral_pubkey);
            out.extend_from_slice(&self.nonce);
            out.extend_from_slice(&keyless.response_ephemeral);
            out.extend_from_slice(&keyless.commitment.commitment.serialize());
            out.extend_from_slice(&keyless.owner_proof);
            if let Some(release) = &self.first_release {
                out.extend_from_slice(&release.serialize());
            }
            return out;
        }
        out.push(match (&self.split, self.prompt_tokens) {
            (Some(_), _) => PRIVATE_VERSION_SPLIT,
            (None, Some(_)) => PRIVATE_VERSION_SIZED,
            (None, None) => PRIVATE_VERSION,
        });
        out.extend_from_slice(&self.ephemeral_pubkey);
        out.extend_from_slice(&self.nonce);
        out.push(self.recipients.len() as u8);
        for r in &self.recipients {
            out.extend_from_slice(&r.escrow_pubkey);
            out.extend_from_slice(&r.wrapped_root_key);
        }
        out
    }

    /// Bytes before the ciphertext — the part of the prompt field bound as associated data.
    pub fn header_len(&self) -> usize {
        if self.keyless.is_some() {
            return PRIVATE_KEYLESS_HEADER_LEN + self.first_release.as_ref().map_or(0, |r| KeyRelease::serialized_len(r.keys.len()));
        }
        PRIVATE_REQUEST_HEADER_LEN + self.recipients.len() * PRIVATE_RECIPIENT_ENTRY_LEN
    }

    /// Checks the owner proof of a keyless envelope of the request `payload`, whose first input
    /// spends `outpoint` (`txid || index u32 LE`).
    pub fn verify_owner(&self, payload: &AiRequestPayload, outpoint: &[u8; 36]) -> Result<(), PrivateError> {
        let keyless = self.keyless.as_ref().ok_or(PrivateError::Malformed("the envelope names its recipients"))?;
        let context = owner_context(&payload.header_bytes(), &self.nonce, &keyless.response_ephemeral, outpoint);
        keyless.commitment.verify_owner(&context, &keyless.owner_proof)
    }

    /// The escrow keys the envelope releases its key to, when that release holds the committed key.
    pub fn named_escrows(&self) -> Option<Vec<[u8; 32]>> {
        let (keyless, release) = (self.keyless.as_ref()?, self.first_release.as_ref()?);
        release.verify(&keyless.commitment, &first_release_context(&keyless.owner_proof)).ok()?;
        Some(release.escrows().copied().collect())
    }

    /// The named responders' escrow pubkeys, ascending.
    pub fn recipient_keys(&self) -> impl Iterator<Item = &[u8; 32]> {
        self.recipients.iter().map(|r| &r.escrow_pubkey)
    }

    /// Position of `escrow_pubkey` in the recipient list.
    pub fn recipient_index(&self, escrow_pubkey: &[u8; 32]) -> Option<usize> {
        self.recipients.iter().position(|r| r.escrow_pubkey == *escrow_pubkey)
    }
}

/// A parsed response envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrivateResponseEnvelope {
    pub nonce: [u8; PRIVATE_NONCE_LEN],
    pub ciphertext: Vec<u8>,
}

impl PrivateResponseEnvelope {
    /// Whether a response body carries the envelope marker.
    pub fn is_private(body: &[u8]) -> bool {
        PrivateRequestEnvelope::is_private(body)
    }

    pub fn parse(body: &[u8]) -> Result<Self, PrivateError> {
        if !Self::is_private(body) {
            return Err(PrivateError::NotPrivate);
        }
        if body.len() < PRIVATE_RESPONSE_HEADER_LEN + PRIVATE_TAG_LEN {
            return Err(PrivateError::Malformed("truncated response envelope"));
        }
        if body[4] != PRIVATE_VERSION {
            return Err(PrivateError::Malformed("unsupported version"));
        }
        let nonce: [u8; PRIVATE_NONCE_LEN] = body[5..PRIVATE_RESPONSE_HEADER_LEN].try_into().unwrap();
        Ok(Self { nonce, ciphertext: body[PRIVATE_RESPONSE_HEADER_LEN..].to_vec() })
    }

    pub fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(PRIVATE_RESPONSE_HEADER_LEN + self.ciphertext.len());
        out.extend_from_slice(&PRIVATE_MAGIC);
        out.push(PRIVATE_VERSION);
        out.extend_from_slice(&self.nonce);
        out.extend_from_slice(&self.ciphertext);
        out
    }
}

/// The requester's secret for one request, the only way to read its answers. Keep it until the
/// answer is decrypted; it is never recoverable from the chain.
#[derive(Clone, PartialEq, Eq)]
pub struct PrivateRequestSecret {
    schedule: KeySchedule,
    /// Key schedule 2: the seed every key of the request derives from. Schedule 1: the root key.
    bytes: [u8; PRIVATE_ROOT_KEY_LEN],
}

impl PrivateRequestSecret {
    /// `02 || seed` (66 hex digits); a key-schedule-1 secret is its bare root key (64 digits), as
    /// older clients printed it.
    pub fn to_hex(&self) -> String {
        match self.schedule {
            KeySchedule::V1 => hex::encode(self.bytes),
            KeySchedule::V2 => format!("{SECRET_V2_TAG:02x}{}", hex::encode(self.bytes)),
            KeySchedule::V3 => format!("{SECRET_V3_TAG:02x}{}", hex::encode(self.bytes)),
        }
    }

    /// Parses [`Self::to_hex`], including the bare root key of a key-schedule-1 request.
    pub fn from_hex(s: &str) -> Result<Self, PrivateError> {
        let bytes = hex::decode(s.trim()).map_err(|_| PrivateError::Malformed("request secret is not hex"))?;
        let (schedule, rest) = match bytes.as_slice() {
            [SECRET_V2_TAG, seed @ ..] if seed.len() == PRIVATE_ROOT_KEY_LEN => (KeySchedule::V2, seed),
            [SECRET_V3_TAG, seed @ ..] if seed.len() == PRIVATE_ROOT_KEY_LEN => (KeySchedule::V3, seed),
            root_key if root_key.len() == PRIVATE_ROOT_KEY_LEN => (KeySchedule::V1, root_key),
            _ => return Err(PrivateError::Malformed("request secret must be 02 or 03 + a 32-byte seed, or a 32-byte root key")),
        };
        Ok(Self { schedule, bytes: rest.try_into().unwrap() })
    }

    /// The root key the recipients unwrap.
    fn root_key(&self) -> [u8; PRIVATE_ROOT_KEY_LEN] {
        match self.schedule {
            KeySchedule::V1 => self.bytes,
            KeySchedule::V2 => hkdf(KDF_SALT_V2, &self.bytes, &[INFO_ROOT]),
            KeySchedule::V3 => root_key_of(&self.key_point().serialize()),
        }
    }

    /// The key point a keyless request commits to.
    fn key_point(&self) -> PublicKey {
        seed_scalar(&self.bytes, INFO_KEY_POINT).public_key(SECP256K1)
    }

    /// Whether the request names no recipient and awaits [`Self::release_key`].
    pub fn is_keyless(&self) -> bool {
        self.schedule == KeySchedule::V3
    }

    /// Releases the key of a keyless request to the drawn `escrows`.
    pub fn release_key(&self, context: &ReleaseContext, escrows: &[[u8; 32]]) -> Result<KeyRelease, PrivateError> {
        if self.schedule != KeySchedule::V3 {
            return Err(PrivateError::Malformed("the request names its recipients"));
        }
        KeyRelease::seal(&self.key_point(), &ephemeral_secret_v2(&self.bytes), context, escrows)
    }

    /// The key `responder` sealed its answer with.
    fn response_key(&self, responder: &[u8; 32]) -> Result<[u8; 32], PrivateError> {
        let root_key = self.root_key();
        match self.schedule {
            KeySchedule::V1 => Ok(response_key_v1(&root_key, responder)),
            KeySchedule::V2 => {
                let shared = SharedSecret::new(&lift_x(responder)?, &ephemeral_secret_v2(&self.bytes));
                Ok(response_key_v2(&shared.secret_bytes(), &root_key, responder))
            }
            KeySchedule::V3 => {
                let shared = SharedSecret::new(&lift_x(responder)?, &seed_scalar(&self.bytes, INFO_RESPONSE_EPHEMERAL));
                Ok(response_key_v2(&shared.secret_bytes(), &root_key, responder))
            }
        }
    }
}

impl std::fmt::Debug for PrivateRequestSecret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PrivateRequestSecret(..)")
    }
}

impl Drop for PrivateRequestSecret {
    fn drop(&mut self) {
        self.bytes.fill(0);
    }
}

/// The key one responder seals its answer to one request with ([`seal_response`]). Under key
/// schedule 2 no other recipient of the request can derive it.
#[derive(Clone, PartialEq, Eq)]
pub struct ResponseKey {
    key: [u8; 32],
    responder: [u8; 32],
}

impl ResponseKey {
    /// The escrow pubkey of the responder the key belongs to.
    pub fn responder(&self) -> &[u8; 32] {
        &self.responder
    }
}

impl std::fmt::Debug for ResponseKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResponseKey").field("responder", &hex::encode(self.responder)).finish_non_exhaustive()
    }
}

impl Drop for ResponseKey {
    fn drop(&mut self) {
        self.key.fill(0);
    }
}

/// A request a responder has opened: the plaintext prompt and the key it seals its answer with
/// ([`seal_response`]).
#[derive(Clone, PartialEq, Eq)]
pub struct OpenedRequest {
    pub prompt: Vec<u8>,
    pub response_key: ResponseKey,
    /// Index of the responder in the envelope's recipient list.
    pub recipient_index: usize,
}

impl std::fmt::Debug for OpenedRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenedRequest")
            .field("prompt_len", &self.prompt.len())
            .field("recipient_index", &self.recipient_index)
            .finish()
    }
}

impl Drop for OpenedRequest {
    fn drop(&mut self) {
        self.prompt.fill(0);
    }
}

/// Largest plaintext prompt a request naming `n_recipients` responders can carry, given the
/// private AiRequest payload cap.
pub fn max_private_prompt_len(n_recipients: usize) -> usize {
    prompt_room(MAX_AI_REQUEST_PRIVATE_PAYLOAD_LEN, n_recipients)
}

/// [`max_private_prompt_len`] from the H19 activation on.
pub fn max_private_prompt_len_h19(n_recipients: usize) -> usize {
    prompt_room(MAX_AI_REQUEST_PAYLOAD_LEN_H19 - 4, n_recipients)
}

fn prompt_room(max_payload_len: usize, n_recipients: usize) -> usize {
    (max_payload_len - AI_REQUEST_HEADER_LEN)
        .saturating_sub(PRIVATE_REQUEST_HEADER_LEN + n_recipients * PRIVATE_RECIPIENT_ENTRY_LEN + PRIVATE_TAG_LEN)
}

/// The x-only escrow pubkey of a secret key — what a miner announces as `/escrow:`.
pub fn escrow_pubkey_of(secret: &[u8; 32]) -> Result<[u8; 32], PrivateError> {
    let sk = SecretKey::from_slice(secret).map_err(|_| PrivateError::InvalidKey)?;
    Ok(sk.x_only_public_key(SECP256K1).0.serialize())
}

/// Requester side: builds a private `AiRequestPayload` — the prompt sealed to `recipients`
/// (escrow pubkeys, any order, duplicates ignored) under key schedule 2 — and returns the secret
/// to keep.
pub fn seal_request(
    model_id: [u8; 32],
    max_tokens: u32,
    inference_reward: u64,
    priority_fee: u64,
    prompt: &[u8],
    recipients: &[[u8; 32]],
) -> Result<(AiRequestPayload, PrivateRequestSecret), PrivateError> {
    seal_request_with_rng(model_id, max_tokens, inference_reward, priority_fee, prompt, recipients, &mut rand::rngs::OsRng)
}

/// [`seal_request`] with an explicit randomness source.
pub fn seal_request_with_rng<R: RngCore + CryptoRng>(
    model_id: [u8; 32],
    max_tokens: u32,
    inference_reward: u64,
    priority_fee: u64,
    prompt: &[u8],
    recipients: &[[u8; 32]],
    rng: &mut R,
) -> Result<(AiRequestPayload, PrivateRequestSecret), PrivateError> {
    let mut secret = PrivateRequestSecret { schedule: KeySchedule::V2, bytes: [0u8; PRIVATE_ROOT_KEY_LEN] };
    rng.fill_bytes(&mut secret.bytes);
    let mut nonce = [0u8; PRIVATE_NONCE_LEN];
    rng.fill_bytes(&mut nonce);
    let ephemeral_secret = ephemeral_secret_v2(&secret.bytes);
    let request = AiRequestPayload::new(model_id, max_tokens, inference_reward, priority_fee, Vec::new());
    let payload = seal_payload(&secret, &ephemeral_secret, nonce, request, prompt, recipients)?;
    Ok((payload, secret))
}

/// [`seal_request`] under key schedule 1, for cohorts that may not open schedule 2 yet.
pub fn seal_request_v1(
    model_id: [u8; 32],
    max_tokens: u32,
    inference_reward: u64,
    priority_fee: u64,
    prompt: &[u8],
    recipients: &[[u8; 32]],
) -> Result<(AiRequestPayload, PrivateRequestSecret), PrivateError> {
    seal_request_v1_with_rng(model_id, max_tokens, inference_reward, priority_fee, prompt, recipients, &mut rand::rngs::OsRng)
}

/// [`seal_request_v1`] with an explicit randomness source.
pub fn seal_request_v1_with_rng<R: RngCore + CryptoRng>(
    model_id: [u8; 32],
    max_tokens: u32,
    inference_reward: u64,
    priority_fee: u64,
    prompt: &[u8],
    recipients: &[[u8; 32]],
    rng: &mut R,
) -> Result<(AiRequestPayload, PrivateRequestSecret), PrivateError> {
    let mut secret = PrivateRequestSecret { schedule: KeySchedule::V1, bytes: [0u8; PRIVATE_ROOT_KEY_LEN] };
    rng.fill_bytes(&mut secret.bytes);
    let mut nonce = [0u8; PRIVATE_NONCE_LEN];
    rng.fill_bytes(&mut nonce);
    let ephemeral_secret = SecretKey::new(rng);
    let request = AiRequestPayload::new(model_id, max_tokens, inference_reward, priority_fee, Vec::new());
    let payload = seal_payload(&secret, &ephemeral_secret, nonce, request, prompt, recipients)?;
    Ok((payload, secret))
}

/// [`seal_request`] from H19: a responder reads the first `prompt_tokens` tokens of the prompt, at
/// most. A prompt too long for the request is sent in parts, returned sealed, to be carried by one
/// `AiRequestPart` each once the request transaction has its id.
#[allow(clippy::type_complexity)]
pub fn seal_request_h19(
    model_id: [u8; 32],
    max_tokens: u32,
    inference_reward: u64,
    priority_fee: u64,
    prompt: &[u8],
    prompt_tokens: u32,
    recipients: &[[u8; 32]],
) -> Result<(AiRequestPayload, Vec<Vec<u8>>, PrivateRequestSecret), PrivateError> {
    let form = if prompt.len() > max_private_prompt_len_h19(recipients.len()) { SealForm::Parts } else { SealForm::Sized };
    seal_request_as(form(prompt_tokens), model_id, max_tokens, inference_reward, priority_fee, prompt, recipients)
}

/// [`seal_request_h19`], always in parts.
#[allow(clippy::type_complexity)]
pub fn seal_request_in_parts(
    model_id: [u8; 32],
    max_tokens: u32,
    inference_reward: u64,
    priority_fee: u64,
    prompt: &[u8],
    prompt_tokens: u32,
    recipients: &[[u8; 32]],
) -> Result<(AiRequestPayload, Vec<Vec<u8>>, PrivateRequestSecret), PrivateError> {
    seal_request_as(SealForm::Parts(prompt_tokens), model_id, max_tokens, inference_reward, priority_fee, prompt, recipients)
}

#[allow(clippy::type_complexity)]
fn seal_request_as(
    form: SealForm,
    model_id: [u8; 32],
    max_tokens: u32,
    inference_reward: u64,
    priority_fee: u64,
    prompt: &[u8],
    recipients: &[[u8; 32]],
) -> Result<(AiRequestPayload, Vec<Vec<u8>>, PrivateRequestSecret), PrivateError> {
    let rng = &mut rand::rngs::OsRng;
    let mut secret = PrivateRequestSecret { schedule: KeySchedule::V2, bytes: [0u8; PRIVATE_ROOT_KEY_LEN] };
    rng.fill_bytes(&mut secret.bytes);
    let mut nonce = [0u8; PRIVATE_NONCE_LEN];
    rng.fill_bytes(&mut nonce);
    let ephemeral_secret = ephemeral_secret_v2(&secret.bytes);
    let request = AiRequestPayload::new(model_id, max_tokens, inference_reward, priority_fee, Vec::new());
    let (payload, sealed) = seal_envelope(&secret, &ephemeral_secret, nonce, request, prompt, recipients, form)?;
    Ok((payload, sealed.chunks(PROMPT_PART_LEN).map(<[u8]>::to_vec).collect(), secret))
}

/// Seals `prompt` into `request` (its prompt field still empty) to `recipients`, under the key
/// schedule and root key of `secret`.
fn seal_payload(
    secret: &PrivateRequestSecret,
    ephemeral_secret: &SecretKey,
    nonce: [u8; PRIVATE_NONCE_LEN],
    request: AiRequestPayload,
    prompt: &[u8],
    recipients: &[[u8; 32]],
) -> Result<AiRequestPayload, PrivateError> {
    seal_envelope(secret, ephemeral_secret, nonce, request, prompt, recipients, SealForm::Inline).map(|(payload, _)| payload)
}

/// What a sealed request carries of its prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SealForm {
    /// The ciphertext, version 1.
    Inline,
    /// The most tokens to read, and the ciphertext.
    Sized(u32),
    /// The most tokens to read, and the hashes of the parts.
    Parts(u32),
}

/// [`seal_payload`] in `form`; a prompt sent in parts is returned sealed beside the request (empty
/// otherwise).
fn seal_envelope(
    secret: &PrivateRequestSecret,
    ephemeral_secret: &SecretKey,
    nonce: [u8; PRIVATE_NONCE_LEN],
    mut request: AiRequestPayload,
    prompt: &[u8],
    recipients: &[[u8; 32]],
    form: SealForm,
) -> Result<(AiRequestPayload, Vec<u8>), PrivateError> {
    let mut keys: Vec<[u8; 32]> = recipients.to_vec();
    keys.sort_unstable();
    keys.dedup();
    if keys.is_empty() {
        return Err(PrivateError::Malformed("no recipients"));
    }
    if keys.len() > MAX_PRIVATE_RECIPIENTS {
        return Err(PrivateError::TooManyRecipients(keys.len()));
    }
    let points = keys.iter().map(lift_x).collect::<Result<Vec<PublicKey>, _>>()?;
    let (in_parts, prompt_tokens) = match form {
        SealForm::Inline => (false, None),
        SealForm::Sized(tokens) => (false, Some(tokens.max(1))),
        SealForm::Parts(tokens) => (true, Some(tokens.max(1))),
    };
    let max_prompt =
        if in_parts { MAX_PROMPT_PARTS * PROMPT_PART_LEN - PRIVATE_TAG_LEN } else { max_private_prompt_len_h19(keys.len()) };
    if prompt.len() > max_prompt {
        return Err(PrivateError::PromptTooLarge(prompt.len(), max_prompt));
    }

    let salt = secret.schedule.salt();
    let root_key = secret.root_key();
    let ephemeral_pubkey = PublicKey::from_secret_key(SECP256K1, ephemeral_secret).serialize();
    let header = request.header_bytes();

    let mut envelope = PrivateRequestEnvelope {
        ephemeral_pubkey,
        nonce,
        recipients: Vec::with_capacity(keys.len()),
        ciphertext: Vec::new(),
        prompt_tokens,
        split: in_parts.then(|| SplitPrompt { sealed_len: 0, parts: Vec::new() }),
        keyless: None,
        first_release: None,
    };
    for (key, point) in keys.iter().zip(points.iter()) {
        let shared = SharedSecret::new(point, ephemeral_secret);
        let kek = hkdf(salt, &shared.secret_bytes(), &[INFO_KEK, &ephemeral_pubkey, key]);
        let wrapped = aead_encrypt(&kek, &nonce, &root_key, &header)?;
        envelope.recipients.push(PrivateRecipient {
            escrow_pubkey: *key,
            wrapped_root_key: wrapped.try_into().map_err(|_| PrivateError::Malformed("bad wrapped key length"))?,
        });
    }
    // Associated data: the request header followed by the envelope header.
    let mut aad = header.to_vec();
    aad.extend_from_slice(&envelope.header_bytes());
    let k_prompt = hkdf(salt, &root_key, &[INFO_PROMPT]);
    let mut sealed = aead_encrypt(&k_prompt, &nonce, prompt, &aad)?;
    if in_parts {
        envelope.split = Some(SplitPrompt::of(&sealed));
    } else {
        envelope.ciphertext = std::mem::take(&mut sealed);
    }

    request.prompt = envelope.serialize();
    Ok((request, sealed))
}

/// Largest prompt a keyless request carries without parts.
pub const MAX_KEYLESS_PROMPT_LEN: usize =
    MAX_AI_REQUEST_PAYLOAD_LEN_H19 - AI_REQUEST_HEADER_LEN - PRIVATE_KEYLESS_HEADER_LEN - 4 - PRIVATE_TAG_LEN;

/// [`seal_request_h19`] without recipients: the key is released with
/// [`PrivateRequestSecret::release_key`] once the responders are drawn. The first input of the
/// request must spend `outpoint` (`txid || index u32 LE`).
#[allow(clippy::type_complexity)]
pub fn seal_request_keyless(
    model_id: [u8; 32],
    max_tokens: u32,
    inference_reward: u64,
    priority_fee: u64,
    prompt: &[u8],
    prompt_tokens: u32,
    outpoint: &[u8; 36],
) -> Result<(AiRequestPayload, Vec<Vec<u8>>, PrivateRequestSecret), PrivateError> {
    seal_keyless(model_id, max_tokens, inference_reward, priority_fee, prompt, prompt_tokens, outpoint, &[])
}

/// Largest prompt [`seal_request_named`] takes for `n_escrows` keys.
pub fn max_named_prompt_len(n_escrows: usize) -> usize {
    MAX_KEYLESS_PROMPT_LEN.saturating_sub(KeyRelease::serialized_len(n_escrows))
}

/// [`seal_request_keyless`] that also gives the key to the miners of `escrows`.
#[allow(clippy::too_many_arguments)]
pub fn seal_request_named(
    model_id: [u8; 32],
    max_tokens: u32,
    inference_reward: u64,
    priority_fee: u64,
    prompt: &[u8],
    prompt_tokens: u32,
    outpoint: &[u8; 36],
    escrows: &[[u8; 32]],
) -> Result<(AiRequestPayload, PrivateRequestSecret), PrivateError> {
    if escrows.is_empty() {
        return Err(PrivateError::Malformed("no recipients"));
    }
    let room = max_named_prompt_len(escrows.len());
    if prompt.len() > room {
        return Err(PrivateError::PromptTooLarge(prompt.len(), room));
    }
    let (request, _, secret) =
        seal_keyless(model_id, max_tokens, inference_reward, priority_fee, prompt, prompt_tokens, outpoint, escrows)?;
    Ok((request, secret))
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn seal_keyless(
    model_id: [u8; 32],
    max_tokens: u32,
    inference_reward: u64,
    priority_fee: u64,
    prompt: &[u8],
    prompt_tokens: u32,
    outpoint: &[u8; 36],
    escrows: &[[u8; 32]],
) -> Result<(AiRequestPayload, Vec<Vec<u8>>, PrivateRequestSecret), PrivateError> {
    let max_prompt = MAX_PROMPT_PARTS * PROMPT_PART_LEN - PRIVATE_TAG_LEN;
    if prompt.len() > max_prompt {
        return Err(PrivateError::PromptTooLarge(prompt.len(), max_prompt));
    }
    let rng = &mut rand::rngs::OsRng;
    let mut secret = PrivateRequestSecret { schedule: KeySchedule::V3, bytes: [0u8; PRIVATE_ROOT_KEY_LEN] };
    rng.fill_bytes(&mut secret.bytes);
    let mut nonce = [0u8; PRIVATE_NONCE_LEN];
    rng.fill_bytes(&mut nonce);
    let mut request = AiRequestPayload::new(model_id, max_tokens, inference_reward, priority_fee, Vec::new());
    let header = request.header_bytes();
    let e = ephemeral_secret_v2(&secret.bytes);
    let commitment = KeyCommitment::new(&secret.key_point(), &e)?;
    let response_ephemeral = seed_scalar(&secret.bytes, INFO_RESPONSE_EPHEMERAL).public_key(SECP256K1).serialize();
    let owner_proof = commitment.prove_owner(&e, &owner_context(&header, &nonce, &response_ephemeral, outpoint))?;
    let first_release =
        if escrows.is_empty() { None } else { Some(secret.release_key(&first_release_context(&owner_proof), escrows)?) };
    let in_parts = prompt.len() > MAX_KEYLESS_PROMPT_LEN;
    let mut envelope = PrivateRequestEnvelope {
        ephemeral_pubkey: commitment.ephemeral.serialize(),
        nonce,
        recipients: Vec::new(),
        ciphertext: Vec::new(),
        prompt_tokens: Some(prompt_tokens.max(1)),
        split: in_parts.then(|| SplitPrompt { sealed_len: 0, parts: Vec::new() }),
        keyless: Some(KeylessHeader { response_ephemeral, commitment, owner_proof }),
        first_release,
    };
    let aad = [&header[..], &envelope.header_bytes()].concat();
    let sealed = aead_encrypt(&hkdf(KDF_SALT_V2, &secret.root_key(), &[INFO_PROMPT]), &nonce, prompt, &aad)?;
    let mut parts = Vec::new();
    if in_parts {
        envelope.split = Some(SplitPrompt::of(&sealed));
        parts = sealed.chunks(PROMPT_PART_LEN).map(<[u8]>::to_vec).collect();
    } else {
        envelope.ciphertext = sealed;
    }
    request.prompt = envelope.serialize();
    Ok((request, parts, secret))
}

/// [`open_request`] for a keyless request and the key released to this responder; `parts` is the
/// joined parts of a prompt sent in parts, empty otherwise. Whatever was sealed, the committed key
/// reads a prompt of the announced length.
pub fn open_request_keyless(
    payload: &AiRequestPayload,
    parts: &[u8],
    release: &KeyRelease,
    context: &ReleaseContext,
    escrow_secret: &[u8; 32],
) -> Result<OpenedRequest, PrivateError> {
    let envelope = PrivateRequestEnvelope::parse(&payload.prompt)?;
    let keyless = envelope.keyless.as_ref().ok_or(PrivateError::Malformed("the envelope names its recipients"))?;
    let sealed = match &envelope.split {
        Some(_) if parts.is_empty() => return Err(PrivateError::Malformed("the parts are missing")),
        Some(split) => {
            let mut sealed = parts.to_vec();
            sealed.resize(split.sealed_len as usize, 0);
            sealed
        }
        None => envelope.ciphertext.clone(),
    };
    release.verify(&keyless.commitment, context)?;
    let root_key = root_key_of(&release.open(&keyless.commitment, escrow_secret)?);
    let sk = SecretKey::from_slice(escrow_secret).map_err(|_| PrivateError::InvalidKey)?;
    let (xonly, parity) = sk.x_only_public_key(SECP256K1);
    let responder = xonly.serialize();
    let sk = if parity == Parity::Odd { sk.negate() } else { sk };
    let response_ephemeral = PublicKey::from_slice(&keyless.response_ephemeral).map_err(|_| PrivateError::InvalidKey)?;
    let shared = SharedSecret::new(&response_ephemeral, &sk).secret_bytes();
    let aad = [&payload.header_bytes()[..], &payload.prompt[..envelope.header_len()]].concat();
    let prompt = aead_read(&hkdf(KDF_SALT_V2, &root_key, &[INFO_PROMPT]), &envelope.nonce, &sealed, &aad)?;
    let recipient_index = release.escrows().position(|k| *k == responder).ok_or(PrivateError::NotARecipient)?;
    Ok(OpenedRequest { prompt, response_key: ResponseKey { key: response_key_v2(&shared, &root_key, &responder), responder }, recipient_index })
}

/// [`open_request_keyless`] with the release the request itself carries.
pub fn open_request_named(payload: &AiRequestPayload, escrow_secret: &[u8; 32]) -> Result<OpenedRequest, PrivateError> {
    let envelope = PrivateRequestEnvelope::parse(&payload.prompt)?;
    let (Some(keyless), Some(release)) = (&envelope.keyless, &envelope.first_release) else {
        return Err(PrivateError::NotARecipient);
    };
    open_request_keyless(payload, &[], release, &first_release_context(&keyless.owner_proof), escrow_secret)
}

/// Responder side: opens a private request with the escrow secret key (the one that signs V2
/// responses). Fails with [`PrivateError::NotARecipient`] when the request names other miners.
/// Opens requests of both key schedules.
pub fn open_request(payload: &AiRequestPayload, escrow_secret: &[u8; 32]) -> Result<OpenedRequest, PrivateError> {
    let envelope = PrivateRequestEnvelope::parse(&payload.prompt)?;
    if envelope.split.is_some() {
        return Err(PrivateError::Malformed("the prompt is sent in parts"));
    }
    open_envelope(payload, &envelope, &envelope.ciphertext, escrow_secret)
}

/// [`open_request`] for a request sent in parts; `sealed` is its parts joined in order.
pub fn open_request_parts(payload: &AiRequestPayload, sealed: &[u8], escrow_secret: &[u8; 32]) -> Result<OpenedRequest, PrivateError> {
    let envelope = PrivateRequestEnvelope::parse(&payload.prompt)?;
    if envelope.split.as_ref() != Some(&SplitPrompt::of(sealed)) {
        return Err(PrivateError::Malformed("the parts do not match the request"));
    }
    open_envelope(payload, &envelope, sealed, escrow_secret)
}

fn open_envelope(
    payload: &AiRequestPayload,
    envelope: &PrivateRequestEnvelope,
    sealed: &[u8],
    escrow_secret: &[u8; 32],
) -> Result<OpenedRequest, PrivateError> {
    let sk = SecretKey::from_slice(escrow_secret).map_err(|_| PrivateError::InvalidKey)?;
    let (xonly, parity) = sk.x_only_public_key(SECP256K1);
    let my_key = xonly.serialize();
    let index = envelope.recipient_index(&my_key).ok_or(PrivateError::NotARecipient)?;
    // The requester lifted the x-only key to its even-Y point; match it.
    let sk_even = if parity == Parity::Odd { sk.negate() } else { sk };
    let ephemeral_point = PublicKey::from_slice(&envelope.ephemeral_pubkey).map_err(|_| PrivateError::InvalidKey)?;
    let shared = SharedSecret::new(&ephemeral_point, &sk_even).secret_bytes();
    let header = payload.header_bytes();
    // The request's key schedule is the one whose KEK authenticates the wrapped root key.
    let (schedule, root_key) = [KeySchedule::V2, KeySchedule::V1]
        .into_iter()
        .find_map(|schedule| {
            let kek = hkdf(schedule.salt(), &shared, &[INFO_KEK, &envelope.ephemeral_pubkey, &my_key]);
            let root_key = aead_decrypt(&kek, &envelope.nonce, &envelope.recipients[index].wrapped_root_key, &header).ok()?;
            Some((schedule, <[u8; PRIVATE_ROOT_KEY_LEN]>::try_from(root_key).ok()?))
        })
        .ok_or(PrivateError::Authentication)?;

    let mut aad = header.to_vec();
    aad.extend_from_slice(&payload.prompt[..envelope.header_len()]);
    let k_prompt = hkdf(schedule.salt(), &root_key, &[INFO_PROMPT]);
    let prompt = aead_decrypt(&k_prompt, &envelope.nonce, sealed, &aad)?;
    let key = match schedule {
        KeySchedule::V1 => response_key_v1(&root_key, &my_key),
        KeySchedule::V2 | KeySchedule::V3 => response_key_v2(&shared, &root_key, &my_key),
    };
    Ok(OpenedRequest { prompt, response_key: ResponseKey { key, responder: my_key }, recipient_index: index })
}

/// Responder side: seals `answer` for the requester under the key [`open_request`] returned.
/// `request_hash` is the value the response payload carries.
pub fn seal_response(key: &ResponseKey, request_hash: &[u8; 32], answer: &[u8]) -> Vec<u8> {
    seal_response_with_rng(key, request_hash, answer, &mut rand::rngs::OsRng)
}

/// [`seal_response`] with an explicit randomness source.
pub fn seal_response_with_rng<R: RngCore + CryptoRng>(
    key: &ResponseKey,
    request_hash: &[u8; 32],
    answer: &[u8],
    rng: &mut R,
) -> Vec<u8> {
    let mut nonce = [0u8; PRIVATE_NONCE_LEN];
    rng.fill_bytes(&mut nonce);
    let aad = response_aad(request_hash, &key.responder);
    let ciphertext = aead_encrypt(&key.key, &nonce, answer, &aad).expect("ChaCha20-Poly1305 seals any in-memory input");
    PrivateResponseEnvelope { nonce, ciphertext }.serialize()
}

/// Requester side: opens a response body sealed by `responder_escrow_pubkey` for `request_hash`.
pub fn open_response(
    secret: &PrivateRequestSecret,
    request_hash: &[u8; 32],
    responder_escrow_pubkey: &[u8; 32],
    body: &[u8],
) -> Result<Vec<u8>, PrivateError> {
    let envelope = PrivateResponseEnvelope::parse(body)?;
    let key = secret.response_key(responder_escrow_pubkey)?;
    let aad = response_aad(request_hash, responder_escrow_pubkey);
    aead_decrypt(&key, &envelope.nonce, &envelope.ciphertext, &aad)
}

fn response_aad(request_hash: &[u8; 32], responder_escrow_pubkey: &[u8; 32]) -> [u8; 64] {
    let mut aad = [0u8; 64];
    aad[..32].copy_from_slice(request_hash);
    aad[32..].copy_from_slice(responder_escrow_pubkey);
    aad
}

/// Key schedule 1's `k_response`: derivable by every recipient of the request.
fn response_key_v1(root_key: &[u8; 32], responder: &[u8; 32]) -> [u8; 32] {
    hkdf(KDF_SALT_V1, root_key, &[INFO_RESPONSE, responder])
}

/// Key schedule 2's `k_response`: `shared` is the requester–responder ECDH secret `ss_i`.
fn response_key_v2(shared: &[u8; 32], root_key: &[u8; 32], responder: &[u8; 32]) -> [u8; 32] {
    let mut ikm = [0u8; 64];
    ikm[..32].copy_from_slice(shared);
    ikm[32..].copy_from_slice(root_key);
    hkdf(KDF_SALT_V2, &ikm, &[INFO_RESPONSE, responder])
}

/// Key schedule 2's ephemeral secret: the first valid scalar of `HKDF(seed, "ephemeral" || ctr)`.
fn ephemeral_secret_v2(seed: &[u8; 32]) -> SecretKey {
    seed_scalar(seed, INFO_EPHEMERAL)
}

fn root_key_of(key_point: &[u8; 33]) -> [u8; PRIVATE_ROOT_KEY_LEN] {
    hkdf(KDF_SALT_V2, key_point, &[INFO_ROOT])
}

/// What the release carried by a request is bound to: its owner proof, itself bound to the request.
fn first_release_context(owner_proof: &[u8; KEY_PROOF_LEN]) -> ReleaseContext {
    ReleaseContext { request_txid: Sha256::digest(owner_proof).into(), round: 0 }
}

fn owner_context(header: &[u8; AI_REQUEST_HEADER_LEN], nonce: &[u8; PRIVATE_NONCE_LEN], response: &[u8; 33], outpoint: &[u8; 36]) -> Vec<u8> {
    [&header[..], nonce, response, outpoint].concat()
}

fn seed_scalar(seed: &[u8; 32], info: &[u8]) -> SecretKey {
    (0..=u8::MAX)
        .find_map(|ctr| SecretKey::from_slice(&hkdf(KDF_SALT_V2, seed, &[info, &[ctr]])).ok())
        .expect("an HKDF output is a valid scalar except with probability 2^-128")
}

/// The BIP-340 even-Y point of an x-only escrow pubkey.
fn lift_x(key: &[u8; 32]) -> Result<PublicKey, PrivateError> {
    XOnlyPublicKey::from_slice(key).map(|x| x.public_key(Parity::Even)).map_err(|_| PrivateError::InvalidKey)
}

/// HKDF-SHA256 (RFC 5869) restricted to a single 32-byte output block.
fn hkdf(salt: &[u8], ikm: &[u8], info: &[&[u8]]) -> [u8; 32] {
    let mut extract = <Hmac<Sha256> as Mac>::new_from_slice(salt).expect("HMAC accepts any key length");
    extract.update(ikm);
    let prk = extract.finalize().into_bytes();
    let mut expand = <Hmac<Sha256> as Mac>::new_from_slice(&prk).expect("HMAC accepts any key length");
    for part in info {
        expand.update(part);
    }
    expand.update(&[1u8]);
    let okm = expand.finalize().into_bytes();
    let mut out = [0u8; 32];
    out.copy_from_slice(&okm);
    out
}

fn aead_encrypt(key: &[u8; 32], nonce: &[u8; PRIVATE_NONCE_LEN], msg: &[u8], aad: &[u8]) -> Result<Vec<u8>, PrivateError> {
    ChaCha20Poly1305::new(Key::from_slice(key))
        .encrypt(Nonce::from_slice(nonce), Payload { msg, aad })
        .map_err(|_| PrivateError::Malformed("encryption failed"))
}

fn aead_decrypt(key: &[u8; 32], nonce: &[u8; PRIVATE_NONCE_LEN], msg: &[u8], aad: &[u8]) -> Result<Vec<u8>, PrivateError> {
    ChaCha20Poly1305::new(Key::from_slice(key))
        .decrypt(Nonce::from_slice(nonce), Payload { msg, aad })
        .map_err(|_| PrivateError::Authentication)
}

/// [`aead_decrypt`], or the bytes under the keystream when the tag does not match.
fn aead_read(key: &[u8; 32], nonce: &[u8; PRIVATE_NONCE_LEN], msg: &[u8], aad: &[u8]) -> Result<Vec<u8>, PrivateError> {
    aead_decrypt(key, nonce, msg, aad).or_else(|_| {
        let len = msg.len().saturating_sub(PRIVATE_TAG_LEN);
        let mut read = aead_encrypt(key, nonce, &msg[..len], aad)?;
        read.truncate(len);
        Ok(read)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    const MODEL: [u8; 32] = [0xAB; 32];

    #[test]
    fn the_released_key_reads_whatever_was_sealed() {
        let miners: Vec<[u8; 32]> = (1..=3u8).map(|i| [i; 32]).collect();
        let keys: Vec<[u8; 32]> = miners.iter().map(|s| escrow_pubkey_of(s).unwrap()).collect();
        let context = ReleaseContext { request_txid: [9; 32], round: 1 };
        let read = |payload: &AiRequestPayload, parts: &[u8], secret: &PrivateRequestSecret| -> Vec<u8> {
            let payload = AiRequestPayload::deserialize(&payload.serialize()).unwrap();
            let release = secret.release_key(&context, &keys).unwrap();
            let opened: Vec<OpenedRequest> =
                miners.iter().map(|s| open_request_keyless(&payload, parts, &release, &context, s).unwrap()).collect();
            assert!(opened.iter().all(|o| o.prompt == opened[0].prompt));
            for (o, key) in opened.iter().zip(&keys) {
                let body = seal_response(&o.response_key, &context.request_txid, b"answer");
                assert_eq!(open_response(secret, &context.request_txid, key, &body).unwrap(), b"answer");
            }
            opened[0].prompt.clone()
        };

        let prompt = vec![b'q'; 1_000];
        let (good, _, secret) = seal_request_keyless(MODEL, 64, 1_000, 300_000, &prompt, 25, &[5; 36]).unwrap();
        assert_eq!(read(&good, &[], &secret), prompt);
        let len = good.prompt.len();
        // The tag alone, one byte of the text, a cut text, nothing but noise, no text at all.
        let mut bad = good.clone();
        bad.prompt[len - 1] ^= 1;
        assert_eq!(read(&bad, &[], &secret), prompt);
        bad.prompt[len - PRIVATE_TAG_LEN - 1] ^= 1;
        assert_eq!(read(&bad, &[], &secret), [&prompt[..999], &[b'q' ^ 1]].concat());
        bad.prompt.truncate(len - 500);
        assert_eq!(read(&bad, &[], &secret), prompt[..500]);
        let sealed_at = len - prompt.len() - PRIVATE_TAG_LEN;
        bad.prompt[sealed_at..].fill(0xFF);
        assert_eq!(read(&bad, &[], &secret).len(), 500);
        bad.prompt.truncate(sealed_at + PRIVATE_TAG_LEN);
        assert!(read(&bad, &[], &secret).is_empty());

        // Parts that are not cut as announced, too short or too long in all.
        let prompt = vec![b'q'; MAX_KEYLESS_PROMPT_LEN + 1];
        let (good, parts, secret) = seal_request_keyless(MODEL, 64, 1_000, 300_000, &prompt, 25, &[5; 36]).unwrap();
        let sealed = parts.concat();
        assert_eq!(read(&good, &sealed, &secret), prompt);
        for parts in [sealed[..10].to_vec(), [&sealed[..], &[7; 5_000]].concat()] {
            let text = read(&good, &parts, &secret);
            assert_eq!(text.len(), prompt.len());
            assert_eq!(text[..10], prompt[..10]);
        }
        let release = secret.release_key(&context, &keys).unwrap();
        assert!(open_request_keyless(&good, &[], &release, &context, &miners[0]).is_err());
    }

    #[test]
    fn a_keyless_request_is_read_by_the_drawn_miners_only() {
        let secrets: Vec<[u8; 32]> = (1..=4u8).map(|i| [i; 32]).collect();
        let keys: Vec<[u8; 32]> = secrets.iter().map(|s| escrow_pubkey_of(s).unwrap()).collect();
        let context = ReleaseContext { request_txid: [9; 32], round: 1 };
        for len in [0, 100, MAX_KEYLESS_PROMPT_LEN, MAX_KEYLESS_PROMPT_LEN + 1] {
            let prompt = vec![b'q'; len];
            let (payload, parts, secret) = seal_request_keyless(MODEL, 64, 1_000, 300_000, &prompt, 25, &[5; 36]).unwrap();
            assert_eq!(parts.is_empty(), len <= MAX_KEYLESS_PROMPT_LEN);
            let bytes = payload.serialize();
            assert!(bytes.len() <= MAX_AI_REQUEST_PAYLOAD_LEN_H19);
            assert_eq!(AiRequestPayload::deserialize(&bytes).as_ref(), Some(&payload));
            let envelope = PrivateRequestEnvelope::parse(&payload.prompt).unwrap();
            assert_eq!(envelope.serialize(), payload.prompt);
            assert_eq!((envelope.header_bytes().len(), envelope.header_len()), (PRIVATE_KEYLESS_HEADER_LEN, PRIVATE_KEYLESS_HEADER_LEN));
            assert_eq!(PrivateRequestEnvelope::is_split(&payload.prompt), !parts.is_empty());
            envelope.verify_owner(&payload, &[5; 36]).unwrap();
            assert!(envelope.verify_owner(&payload, &[6; 36]).is_err());

            let secret = PrivateRequestSecret::from_hex(&secret.to_hex()).unwrap();
            let release = secret.release_key(&context, &keys[..3]).unwrap();
            let sealed = parts.concat();
            for (i, s) in secrets[..3].iter().enumerate() {
                let opened = open_request_keyless(&payload, &sealed, &release, &context, s).unwrap();
                assert_eq!(opened.prompt, prompt);
                let body = seal_response(&opened.response_key, &[9; 32], b"answer");
                assert_eq!(open_response(&secret, &[9; 32], &keys[i], &body).unwrap(), b"answer");
                assert!(open_response(&secret, &[9; 32], &keys[(i + 1) % 3], &body).is_err());
            }
            assert_eq!(open_request_keyless(&payload, &sealed, &release, &context, &secrets[3]), Err(PrivateError::NotARecipient));
            assert_eq!(open_request(&payload, &secrets[0]).is_err(), true);
            let late = ReleaseContext { round: 2, ..context };
            assert!(open_request_keyless(&payload, &sealed, &release, &late, &secrets[0]).is_err());
        }
    }

    #[test]
    fn a_named_request_is_read_at_once_by_the_named_miners_only() {
        let secrets: Vec<[u8; 32]> = (1..=5u8).map(|i| [i; 32]).collect();
        let escrows: Vec<[u8; 32]> = secrets.iter().map(|s| escrow_pubkey_of(s).unwrap()).collect();
        let (payload, secret) = seal_request_named(MODEL, 64, 1_000, 300_000, b"hello", 25, &[5; 36], &escrows[..3]).unwrap();
        let payload = AiRequestPayload::deserialize(&payload.serialize()).unwrap();
        let envelope = PrivateRequestEnvelope::parse(&payload.prompt).unwrap();
        assert_eq!(envelope.serialize(), payload.prompt);
        envelope.verify_owner(&payload, &[5; 36]).unwrap();
        let mut named = escrows[..3].to_vec();
        named.sort_unstable();
        assert_eq!(envelope.named_escrows(), Some(named));
        for s in &secrets[..3] {
            let opened = open_request_named(&payload, s).unwrap();
            assert_eq!(opened.prompt, b"hello");
            let body = seal_response(&opened.response_key, &[9; 32], b"answer");
            assert_eq!(open_response(&secret, &[9; 32], &escrow_pubkey_of(s).unwrap(), &body).unwrap(), b"answer");
        }
        assert!(open_request_named(&payload, &secrets[3]).is_err());

        // Later rounds still take a release of their own.
        let context = ReleaseContext { request_txid: [9; 32], round: 2 };
        let release = secret.release_key(&context, &escrows[3..]).unwrap();
        assert_eq!(open_request_keyless(&payload, &[], &release, &context, &secrets[3]).unwrap().prompt, b"hello");

        // A release of another request, or of another key, names nobody.
        let (other, _) = seal_request_named(MODEL, 64, 1_000, 300_000, b"hello", 25, &[5; 36], &escrows[..3]).unwrap();
        let mut mixed = envelope.clone();
        mixed.first_release = PrivateRequestEnvelope::parse(&other.prompt).unwrap().first_release;
        assert_eq!(mixed.named_escrows(), None);
    }

    #[test]
    fn a_named_request_fills_the_payload_and_parses_strictly() {
        let escrows: Vec<[u8; 32]> = (1..=3u8).map(|i| escrow_pubkey_of(&[i; 32]).unwrap()).collect();
        let room = max_named_prompt_len(3);
        let seal = |len: usize| seal_request_named(MODEL, 64, 1_000, 300_000, &vec![b'p'; len], 25, &[5; 36], &escrows);
        let (payload, _) = seal(room).unwrap();
        assert_eq!(payload.serialize().len(), MAX_AI_REQUEST_PAYLOAD_LEN_H19);
        assert_eq!(open_request_named(&payload, &[1; 32]).unwrap().prompt.len(), room);
        assert!(seal(room + 1).is_err());
        let prompt = seal(5).unwrap().0.prompt;
        let end = PRIVATE_KEYLESS_HEADER_LEN + KeyRelease::serialized_len(3);
        for len in [PRIVATE_KEYLESS_HEADER_LEN, end - 1, end, end + 4 + PRIVATE_TAG_LEN - 1] {
            assert!(PrivateRequestEnvelope::parse(&prompt[..len]).is_err(), "{len}");
        }
        for n in [0u8, 129] {
            let mut bad = prompt.clone();
            bad[PRIVATE_KEYLESS_HEADER_LEN] = n;
            assert!(PrivateRequestEnvelope::parse(&bad).is_err());
        }
        let mut fewer = prompt;
        fewer[PRIVATE_KEYLESS_HEADER_LEN] = 2;
        assert!(PrivateRequestEnvelope::parse(&fewer).map_or(true, |e| e.named_escrows().is_none()));
    }

    #[test]
    fn keyless_envelopes_parse_strictly() {
        let (payload, _, _) = seal_request_keyless(MODEL, 64, 1_000, 300_000, b"hello", 25, &[5; 36]).unwrap();
        let p = &payload.prompt;
        for len in 0..PRIVATE_KEYLESS_HEADER_LEN + 4 + PRIVATE_TAG_LEN {
            assert!(PrivateRequestEnvelope::parse(&p[..len]).is_err(), "{len}");
        }
        for point in [5, 50, 83] {
            let mut bad = p.clone();
            bad[point] = 7;
            assert_eq!(PrivateRequestEnvelope::parse(&bad), Err(PrivateError::InvalidKey));
        }
        let mut unsized_prompt = p.clone();
        unsized_prompt[PRIVATE_KEYLESS_HEADER_LEN..PRIVATE_KEYLESS_HEADER_LEN + 4].fill(0);
        assert!(PrivateRequestEnvelope::parse(&unsized_prompt).is_err());
    }

    fn rng(seed: u64) -> StdRng {
        StdRng::seed_from_u64(seed)
    }

    /// A (secret, x-only pubkey) escrow identity, optionally forced to a given key parity.
    fn escrow_key(rng: &mut StdRng, want_odd: Option<bool>) -> ([u8; 32], [u8; 32]) {
        loop {
            let sk = SecretKey::new(rng);
            let (xonly, parity) = sk.x_only_public_key(SECP256K1);
            if want_odd.is_none_or(|odd| odd == (parity == Parity::Odd)) {
                return (sk.secret_bytes(), xonly.serialize());
            }
        }
    }

    fn seal(prompt: &[u8], recipients: &[[u8; 32]], rng: &mut StdRng) -> (AiRequestPayload, PrivateRequestSecret) {
        seal_request_with_rng(MODEL, 256, 100_000_000, 30_000_000, prompt, recipients, rng).unwrap()
    }

    fn seal_v1(prompt: &[u8], recipients: &[[u8; 32]], rng: &mut StdRng) -> (AiRequestPayload, PrivateRequestSecret) {
        seal_request_v1_with_rng(MODEL, 256, 100_000_000, 30_000_000, prompt, recipients, rng).unwrap()
    }

    #[test]
    fn plaintext_prompts_are_not_private() {
        assert!(!PrivateRequestEnvelope::is_private(b"What is the capital of France?"));
        assert!(!PrivateRequestEnvelope::is_private(b""));
        assert!(!PrivateRequestEnvelope::is_private(b"KXP"));
        assert_eq!(PrivateRequestEnvelope::parse(b"hello"), Err(PrivateError::NotPrivate));
    }

    #[test]
    fn single_recipient_roundtrip_both_directions() {
        let mut r = rng(1);
        let (sk, pk) = escrow_key(&mut r, None);
        let prompt = b"Summarize the plot of Hamlet in three sentences.";
        let (payload, secret) = seal(prompt, &[pk], &mut r);

        assert!(payload.is_private());
        assert!(payload.serialize().len() <= MAX_AI_REQUEST_PRIVATE_PAYLOAD_LEN);
        let envelope = PrivateRequestEnvelope::parse(&payload.prompt).unwrap();
        assert_eq!(envelope.recipients.len(), 1);
        assert_eq!(envelope.serialize(), payload.prompt);
        // The ciphertext is opaque: the prompt never appears in the payload.
        assert!(!payload.serialize().windows(prompt.len()).any(|w| w == prompt));

        // The requester recomputes its ephemeral key from the secret it keeps.
        let ephemeral = PublicKey::from_secret_key(SECP256K1, &ephemeral_secret_v2(&secret.bytes)).serialize();
        assert_eq!(envelope.ephemeral_pubkey, ephemeral);

        let opened = open_request(&payload, &sk).unwrap();
        assert_eq!(opened.prompt, prompt);
        assert_eq!(opened.recipient_index, 0);
        assert_eq!(opened.response_key.responder(), &pk);

        let request_hash = [0x77u8; 32];
        let answer = b"Hamlet's uncle murders the king. Hamlet feigns madness and seeks revenge. Nearly everyone dies.";
        let body = seal_response_with_rng(&opened.response_key, &request_hash, answer, &mut r);
        assert!(PrivateResponseEnvelope::is_private(&body));
        assert!(!body.windows(answer.len()).any(|w| w == answer));
        assert_eq!(open_response(&secret, &request_hash, &pk, &body).unwrap(), answer);
    }

    #[test]
    fn odd_parity_escrow_keys_open_the_request() {
        let mut r = rng(2);
        let (sk_odd, pk_odd) = escrow_key(&mut r, Some(true));
        let (sk_even, pk_even) = escrow_key(&mut r, Some(false));
        let (payload, _) = seal(b"parity test", &[pk_odd, pk_even], &mut r);
        assert_eq!(open_request(&payload, &sk_odd).unwrap().prompt, b"parity test");
        assert_eq!(open_request(&payload, &sk_even).unwrap().prompt, b"parity test");
    }

    #[test]
    fn every_named_recipient_opens_and_nobody_else_does() {
        let mut r = rng(3);
        let ids: Vec<_> = (0..4).map(|_| escrow_key(&mut r, None)).collect();
        let named: Vec<[u8; 32]> = ids[..3].iter().map(|(_, pk)| *pk).collect();
        // Any order and duplicates on input; canonical ascending order on the wire.
        let mut input = named.clone();
        input.reverse();
        input.push(named[0]);
        let (payload, secret) = seal(b"multi", &input, &mut r);
        let envelope = PrivateRequestEnvelope::parse(&payload.prompt).unwrap();
        let mut expected = named.clone();
        expected.sort_unstable();
        assert_eq!(envelope.recipient_keys().copied().collect::<Vec<_>>(), expected);

        let opened: Vec<OpenedRequest> = ids[..3].iter().map(|(sk, _)| open_request(&payload, sk).unwrap()).collect();
        for o in &opened {
            assert_eq!(o.prompt, b"multi");
        }
        assert_eq!(open_request(&payload, &ids[3].0), Err(PrivateError::NotARecipient));

        // Each responder seals under its own key: same answer, different bodies, and a body
        // opened against the wrong responder key fails.
        let rh = [1u8; 32];
        let body_a = seal_response_with_rng(&opened[0].response_key, &rh, b"same answer", &mut r);
        let body_b = seal_response_with_rng(&opened[1].response_key, &rh, b"same answer", &mut r);
        assert_ne!(body_a, body_b);
        assert_eq!(open_response(&secret, &rh, &named[0], &body_a).unwrap(), b"same answer");
        assert_eq!(open_response(&secret, &rh, &named[1], &body_b).unwrap(), b"same answer");
        assert_eq!(open_response(&secret, &rh, &named[0], &body_b), Err(PrivateError::Authentication));
    }

    #[test]
    fn no_recipient_can_read_another_responders_answer() {
        let mut r = rng(10);
        let (sk_a, pk_a) = escrow_key(&mut r, None);
        let (sk_b, pk_b) = escrow_key(&mut r, Some(true));
        let (payload, secret) = seal(b"one prompt, two responders", &[pk_a, pk_b], &mut r);
        let a = open_request(&payload, &sk_a).unwrap();
        let b = open_request(&payload, &sk_b).unwrap();
        let rh = [4u8; 32];
        let body = seal_response_with_rng(&a.response_key, &rh, b"A ran the model", &mut r);
        assert_eq!(open_response(&secret, &rh, &pk_a, &body).unwrap(), b"A ran the model");

        // B unwrapped the same root key as A. Under key schedule 1 that was enough to derive A's
        // response key; now it is not.
        let root_key = secret.root_key();
        assert_ne!(a.response_key.key, response_key_v1(&root_key, &pk_a));
        let root_only = PrivateRequestSecret { schedule: KeySchedule::V1, bytes: root_key };
        assert_eq!(open_response(&root_only, &rh, &pk_a, &body), Err(PrivateError::Authentication));

        // B's own key does not open A's body, and A's body re-signed by B does not open as B's.
        let envelope = PrivateResponseEnvelope::parse(&body).unwrap();
        assert!(aead_decrypt(&b.response_key.key, &envelope.nonce, &envelope.ciphertext, &response_aad(&rh, &pk_a)).is_err());
        assert_eq!(open_response(&secret, &rh, &pk_b, &body), Err(PrivateError::Authentication));
    }

    #[test]
    fn schedule_1_requests_still_open_and_answer() {
        let mut r = rng(11);
        let (sk_a, pk_a) = escrow_key(&mut r, None);
        let (sk_b, pk_b) = escrow_key(&mut r, Some(true));
        let (payload, secret) = seal_v1(b"sealed by an older client", &[pk_a, pk_b], &mut r);
        let a = open_request(&payload, &sk_a).unwrap();
        assert_eq!(a.prompt, b"sealed by an older client");
        assert_eq!(open_request(&payload, &sk_b).unwrap().prompt, b"sealed by an older client");

        // The older client printed the bare root key; it still opens the answer.
        let rh = [5u8; 32];
        let body = seal_response_with_rng(&a.response_key, &rh, b"answer", &mut r);
        assert_eq!(secret.to_hex(), hex::encode(secret.root_key()));
        let printed = PrivateRequestSecret::from_hex(&secret.to_hex()).unwrap();
        assert_eq!(open_response(&printed, &rh, &pk_a, &body).unwrap(), b"answer");
        // Schedule 1's response key is the one every recipient can derive from the root key.
        assert_eq!(a.response_key.key, response_key_v1(&secret.root_key(), &pk_a));
    }

    #[test]
    fn request_tampering_is_detected() {
        let mut r = rng(4);
        let (sk, pk) = escrow_key(&mut r, None);
        let (payload, _) = seal(b"tamper me", &[pk], &mut r);

        // Ciphertext byte flip.
        let mut t = payload.clone();
        let last = t.prompt.len() - 1;
        t.prompt[last] ^= 0x01;
        assert_eq!(open_request(&t, &sk), Err(PrivateError::Authentication));

        // Re-parameterized header: the wrapped key and the prompt are both bound to it.
        let mut t = payload.clone();
        t.max_tokens = 4096;
        assert_eq!(open_request(&t, &sk), Err(PrivateError::Authentication));
        let mut t = payload.clone();
        t.model_id = [0xCD; 32];
        assert_eq!(open_request(&t, &sk), Err(PrivateError::Authentication));

        // A wrapped key transplanted from another request to the same recipient.
        let (other, _) = seal(b"another request", &[pk], &mut r);
        let mut t = payload.clone();
        let at = PRIVATE_REQUEST_HEADER_LEN + 32;
        t.prompt[at..at + PRIVATE_WRAPPED_KEY_LEN].copy_from_slice(&other.prompt[at..at + PRIVATE_WRAPPED_KEY_LEN]);
        assert_eq!(open_request(&t, &sk), Err(PrivateError::Authentication));
    }

    #[test]
    fn a_prompt_sent_in_parts_round_trips() {
        let mut r = rng(11);
        let (sk, pk) = escrow_key(&mut r, None);
        for len in [1, PROMPT_PART_LEN - PRIVATE_TAG_LEN, PROMPT_PART_LEN, 5 * PROMPT_PART_LEN + 7] {
            let prompt: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            let (payload, parts, secret) = seal_request_in_parts(MODEL, 256, 1, 1, &prompt, 9, &[pk]).unwrap();
            assert!(PrivateRequestEnvelope::is_split(&payload.prompt));
            let envelope = PrivateRequestEnvelope::parse(&payload.prompt).unwrap();
            assert_eq!(envelope.serialize(), payload.prompt);
            assert_eq!(envelope.sealed_len(), len + PRIVATE_TAG_LEN);
            assert_eq!(envelope.prompt_tokens, Some(9));
            let split = envelope.split.unwrap();
            assert_eq!(split.parts, parts.iter().map(|p| part_hash(p)).collect::<Vec<_>>());
            assert_eq!(parts.len(), (len + PRIVATE_TAG_LEN).div_ceil(PROMPT_PART_LEN));

            let mut sealed = parts.concat();
            let opened = open_request_parts(&payload, &sealed, &sk).unwrap();
            assert_eq!(opened.prompt, prompt);
            let body = seal_response(&opened.response_key, &[2u8; 32], b"answer");
            assert_eq!(open_response(&secret, &[2u8; 32], &pk, &body).unwrap(), b"answer");
            assert!(open_request(&payload, &sk).is_err());
            sealed[0] ^= 1;
            assert!(open_request_parts(&payload, &sealed, &sk).is_err());
        }
    }

    #[test]
    fn a_sized_prompt_round_trips() {
        let mut r = rng(13);
        let (sk, pk) = escrow_key(&mut r, None);
        let (payload, parts, _) = seal_request_h19(MODEL, 256, 1, 1, b"hello", 5, &[pk]).unwrap();
        assert!(parts.is_empty());
        assert!(!PrivateRequestEnvelope::is_split(&payload.prompt));
        let envelope = PrivateRequestEnvelope::parse(&payload.prompt).unwrap();
        assert_eq!((envelope.prompt_tokens, envelope.sealed_len()), (Some(5), 5 + PRIVATE_TAG_LEN));
        assert_eq!(envelope.serialize(), payload.prompt);
        assert_eq!(open_request(&payload, &sk).unwrap().prompt, b"hello");
        let at = PRIVATE_REQUEST_HEADER_LEN + PRIVATE_RECIPIENT_ENTRY_LEN;
        let mut zero = payload.prompt.clone();
        zero[at..at + 4].fill(0);
        assert_eq!(PrivateRequestEnvelope::parse(&zero), Err(PrivateError::Malformed("bad prompt size")));
        assert!(PrivateRequestEnvelope::parse(&payload.prompt[..at + 4 + PRIVATE_TAG_LEN - 1]).is_err());

        let max = max_private_prompt_len_h19(1);
        for (len, split) in [(max, false), (max + 1, true)] {
            let (payload, parts, _) = seal_request_h19(MODEL, 256, 1, 1, &vec![1u8; len], 7, &[pk]).unwrap();
            assert_eq!((PrivateRequestEnvelope::is_split(&payload.prompt), !parts.is_empty()), (split, split));
            assert!(payload.serialize().len() <= MAX_AI_REQUEST_PAYLOAD_LEN_H19);
        }
    }

    #[test]
    fn a_malformed_part_list_is_refused() {
        let mut r = rng(12);
        let (_, pk) = escrow_key(&mut r, None);
        let (payload, _, _) = seal_request_in_parts(MODEL, 256, 1, 1, &vec![7u8; 40_000], 9, &[pk]).unwrap();
        let at = PRIVATE_REQUEST_HEADER_LEN + PRIVATE_RECIPIENT_ENTRY_LEN + 4;
        let with_len = |len: u32| {
            let mut p = payload.prompt.clone();
            p[at..at + 4].copy_from_slice(&len.to_le_bytes());
            PrivateRequestEnvelope::parse(&p)
        };
        assert!(with_len(2 * PROMPT_PART_LEN as u32).is_ok());
        for len in [0, PRIVATE_TAG_LEN as u32, PROMPT_PART_LEN as u32, 2 * PROMPT_PART_LEN as u32 + 1, u32::MAX] {
            assert_eq!(with_len(len), Err(PrivateError::Malformed("bad part list")), "{len}");
        }
        assert!(PrivateRequestEnvelope::parse(&payload.prompt[..payload.prompt.len() - 1]).is_err());
        let too_long = vec![0u8; MAX_PROMPT_PARTS * PROMPT_PART_LEN];
        assert!(matches!(seal_request_in_parts(MODEL, 256, 1, 1, &too_long, 9, &[pk]), Err(PrivateError::PromptTooLarge(..))));
    }

    #[test]
    fn response_tampering_is_detected() {
        let mut r = rng(5);
        let (sk, pk) = escrow_key(&mut r, None);
        let (payload, secret) = seal(b"q", &[pk], &mut r);
        let (_, other_secret) = seal(b"q", &[pk], &mut r);
        let key = open_request(&payload, &sk).unwrap().response_key.clone();
        let rh = [2u8; 32];
        let body = seal_response_with_rng(&key, &rh, b"answer", &mut r);
        assert_eq!(open_response(&secret, &rh, &pk, &body).unwrap(), b"answer");

        let mut t = body.clone();
        let last = t.len() - 1;
        t[last] ^= 0x80;
        assert_eq!(open_response(&secret, &rh, &pk, &t), Err(PrivateError::Authentication));
        assert_eq!(open_response(&secret, &[3u8; 32], &pk, &body), Err(PrivateError::Authentication));
        assert_eq!(open_response(&other_secret, &rh, &pk, &body), Err(PrivateError::Authentication));
        assert_eq!(open_response(&secret, &rh, &pk, b"plain text error"), Err(PrivateError::NotPrivate));
        assert_eq!(open_response(&secret, &rh, &pk, &body[..20]), Err(PrivateError::Malformed("truncated response envelope")));
        assert_eq!(open_response(&secret, &rh, &[0xFF; 32], &body), Err(PrivateError::InvalidKey));
    }

    #[test]
    fn parse_rejects_malformed_envelopes() {
        let mut r = rng(6);
        let (_, pk) = escrow_key(&mut r, None);
        let (payload, _) = seal(b"x", &[pk], &mut r);
        let good = payload.prompt.clone();

        let mut bad = good.clone();
        bad[4] = 7;
        assert_eq!(PrivateRequestEnvelope::parse(&bad), Err(PrivateError::Malformed("unsupported version")));

        let mut bad = good.clone();
        bad[50] = 0;
        assert_eq!(PrivateRequestEnvelope::parse(&bad), Err(PrivateError::Malformed("no recipients")));

        let mut bad = good.clone();
        bad[50] = (MAX_PRIVATE_RECIPIENTS + 1) as u8;
        assert_eq!(PrivateRequestEnvelope::parse(&bad), Err(PrivateError::TooManyRecipients(MAX_PRIVATE_RECIPIENTS + 1)));

        let mut bad = good.clone();
        bad[50] = 2;
        assert_eq!(PrivateRequestEnvelope::parse(&bad), Err(PrivateError::Malformed("truncated recipients or ciphertext")));

        let mut bad = good.clone();
        bad[5] = 0x05; // not a valid compressed-point prefix
        assert_eq!(PrivateRequestEnvelope::parse(&bad), Err(PrivateError::InvalidKey));

        let mut bad = good.clone();
        bad[PRIVATE_REQUEST_HEADER_LEN..PRIVATE_REQUEST_HEADER_LEN + 32].copy_from_slice(&[0xFF; 32]); // x >= p
        assert_eq!(PrivateRequestEnvelope::parse(&bad), Err(PrivateError::InvalidKey));

        assert_eq!(PrivateRequestEnvelope::parse(&good[..40]), Err(PrivateError::Malformed("truncated header")));

        // Recipients must be strictly ascending: swap two entries of a two-recipient envelope.
        let (_, pk2) = escrow_key(&mut r, None);
        let (two, _) = seal(b"x", &[pk, pk2], &mut r);
        let e = PrivateRequestEnvelope::parse(&two.prompt).unwrap();
        let mut swapped = e.clone();
        swapped.recipients.swap(0, 1);
        assert_eq!(
            PrivateRequestEnvelope::parse(&swapped.serialize()),
            Err(PrivateError::Malformed("recipients not strictly ascending"))
        );
        let mut dup = e.clone();
        dup.recipients[1] = dup.recipients[0];
        assert_eq!(PrivateRequestEnvelope::parse(&dup.serialize()), Err(PrivateError::Malformed("recipients not strictly ascending")));
    }

    #[test]
    fn seal_validates_recipients_and_size() {
        let mut r = rng(7);
        let (_, pk) = escrow_key(&mut r, None);
        assert_eq!(seal_request_with_rng(MODEL, 1, 1, 1, b"p", &[], &mut r).unwrap_err(), PrivateError::Malformed("no recipients"));
        assert_eq!(seal_request_with_rng(MODEL, 1, 1, 1, b"p", &[[0xFF; 32]], &mut r).unwrap_err(), PrivateError::InvalidKey);
        let many: Vec<[u8; 32]> = (0..MAX_PRIVATE_RECIPIENTS + 1).map(|_| escrow_key(&mut r, None).1).collect();
        assert_eq!(
            seal_request_with_rng(MODEL, 1, 1, 1, b"p", &many, &mut r).unwrap_err(),
            PrivateError::TooManyRecipients(MAX_PRIVATE_RECIPIENTS + 1)
        );

        let max = max_private_prompt_len_h19(1);
        let (payload, _) = seal(&vec![b'a'; max], &[pk], &mut r);
        assert_eq!(payload.serialize().len(), MAX_AI_REQUEST_PAYLOAD_LEN_H19 - 4, "a sized envelope takes four more bytes");
        assert!(AiRequestPayload::deserialize(&payload.serialize()).is_some());
        assert_eq!(
            seal_request_with_rng(MODEL, 1, 1, 1, &vec![b'a'; max + 1], &[pk], &mut r).unwrap_err(),
            PrivateError::PromptTooLarge(max + 1, max)
        );
        let (legacy, _) = seal(&vec![b'a'; max_private_prompt_len(1)], &[pk], &mut r);
        assert_eq!(legacy.serialize().len(), MAX_AI_REQUEST_PRIVATE_PAYLOAD_LEN);
        // A full cohort still fits a useful prompt, and parses back.
        let full: Vec<[u8; 32]> = many[..MAX_PRIVATE_RECIPIENTS].to_vec();
        assert!(max_private_prompt_len_h19(MAX_PRIVATE_RECIPIENTS) >= 4_000);
        let (payload, _) = seal(&vec![b'b'; max_private_prompt_len_h19(MAX_PRIVATE_RECIPIENTS)], &full, &mut r);
        assert_eq!(payload.serialize().len(), MAX_AI_REQUEST_PAYLOAD_LEN_H19 - 4);
        assert_eq!(PrivateRequestEnvelope::parse(&payload.prompt).unwrap().recipients.len(), MAX_PRIVATE_RECIPIENTS);
    }

    #[test]
    fn sealing_is_randomized() {
        let mut r = rng(8);
        let (_, pk) = escrow_key(&mut r, None);
        let (a, sa) = seal(b"same", &[pk], &mut r);
        let (b, sb) = seal(b"same", &[pk], &mut r);
        assert_ne!(a.prompt, b.prompt);
        assert_ne!(sa, sb);
    }

    #[test]
    fn secret_hex_roundtrip_and_pubkey_derivation() {
        let mut r = rng(9);
        let (sk, pk) = escrow_key(&mut r, None);
        assert_eq!(escrow_pubkey_of(&sk).unwrap(), pk);

        let secret = PrivateRequestSecret { schedule: KeySchedule::V2, bytes: [0x42; 32] };
        assert_eq!(secret.to_hex(), format!("02{}", "42".repeat(32)));
        assert_eq!(PrivateRequestSecret::from_hex(&secret.to_hex()).unwrap(), secret);
        // A bare 32-byte key is the root key an older client printed, even when it starts with 02.
        let legacy = PrivateRequestSecret::from_hex(&"02".repeat(32)).unwrap();
        assert_eq!(legacy.schedule, KeySchedule::V1);
        assert_eq!(legacy.to_hex(), "02".repeat(32));

        assert!(PrivateRequestSecret::from_hex("zz").is_err());
        assert!(PrivateRequestSecret::from_hex("00").is_err());
        assert!(PrivateRequestSecret::from_hex(&format!("04{}", "42".repeat(32))).is_err());
        assert!(PrivateRequestSecret::from_hex(&format!("02{}", "42".repeat(33))).is_err());
    }
}
