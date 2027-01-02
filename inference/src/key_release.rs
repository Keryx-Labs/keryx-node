//! Release of the root key of a private request to the miners drawn to answer it.
//!
//! The request commits to a key point `K` as `E = e*G`, `C0 = K + e*R0`, `R0` being a point of
//! unknown discrete logarithm. A release carries `C_i = K + e*R_i` for every drawn escrow key
//! `R_i` and one proof that all of them hold the committed `K`.
//!
//! Release wire format:
//!
//! ```text
//! [n: 1] n x { [escrow_pubkey: 32 x-only, strictly ascending] [C_i: 33] } [proof: 64]
//! ```

use std::sync::OnceLock;

use secp256k1::{Parity, PublicKey, SECP256K1, Scalar, SecretKey, XOnlyPublicKey};
use sha2::{Digest, Sha256};

use crate::private::{MAX_PRIVATE_RECIPIENTS, PrivateError};

pub const KEY_PROOF_LEN: usize = 64;
/// One released key: the escrow pubkey it is for and its point.
pub const RELEASED_KEY_LEN: usize = 32 + 33;

const DOMAIN_BASE: &[u8] = b"KeryxKeyReleaseV1/base";
const DOMAIN_STATEMENT: &[u8] = b"KeryxKeyReleaseV1/statement";
const DOMAIN_WEIGHT: &[u8] = b"KeryxKeyReleaseV1/weight";
const DOMAIN_CHALLENGE: &[u8] = b"KeryxKeyReleaseV1/challenge";
const DOMAIN_NONCE: &[u8] = b"KeryxKeyReleaseV1/nonce";
const DOMAIN_OWNER: &[u8] = b"KeryxKeyReleaseV1/owner";

/// What a request commits its key to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyCommitment {
    pub ephemeral: PublicKey,
    pub commitment: PublicKey,
}

/// What a release is bound to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReleaseContext {
    pub request_txid: [u8; 32],
    pub round: u8,
}

/// The key of a request, sealed to the miners drawn in one round.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyRelease {
    /// Strictly ascending by escrow pubkey.
    pub keys: Vec<([u8; 32], PublicKey)>,
    pub proof: [u8; KEY_PROOF_LEN],
}

fn digest(domain: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    let mut h = Sha256::new();
    for part in std::iter::once(&domain).chain(parts) {
        h.update((part.len() as u32).to_le_bytes());
        h.update(part);
    }
    h.finalize().into()
}

fn scalar(domain: &[u8], parts: &[&[u8]]) -> Result<SecretKey, PrivateError> {
    SecretKey::from_slice(&digest(domain, parts)).map_err(|_| PrivateError::InvalidKey)
}

fn mul(point: &PublicKey, by: &SecretKey) -> Result<PublicKey, PrivateError> {
    point.mul_tweak(SECP256K1, &Scalar::from(*by)).map_err(|_| PrivateError::InvalidKey)
}

fn add(a: &PublicKey, b: &PublicKey) -> Result<PublicKey, PrivateError> {
    a.combine(b).map_err(|_| PrivateError::InvalidKey)
}

fn sub(a: &PublicKey, b: &PublicKey) -> Result<PublicKey, PrivateError> {
    add(a, &b.negate(SECP256K1))
}

fn lift(key: &[u8; 32]) -> Result<PublicKey, PrivateError> {
    let x = XOnlyPublicKey::from_slice(key).map_err(|_| PrivateError::InvalidKey)?;
    Ok(PublicKey::from_x_only_public_key(x, Parity::Even))
}

/// `R0`: the first valid x coordinate among the counter hashes of its domain, with the odd y no
/// escrow key is lifted to.
fn base_point() -> &'static PublicKey {
    static BASE: OnceLock<PublicKey> = OnceLock::new();
    BASE.get_or_init(|| (0u32..).find_map(|i| lift(&digest(DOMAIN_BASE, &[&i.to_le_bytes()])).ok()).unwrap().negate(SECP256K1))
}

/// `nonce + challenge * secret`.
fn respond(nonce: &SecretKey, challenge: &SecretKey, secret: &SecretKey) -> Result<SecretKey, PrivateError> {
    secret
        .mul_tweak(&Scalar::from(*challenge))
        .and_then(|cs| cs.add_tweak(&Scalar::from(*nonce)))
        .map_err(|_| PrivateError::InvalidKey)
}

fn join_proof(challenge: &SecretKey, response: &SecretKey) -> [u8; KEY_PROOF_LEN] {
    let mut proof = [0u8; KEY_PROOF_LEN];
    proof[..32].copy_from_slice(&challenge.secret_bytes());
    proof[32..].copy_from_slice(&response.secret_bytes());
    proof
}

fn split_proof(proof: &[u8; KEY_PROOF_LEN]) -> Result<(SecretKey, SecretKey), PrivateError> {
    let part = |b: &[u8]| SecretKey::from_slice(b).map_err(|_| PrivateError::Authentication);
    Ok((part(&proof[..32])?, part(&proof[32..])?))
}

/// `s*base - c*image`: the nonce point a valid proof was made with.
fn nonce_point(base: &PublicKey, image: &PublicKey, c: &SecretKey, s: &SecretKey) -> Result<PublicKey, PrivateError> {
    sub(&mul(base, s)?, &mul(image, c)?)
}

impl KeyCommitment {
    /// Parses the ephemeral key and the commitment, compressed and joined.
    pub fn parse(bytes: &[u8; 66]) -> Result<Self, PrivateError> {
        let point = |b: &[u8]| PublicKey::from_slice(b).map_err(|_| PrivateError::InvalidKey);
        Ok(Self { ephemeral: point(&bytes[..33])?, commitment: point(&bytes[33..])? })
    }

    /// Commits to `key` under the ephemeral secret `e`.
    pub fn new(key: &PublicKey, e: &SecretKey) -> Result<Self, PrivateError> {
        Ok(Self { ephemeral: e.public_key(SECP256K1), commitment: add(key, &mul(base_point(), e)?)? })
    }

    /// Proves the knowledge of the ephemeral secret, bound to `context`.
    pub fn prove_owner(&self, e: &SecretKey, context: &[u8]) -> Result<[u8; KEY_PROOF_LEN], PrivateError> {
        let statement = self.owner_statement(context);
        let nonce = scalar(DOMAIN_NONCE, &[&e.secret_bytes(), &statement])?;
        let c = scalar(DOMAIN_CHALLENGE, &[&statement, &nonce.public_key(SECP256K1).serialize()])?;
        Ok(join_proof(&c, &respond(&nonce, &c, e)?))
    }

    pub fn verify_owner(&self, context: &[u8], proof: &[u8; KEY_PROOF_LEN]) -> Result<(), PrivateError> {
        let (c, s) = split_proof(proof)?;
        let nonce = sub(&s.public_key(SECP256K1), &mul(&self.ephemeral, &c)?)?;
        let expected = scalar(DOMAIN_CHALLENGE, &[&self.owner_statement(context), &nonce.serialize()])?;
        if expected == c { Ok(()) } else { Err(PrivateError::Authentication) }
    }

    fn owner_statement(&self, context: &[u8]) -> [u8; 32] {
        digest(DOMAIN_OWNER, &[&self.ephemeral.serialize(), &self.commitment.serialize(), context])
    }

    /// The statement of a release of `keys`: its hash and the weighted sums `B`, `D` such that
    /// `D = e*B` when every key holds the committed one.
    fn statement(&self, context: &ReleaseContext, keys: &[([u8; 32], PublicKey)]) -> Result<([u8; 32], PublicKey, PublicKey), PrivateError> {
        let mut h = Sha256::new();
        for (escrow, point) in keys {
            h.update(escrow);
            h.update(point.serialize());
        }
        let list: [u8; 32] = h.finalize().into();
        let statement = digest(
            DOMAIN_STATEMENT,
            &[&context.request_txid, &[context.round], &self.ephemeral.serialize(), &self.commitment.serialize(), &list],
        );
        let mut bases = Vec::with_capacity(keys.len());
        let mut images = Vec::with_capacity(keys.len());
        for (i, (escrow, point)) in keys.iter().enumerate() {
            let weight = scalar(DOMAIN_WEIGHT, &[&statement, &(i as u32).to_le_bytes()])?;
            bases.push(mul(&sub(&lift(escrow)?, base_point())?, &weight)?);
            images.push(mul(&sub(point, &self.commitment)?, &weight)?);
        }
        let sum = |points: &[PublicKey]| {
            PublicKey::combine_keys(&points.iter().collect::<Vec<_>>()).map_err(|_| PrivateError::InvalidKey)
        };
        Ok((statement, sum(&bases)?, sum(&images)?))
    }
}

impl KeyRelease {
    /// Seals `key` to `escrows` under the ephemeral secret `e` the request committed it with.
    pub fn seal(key: &PublicKey, e: &SecretKey, context: &ReleaseContext, escrows: &[[u8; 32]]) -> Result<Self, PrivateError> {
        let mut escrows = escrows.to_vec();
        escrows.sort_unstable();
        escrows.dedup();
        if escrows.is_empty() {
            return Err(PrivateError::Malformed("no recipients"));
        }
        if escrows.len() > MAX_PRIVATE_RECIPIENTS {
            return Err(PrivateError::TooManyRecipients(escrows.len()));
        }
        let keys = escrows
            .into_iter()
            .map(|escrow| Ok((escrow, add(key, &mul(&lift(&escrow)?, e)?)?)))
            .collect::<Result<Vec<_>, PrivateError>>()?;
        let (statement, base, _) = KeyCommitment::new(key, e)?.statement(context, &keys)?;
        let nonce = scalar(DOMAIN_NONCE, &[&e.secret_bytes(), &statement])?;
        let c = scalar(DOMAIN_CHALLENGE, &[&statement, &nonce.public_key(SECP256K1).serialize(), &mul(&base, &nonce)?.serialize()])?;
        Ok(Self { keys, proof: join_proof(&c, &respond(&nonce, &c, e)?) })
    }

    /// Checks that every key of the release holds the one `commitment` commits to.
    pub fn verify(&self, commitment: &KeyCommitment, context: &ReleaseContext) -> Result<(), PrivateError> {
        let (c, s) = split_proof(&self.proof)?;
        let (statement, base, image) = commitment.statement(context, &self.keys)?;
        let on_g = sub(&s.public_key(SECP256K1), &mul(&commitment.ephemeral, &c)?)?;
        let on_base = nonce_point(&base, &image, &c, &s)?;
        let expected = scalar(DOMAIN_CHALLENGE, &[&statement, &on_g.serialize(), &on_base.serialize()])?;
        if expected == c { Ok(()) } else { Err(PrivateError::Authentication) }
    }

    /// Reads the key with the escrow secret of one of its recipients, compressed; all zeros for the
    /// identity, which a commitment may hold.
    pub fn open(&self, commitment: &KeyCommitment, escrow_secret: &[u8; 32]) -> Result<[u8; 33], PrivateError> {
        let sk = SecretKey::from_slice(escrow_secret).map_err(|_| PrivateError::InvalidKey)?;
        let (xonly, parity) = sk.x_only_public_key(SECP256K1);
        let (_, point) =
            self.keys.iter().find(|(escrow, _)| *escrow == xonly.serialize()).ok_or(PrivateError::NotARecipient)?;
        let sk = if parity == Parity::Odd { sk.negate() } else { sk };
        let shared = mul(&commitment.ephemeral, &sk)?;
        if *point == shared {
            return Ok([0; 33]);
        }
        Ok(sub(point, &shared)?.serialize())
    }

    /// Length of a release of `n` keys.
    pub const fn serialized_len(n: usize) -> usize {
        1 + n * RELEASED_KEY_LEN + KEY_PROOF_LEN
    }

    pub fn escrows(&self) -> impl Iterator<Item = &[u8; 32]> {
        self.keys.iter().map(|(escrow, _)| escrow)
    }

    pub fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(1 + self.keys.len() * RELEASED_KEY_LEN + KEY_PROOF_LEN);
        out.push(self.keys.len() as u8);
        for (escrow, point) in &self.keys {
            out.extend_from_slice(escrow);
            out.extend_from_slice(&point.serialize());
        }
        out.extend_from_slice(&self.proof);
        out
    }

    /// The escrow keys of a serialized release, its length checked and nothing else.
    pub fn peek_escrows(bytes: &[u8]) -> Option<impl Iterator<Item = [u8; 32]> + '_> {
        let n = *bytes.first()? as usize;
        (n > 0 && n <= MAX_PRIVATE_RECIPIENTS && bytes.len() == 1 + n * RELEASED_KEY_LEN + KEY_PROOF_LEN)
            .then(|| bytes[1..1 + n * RELEASED_KEY_LEN].chunks_exact(RELEASED_KEY_LEN).map(|entry| entry[..32].try_into().unwrap()))
    }

    /// Strict parse: exact length, valid points, keys strictly ascending.
    pub fn parse(bytes: &[u8]) -> Result<Self, PrivateError> {
        let n = *bytes.first().ok_or(PrivateError::Malformed("empty key release"))? as usize;
        if n == 0 || n > MAX_PRIVATE_RECIPIENTS || bytes.len() != 1 + n * RELEASED_KEY_LEN + KEY_PROOF_LEN {
            return Err(PrivateError::Malformed("bad key release length"));
        }
        let (entries, proof) = bytes[1..].split_at(n * RELEASED_KEY_LEN);
        let keys = entries
            .chunks_exact(RELEASED_KEY_LEN)
            .map(|entry| {
                let escrow: [u8; 32] = entry[..32].try_into().unwrap();
                lift(&escrow)?;
                Ok((escrow, PublicKey::from_slice(&entry[32..]).map_err(|_| PrivateError::InvalidKey)?))
            })
            .collect::<Result<Vec<_>, PrivateError>>()?;
        if !keys.windows(2).all(|w| w[0].0 < w[1].0) {
            return Err(PrivateError::Malformed("recipients not strictly ascending"));
        }
        Ok(Self { keys, proof: proof.try_into().unwrap() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn secret(i: u8) -> SecretKey {
        scalar(b"test", &[&[i]]).unwrap()
    }

    fn escrow(i: u8) -> [u8; 32] {
        secret(i).x_only_public_key(SECP256K1).0.serialize()
    }

    const CONTEXT: ReleaseContext = ReleaseContext { request_txid: [7; 32], round: 1 };

    fn setup(n: u8) -> (PublicKey, SecretKey, KeyCommitment, KeyRelease) {
        let (key, e) = (secret(200).public_key(SECP256K1), secret(201));
        let commitment = KeyCommitment::new(&key, &e).unwrap();
        let release = KeyRelease::seal(&key, &e, &CONTEXT, &(1..=n).map(escrow).collect::<Vec<_>>()).unwrap();
        (key, e, commitment, release)
    }

    #[test]
    fn every_recipient_reads_the_committed_key_and_nobody_else() {
        for n in [1u8, 3, 16, 128] {
            let (key, _, commitment, release) = setup(n);
            release.verify(&commitment, &CONTEXT).unwrap();
            assert_eq!(KeyRelease::parse(&release.serialize()).unwrap(), release);
            for i in 1..=n {
                assert_eq!(release.open(&commitment, &secret(i).secret_bytes()).unwrap(), key.serialize());
            }
            assert_eq!(release.open(&commitment, &secret(199).secret_bytes()), Err(PrivateError::NotARecipient));
        }
    }

    #[test]
    fn a_release_of_another_key_is_refused() {
        let (key, e, commitment, release) = setup(3);
        let other = secret(202).public_key(SECP256K1);
        // One recipient gets another key, the proof kept.
        for i in 0..3 {
            let mut bad = release.clone();
            bad.keys[i].1 = add(&bad.keys[i].1, &other).unwrap();
            assert!(bad.verify(&commitment, &CONTEXT).is_err());
            // Errors that cancel out in a plain sum.
            let mut bad = release.clone();
            bad.keys[i].1 = add(&bad.keys[i].1, &other).unwrap();
            bad.keys[(i + 1) % 3].1 = sub(&bad.keys[(i + 1) % 3].1, &other).unwrap();
            let (statement, base, _) = commitment.statement(&CONTEXT, &bad.keys).unwrap();
            let nonce = secret(203);
            let points = [nonce.public_key(SECP256K1).serialize(), mul(&base, &nonce).unwrap().serialize()];
            let c = scalar(DOMAIN_CHALLENGE, &[&statement, &points[0], &points[1]]).unwrap();
            bad.proof = join_proof(&c, &respond(&nonce, &c, &e).unwrap());
            assert!(bad.verify(&commitment, &CONTEXT).is_err());
        }
        let escrows: Vec<_> = (1..=3).map(escrow).collect();
        assert!(KeyRelease::seal(&other, &e, &CONTEXT, &escrows).unwrap().verify(&commitment, &CONTEXT).is_err());
        assert!(KeyRelease::seal(&key, &secret(204), &CONTEXT, &escrows).unwrap().verify(&commitment, &CONTEXT).is_err());
    }

    #[test]
    fn a_release_is_bound_to_its_request_round_and_recipients() {
        let (_, _, commitment, release) = setup(3);
        assert!(release.verify(&commitment, &ReleaseContext { round: 2, ..CONTEXT }).is_err());
        assert!(release.verify(&commitment, &ReleaseContext { request_txid: [8; 32], ..CONTEXT }).is_err());
        let mut fewer = release.clone();
        fewer.keys.pop();
        assert!(fewer.verify(&commitment, &CONTEXT).is_err());
        let mut other = release.clone();
        other.keys[0].0 = escrow(9);
        assert!(other.verify(&commitment, &CONTEXT).is_err());
        for at in 0..KEY_PROOF_LEN {
            let mut bad = release.clone();
            bad.proof[at] ^= 1;
            assert!(bad.verify(&commitment, &CONTEXT).is_err());
        }
    }

    #[test]
    fn every_valid_escrow_key_takes_a_release() {
        let (key, e, commitment, _) = setup(1);
        let base = base_point().x_only_public_key().0.serialize();
        for escrows in [vec![base], vec![base, escrow(1), escrow(2)]] {
            let release = KeyRelease::seal(&key, &e, &CONTEXT, &escrows).unwrap();
            release.verify(&commitment, &CONTEXT).unwrap();
        }
        let release = KeyRelease::seal(&key, &e, &CONTEXT, &[base, escrow(1)]).unwrap();
        assert_eq!(release.open(&commitment, &secret(1).secret_bytes()).unwrap(), key.serialize());
    }

    #[test]
    fn the_identity_key_is_read_too() {
        let e = secret(201);
        let commitment = KeyCommitment { ephemeral: e.public_key(SECP256K1), commitment: mul(base_point(), &e).unwrap() };
        let mut keys: Vec<_> = (1..=3).map(|i| (escrow(i), mul(&lift(&escrow(i)).unwrap(), &e).unwrap())).collect();
        keys.sort_unstable_by_key(|(escrow, _)| *escrow);
        let (statement, base, _) = commitment.statement(&CONTEXT, &keys).unwrap();
        let nonce = secret(203);
        let points = [nonce.public_key(SECP256K1).serialize(), mul(&base, &nonce).unwrap().serialize()];
        let c = scalar(DOMAIN_CHALLENGE, &[&statement, &points[0], &points[1]]).unwrap();
        let release = KeyRelease { keys, proof: join_proof(&c, &respond(&nonce, &c, &e).unwrap()) };
        release.verify(&commitment, &CONTEXT).unwrap();
        let release = KeyRelease::parse(&release.serialize()).unwrap();
        for i in 1..=3 {
            assert_eq!(release.open(&commitment, &secret(i).secret_bytes()).unwrap(), [0; 33]);
        }
    }

    #[test]
    fn peeking_agrees_with_parsing() {
        let (_, _, _, release) = setup(3);
        let bytes = release.serialize();
        assert!(KeyRelease::peek_escrows(&bytes).unwrap().eq(release.escrows().copied()));
        assert!(KeyRelease::peek_escrows(&bytes[..bytes.len() - 1]).is_none());
        for n in [0u8, 2, 129] {
            let mut bad = bytes.clone();
            bad[0] = n;
            assert!(KeyRelease::peek_escrows(&bad).is_none() && KeyRelease::parse(&bad).is_err());
        }
        assert!(KeyRelease::peek_escrows(&[]).is_none());
    }

    #[test]
    fn the_owner_proof_is_bound_to_its_context() {
        let (_, e, commitment, _) = setup(1);
        let proof = commitment.prove_owner(&e, b"tx a").unwrap();
        commitment.verify_owner(b"tx a", &proof).unwrap();
        assert!(commitment.verify_owner(b"tx b", &proof).is_err());
        assert!(commitment.verify_owner(b"tx a", &commitment.prove_owner(&secret(9), b"tx a").unwrap()).is_err());
    }

    #[test]
    fn parsing_is_strict() {
        let bytes = setup(3).3.serialize();
        assert!(KeyRelease::parse(&[]).is_err());
        assert!(KeyRelease::parse(&bytes[..bytes.len() - 1]).is_err());
        assert!(KeyRelease::parse(&[&bytes[..], &[0]].concat()).is_err());
        let mut swapped = bytes.clone();
        swapped[1..1 + 2 * RELEASED_KEY_LEN].rotate_left(RELEASED_KEY_LEN);
        assert!(KeyRelease::parse(&swapped).is_err());
        let mut bad_point = bytes;
        bad_point[1 + 32] = 5;
        assert!(KeyRelease::parse(&bad_point).is_err());
    }

    #[test]
    #[ignore]
    fn verification_time() {
        for n in [3u8, 128] {
            let (_, _, commitment, release) = setup(n);
            let t = std::time::Instant::now();
            (0..100).for_each(|_| release.verify(&commitment, &CONTEXT).unwrap());
            println!("{n} keys: {:?}", t.elapsed() / 100);
        }
    }
}
