use super::*;
use crate::errors::{BlockProcessResult, RuleError};
use crate::model::services::reachability::ReachabilityService;
use crate::model::stores::statuses::StatusesStoreReader;
use keryx_consensus_core::BlockLevel;
use keryx_consensus_core::config::params::resolve_max_block_level;
use keryx_consensus_core::blockhash::BlockHashExtensions;
use keryx_consensus_core::blockstatus::BlockStatus::StatusInvalid;
use keryx_consensus_core::header::Header;
use keryx_core::time::unix_now;
use keryx_database::prelude::StoreResultExt;
use keryx_pow::calc_level_from_pow;

impl HeaderProcessor {
    /// Validates the header in isolation including pow check against header declared bits.
    /// Returns the block level as computed from pow state or a rule error if such was encountered
    pub(super) fn validate_header_in_isolation(&self, header: &Header) -> BlockProcessResult<BlockLevel> {
        // Sync ceiling (env KERYX_SYNC_CEILING_DAA) is enforced inside the IBD header download
        // (`sync_headers`), not here: rejecting at header-isolation level errors the relay flow and
        // disconnects the very peer we need to sync from. Relay blocks above the ceiling are left to
        // normal orphan handling, which triggers a (ceiling-capped) IBD.
        self.check_header_version(header)?;
        self.check_block_timestamp_in_isolation(header)?;
        self.check_parents_limit(header)?;
        Self::check_parents_not_origin(header)?;
        self.check_pow_and_calc_block_level(header)
    }

    pub(super) fn validate_parent_relations(&self, header: &Header) -> BlockProcessResult<()> {
        self.check_parents_exist(header)?;
        self.check_parents_incest(header)?;
        Ok(())
    }

    fn check_header_version(&self, _header: &Header) -> BlockProcessResult<()> {
        // TODO(post-toccata): Uncomment this and remove check_header_version_in_context.
        // if header.version != constants::TOCCATA_BLOCK_VERSION {
        //     return Err(RuleError::WrongBlockVersion(header.version));
        // }
        Ok(())
    }

    fn check_block_timestamp_in_isolation(&self, header: &Header) -> BlockProcessResult<()> {
        // Timestamp deviation tolerance is in seconds so we multiply by 1000 to get milliseconds (without BPS dependency)
        let max_block_time = unix_now() + self.timestamp_deviation_tolerance * 1000;
        if header.timestamp > max_block_time {
            return Err(RuleError::TimeTooFarIntoTheFuture(header.timestamp, max_block_time));
        }
        Ok(())
    }

    fn check_parents_limit(&self, header: &Header) -> BlockProcessResult<()> {
        if header.direct_parents().is_empty() {
            return Err(RuleError::NoParents);
        }

        let max_block_parents = self.max_block_parents as usize;
        if header.direct_parents().len() > max_block_parents {
            return Err(RuleError::TooManyParents(header.direct_parents().len(), max_block_parents));
        }

        Ok(())
    }

    fn check_parents_not_origin(header: &Header) -> BlockProcessResult<()> {
        if header.direct_parents().iter().any(|&parent| parent.is_origin()) {
            return Err(RuleError::OriginParent);
        }

        Ok(())
    }

    fn check_parents_exist(&self, header: &Header) -> BlockProcessResult<()> {
        let mut missing_parents = Vec::new();
        for parent in header.direct_parents() {
            match self.statuses_store.read().get(*parent).optional().unwrap() {
                None => missing_parents.push(*parent),
                Some(StatusInvalid) => {
                    return Err(RuleError::InvalidParent(*parent));
                }
                Some(_) => {}
            }
        }
        if !missing_parents.is_empty() {
            return Err(RuleError::MissingParents(missing_parents));
        }
        Ok(())
    }

    fn check_parents_incest(&self, header: &Header) -> BlockProcessResult<()> {
        let parents = header.direct_parents();
        for parent_a in parents.iter() {
            for parent_b in parents.iter() {
                if parent_a == parent_b {
                    continue;
                }

                if self.reachability_service.is_dag_ancestor_of(*parent_a, *parent_b) {
                    return Err(RuleError::InvalidParentsRelation(*parent_a, *parent_b));
                }
            }
        }

        Ok(())
    }

    fn check_pow_and_calc_block_level(&self, header: &Header) -> BlockProcessResult<BlockLevel> {
        // H3 (PoM block-level fork): the header commits to the walk's final state, so the PoW
        // value is derivable from the header alone again — re-check it against the target and
        // derive the real block level from it. Note this is NOT possession by itself (folding
        // is cheap to grind); the walk is still enforced in `check_pom_proof`, which also pins
        // `proof.final_state == header.pom_final_state`.
        if self.pom_level_activation.is_active(header.daa_score) {
            let anchor = resolve_max_block_level(self.pom_maxlevel_v4_activation, self.max_block_level, header.daa_score);
            let (block_level, passed) = keryx_pow::calc_pom_block_level_check_pow(header, anchor, self.max_block_level);
            return if passed || self.skip_proof_of_work { Ok(block_level) } else { Err(RuleError::InvalidPoW) };
        }
        // Proof-of-Model dead zone [pom_activation, pom_level_activation): the PoW is the
        // possession walk (verified in body validation against the per-tier R_T), not kHeavyHash,
        // and the header does not commit to the walk's final state yet. The node cannot recompute
        // the pow value at header time — skip the kHeavyHash check here and assign the base
        // block level. The real proof is enforced in `check_pom_proof`.
        if self.pom_activation.is_active(header.daa_score) {
            return Ok(0);
        }
        let state = keryx_pow::State::new(header);
        let (passed, pow) = state.check_pow(header.nonce);
        if passed || self.skip_proof_of_work { Ok(calc_level_from_pow(pow, self.max_block_level)) } else { Err(RuleError::InvalidPoW) }
    }
}
