pub use crate::cli::KaspaCli;

/// Minimum fee enforced by the Keryx mempool now. Used as the default priority fee for all CLI
/// send/transfer/estimate commands.
pub fn minimum_fee_sompi(ctx: &KaspaCli) -> Result<i64> {
    let params = keryx_consensus_core::config::params::Params::from(ctx.wallet().network_id()?);
    Ok(keryx_wallet_core::tx::mass::minimum_flat_fee(&params, ctx.wallet().current_daa_score()) as i64)
}
pub use crate::error::Error;
pub use crate::extensions::*;
pub(crate) use crate::helpers;
pub use crate::notifier::Notification;
pub use crate::result::Result;
pub use crate::utils::*;
pub use async_trait::async_trait;
pub use cfg_if::cfg_if;
pub use futures::stream::{Stream, StreamExt, TryStreamExt};
pub use futures::{future::FutureExt, select};
pub use keryx_consensus_core::network::{NetworkId, NetworkType};
pub use keryx_utils::hex::*;
pub use keryx_wallet_core::compat::*;
pub use keryx_wallet_core::prelude::*;
pub use keryx_wallet_core::settings::{DefaultSettings, SettingsStore, WalletSettings};
pub use keryx_wrpc_client::prelude::*;
pub use pad::PadStr;
pub use regex::Regex;
pub use separator::Separatable;
pub use serde::{Deserialize, Serialize};
pub use serde_json::{Value, to_value};
pub use std::collections::HashMap;
pub use std::collections::VecDeque;
pub use std::ops::Deref;
pub use std::sync::atomic::{AtomicBool, Ordering};
pub use std::sync::{Arc, Mutex};
pub use workflow_core::prelude::*;
pub use workflow_core::runtime as application_runtime;
pub use workflow_log::*;
pub use workflow_terminal::prelude::*;
