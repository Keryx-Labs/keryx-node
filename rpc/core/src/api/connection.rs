//!
//! Generic connection trait representing a connection to a client (where available).
//!

use std::{net::IpAddr, sync::Arc};

pub trait RpcConnection: Send + Sync {
    fn id(&self) -> u64;

    /// The client address, where the transport knows it.
    fn peer_ip(&self) -> Option<IpAddr> {
        None
    }
}

pub type DynRpcConnection = Arc<dyn RpcConnection>;
