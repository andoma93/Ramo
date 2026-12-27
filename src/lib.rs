//! Peer-owned memory leases with a deterministic, in-process transport.
//!
//! Each peer owns its incoming request and memory store. The link models
//! connectivity and passes the sender's identity to the receiving peer.
//! It provides no network authentication and never opens a socket.
#![forbid(unsafe_code)]

mod peer;
mod simulation;
mod store;

pub use peer::{Owner, Peer, Remote};
pub use simulation::{Route, Side, SimulatedLink};
use std::time::Duration;

/// Includes time spent considering a reduced offer.
pub const REVIEW_TIMEOUT: Duration = Duration::from_secs(60);
pub const DISCONNECT_GRACE: Duration = Duration::from_secs(15);
pub const DEFAULT_DURATION: Duration = Duration::from_secs(600);

/// An opaque, nonzero label for a simulated device.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeviceId(pub u64);

/// Positive, monotonically increasing within one direction of a link.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct RequestId(pub u64);

/// Positive, monotonically increasing within a lease.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct BlockId(pub u64);

/// Identifies a request and its eventual lease. Knowing the key alone
/// does not confer access. The transport must also identify the requester.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RequestKey {
    pub requester: DeviceId,
    pub provider: DeviceId,
    pub id: RequestId,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Terms {
    pub bytes: usize,
    pub duration: Duration,
}

impl Terms {
    pub fn new(bytes: usize) -> Self {
        Self {
            bytes,
            duration: DEFAULT_DURATION,
        }
    }

    fn validate(self) -> Result<(), Error> {
        if self.bytes == 0 {
            return Err(Error::InvalidSize);
        }
        if self.duration.is_zero() {
            return Err(Error::InvalidDuration);
        }
        Ok(())
    }
}

/// Times are elapsed simulator time, never wall-clock timestamps.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Request {
    pub key: RequestKey,
    pub requested: Terms,
    pub review_deadline: Duration,
    pub status: Status,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Status {
    Pending,
    Offered(Terms),
    Active(Lease),
    Ended(EndReason),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Lease {
    pub key: RequestKey,
    pub terms: Terms,
    pub expires_at: Duration,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EndReason {
    Declined,
    Closed,
    Revoked,
    RequestExpired,
    Expired,
    Disconnected,
}

/// Payload accounting in bytes. Allocator overhead and resident memory
/// are outside the scope of this simulator.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Usage {
    pub reserved: usize,
    pub allocated: usize,
    pub blocks: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    InvalidId,
    InvalidSize,
    InvalidDuration,
    InvalidOffer,
    ClockOverflow,
    SameDevice,
    WrongPeer,
    SharingDisabled,
    Disconnected,
    Busy,
    UnknownRequest,
    DuplicateConflict,
    StaleId,
    NotPending,
    NotOffered,
    NotActive,
    Ended(EndReason),
    QuotaExceeded,
    TooManyBlocks,
    OutOfBounds,
    UnknownBlock,
    AllocationFailed,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}
