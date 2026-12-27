use crate::{
    store::Store, BlockId, DeviceId, EndReason, Error, Lease, Request, RequestId, RequestKey,
    Status, Terms, Usage, DISCONNECT_GRACE, REVIEW_TIMEOUT,
};
use std::time::Duration;

/// One device's local policy and incoming lease. The opposite direction
/// lives entirely on the other peer. A zero capacity disables lending.
pub struct Peer {
    id: DeviceId,
    capacity: usize,
    latest: Option<Session>,
}

// Retain the last decision for duplicate requests. A terminal session
// contains no store, so there is no separate cleanup path to forget.
struct Session {
    key: RequestKey,
    requested: Terms,
    review_deadline: Duration,
    phase: Phase,
}

enum Phase {
    Pending,
    Offered(Terms),
    Active(Lease, Store),
    Ended(EndReason),
}

impl Session {
    fn snapshot(&self) -> Request {
        let status = match self.phase {
            Phase::Pending => Status::Pending,
            Phase::Offered(terms) => Status::Offered(terms),
            Phase::Active(lease, _) => Status::Active(lease),
            Phase::Ended(reason) => Status::Ended(reason),
        };
        Request {
            key: self.key,
            requested: self.requested,
            review_deadline: self.review_deadline,
            status,
        }
    }

    fn activate(&mut self, now: Duration, terms: Terms) -> Result<Lease, Error> {
        let expires_at = now
            .checked_add(terms.duration)
            .ok_or(Error::ClockOverflow)?;
        let lease = Lease {
            key: self.key,
            terms,
            expires_at,
        };
        self.phase = Phase::Active(lease, Store::new(terms.bytes));
        Ok(lease)
    }

    fn end(&mut self, reason: EndReason) {
        if !matches!(self.phase, Phase::Ended(_)) {
            self.phase = Phase::Ended(reason);
        }
    }

    fn store(&mut self) -> Result<&mut Store, Error> {
        match &mut self.phase {
            Phase::Active(_, store) => Ok(store),
            Phase::Ended(reason) => Err(Error::Ended(*reason)),
            _ => Err(Error::NotActive),
        }
    }
}

impl Peer {
    pub fn new(id: DeviceId, capacity: usize) -> Self {
        Self {
            id,
            capacity,
            latest: None,
        }
    }

    pub fn id(&self) -> DeviceId {
        self.id
    }

    pub fn latest(&self) -> Option<Request> {
        self.latest.as_ref().map(Session::snapshot)
    }

    pub fn usage(&self) -> Usage {
        match self.latest.as_ref().map(|session| &session.phase) {
            Some(Phase::Active(lease, store)) => Usage {
                reserved: lease.terms.bytes,
                allocated: store.allocated(),
                blocks: store.block_count(),
            },
            _ => Usage::default(),
        }
    }

    fn lookup(&mut self, key: RequestKey) -> Result<&mut Session, Error> {
        if key.provider != self.id {
            return Err(Error::WrongPeer);
        }
        let session = self.latest.as_mut().ok_or(Error::UnknownRequest)?;
        if session.key.requester != key.requester {
            return Err(Error::WrongPeer);
        }
        match key.id.cmp(&session.key.id) {
            std::cmp::Ordering::Less => Err(Error::StaleId),
            std::cmp::Ordering::Greater => Err(Error::UnknownRequest),
            std::cmp::Ordering::Equal => Ok(session),
        }
    }

    fn receive(&mut self, key: RequestKey, terms: Terms, now: Duration) -> Result<Request, Error> {
        if self.capacity == 0 {
            return Err(Error::SharingDisabled);
        }
        if key.id.0 == 0 {
            return Err(Error::InvalidId);
        }
        terms.validate()?;
        if let Some(last) = &self.latest {
            if key == last.key {
                if terms != last.requested {
                    return Err(Error::DuplicateConflict);
                }
                return Ok(last.snapshot());
            }
            if key.id < last.key.id {
                return Err(Error::StaleId);
            }
            if !matches!(last.phase, Phase::Ended(_)) {
                return Err(Error::Busy);
            }
        }
        let review_deadline = now
            .checked_add(REVIEW_TIMEOUT)
            .ok_or(Error::ClockOverflow)?;
        let session = Session {
            key,
            requested: terms,
            review_deadline,
            phase: Phase::Pending,
        };
        let request = session.snapshot();
        self.latest = Some(session);
        Ok(request)
    }

    pub(crate) fn disconnected(&mut self) {
        if let Some(session) = &mut self.latest {
            // A pending prompt or counteroffer cannot survive link loss.
            if !matches!(session.phase, Phase::Active(..)) {
                session.end(EndReason::Disconnected);
            }
        }
    }

    pub(crate) fn tick(&mut self, now: Duration, lost_at: Option<Duration>) {
        let Some(session) = &mut self.latest else {
            return;
        };
        match session.phase {
            Phase::Active(lease, _) => {
                // A large clock jump must produce the same reason as small steps.
                let cutoff = lost_at.and_then(|t| t.checked_add(DISCONNECT_GRACE));
                if cutoff.is_some_and(|t| t <= now && t < lease.expires_at) {
                    session.end(EndReason::Disconnected);
                } else if lease.expires_at <= now {
                    session.end(EndReason::Expired);
                }
            }
            Phase::Pending | Phase::Offered(_) if session.review_deadline <= now => {
                session.end(EndReason::RequestExpired);
            }
            _ => {}
        }
    }
}

/// Controls available only on the provider's own device.
pub struct Owner<'a> {
    pub(crate) peer: &'a mut Peer,
    pub(crate) now: Duration,
}

impl Owner<'_> {
    /// A reduced offer remains unreserved until the requester accepts it.
    pub fn approve(&mut self, key: RequestKey, terms: Terms) -> Result<Status, Error> {
        let capacity = self.peer.capacity;
        let session = self.peer.lookup(key)?;
        match session.phase {
            Phase::Pending => {}
            Phase::Ended(reason) => return Err(Error::Ended(reason)),
            _ => return Err(Error::NotPending),
        }
        terms.validate()?;
        if terms.bytes > session.requested.bytes || terms.duration > session.requested.duration {
            return Err(Error::InvalidOffer);
        }
        if terms.bytes > capacity {
            return Err(Error::QuotaExceeded);
        }
        if terms == session.requested {
            return session.activate(self.now, terms).map(Status::Active);
        }
        session.phase = Phase::Offered(terms);
        Ok(Status::Offered(terms))
    }

    pub fn decline(&mut self, key: RequestKey) -> Result<(), Error> {
        let session = self.peer.lookup(key)?;
        match session.phase {
            Phase::Pending => session.end(EndReason::Declined),
            Phase::Ended(reason) => return Err(Error::Ended(reason)),
            _ => return Err(Error::NotPending),
        }
        Ok(())
    }

    /// Also available when the transport is disconnected.
    pub fn revoke(&mut self, key: RequestKey) -> Result<(), Error> {
        self.peer.lookup(key)?.end(EndReason::Revoked);
        Ok(())
    }
}

/// Requester view of a direct link. The transport supplies the sender
/// identity. The caller cannot approve a request through this interface.
pub struct Remote<'a> {
    pub(crate) sender: DeviceId,
    pub(crate) provider: &'a mut Peer,
    pub(crate) now: Duration,
}

impl Remote<'_> {
    fn lookup(&mut self, key: RequestKey) -> Result<&mut Session, Error> {
        if key.requester != self.sender {
            return Err(Error::WrongPeer);
        }
        self.provider.lookup(key)
    }

    /// Retrying an identical request returns its current state, including
    /// terminal decisions. A retry never changes either deadline.
    pub fn request(&mut self, id: RequestId, terms: Terms) -> Result<Request, Error> {
        let key = RequestKey {
            requester: self.sender,
            provider: self.provider.id,
            id,
        };
        self.provider.receive(key, terms, self.now)
    }

    pub fn status(&mut self, key: RequestKey) -> Result<Status, Error> {
        Ok(self.lookup(key)?.snapshot().status)
    }

    /// Accept the single immutable counteroffer for this request.
    pub fn accept(&mut self, key: RequestKey) -> Result<Lease, Error> {
        let now = self.now;
        let session = self.lookup(key)?;
        match session.phase {
            Phase::Offered(terms) => session.activate(now, terms),
            Phase::Ended(reason) => Err(Error::Ended(reason)),
            _ => Err(Error::NotOffered),
        }
    }

    pub fn allocate(&mut self, key: RequestKey, id: BlockId, bytes: usize) -> Result<(), Error> {
        self.lookup(key)?.store()?.allocate(id, bytes)
    }

    pub fn write(
        &mut self,
        key: RequestKey,
        id: BlockId,
        offset: usize,
        data: &[u8],
    ) -> Result<(), Error> {
        self.lookup(key)?.store()?.write(id, offset, data)
    }

    pub fn read(
        &mut self,
        key: RequestKey,
        id: BlockId,
        offset: usize,
        out: &mut [u8],
    ) -> Result<(), Error> {
        self.lookup(key)?.store()?.read(id, offset, out)
    }

    pub fn release(&mut self, key: RequestKey, id: BlockId) -> Result<(), Error> {
        self.lookup(key)?.store()?.release(id)
    }

    /// Cancel a pending request, refuse a counteroffer, or close a lease.
    pub fn close(&mut self, key: RequestKey) -> Result<(), Error> {
        self.lookup(key)?.end(EndReason::Closed);
        Ok(())
    }
}
