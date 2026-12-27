use crate::{Error, Owner, Peer, Remote};
use std::time::Duration;

/// Simulated transport labels. They carry no latency or bandwidth assumptions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Route {
    Wifi,
    Ethernet,
    Thunderbolt,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Side {
    A,
    B,
}

/// A point-to-point test harness with two independent endpoints and one
/// manually advanced clock. There is no registry, listener, or relay.
pub struct SimulatedLink {
    a: Peer,
    b: Peer,
    route: Route,
    elapsed: Duration,
    lost_at: Option<Duration>,
}

impl SimulatedLink {
    pub fn new(a: Peer, b: Peer, route: Route) -> Result<Self, Error> {
        if a.id().0 == 0 || b.id().0 == 0 {
            return Err(Error::InvalidId);
        }
        if a.id() == b.id() {
            return Err(Error::SameDevice);
        }
        Ok(Self {
            a,
            b,
            route,
            elapsed: Duration::ZERO,
            lost_at: None,
        })
    }

    pub fn peer(&self, side: Side) -> &Peer {
        match side {
            Side::A => &self.a,
            Side::B => &self.b,
        }
    }

    pub fn owner(&mut self, side: Side) -> Owner<'_> {
        let peer = match side {
            Side::A => &mut self.a,
            Side::B => &mut self.b,
        };
        Owner {
            peer,
            now: self.elapsed,
        }
    }

    /// Bind the requester to one endpoint for the lifetime of this view.
    pub fn from(&mut self, side: Side) -> Result<Remote<'_>, Error> {
        if self.lost_at.is_some() {
            return Err(Error::Disconnected);
        }
        let (sender, provider) = match side {
            Side::A => (self.a.id(), &mut self.b),
            Side::B => (self.b.id(), &mut self.a),
        };
        Ok(Remote {
            sender,
            provider,
            now: self.elapsed,
        })
    }

    pub fn route(&self) -> Option<Route> {
        self.lost_at.is_none().then_some(self.route)
    }

    pub fn disconnect(&mut self) {
        if self.lost_at.is_none() {
            self.lost_at = Some(self.elapsed);
            self.a.disconnected();
            self.b.disconnected();
        }
    }

    /// Only the route can change. A different endpoint needs a new link.
    pub fn reconnect(&mut self, route: Route) {
        self.route = route;
        self.lost_at = None;
    }

    pub fn elapsed(&self) -> Duration {
        self.elapsed
    }

    /// The only way time passes. Each peer processes its deadlines before
    /// the next operation, even if the link is down or both peers are idle.
    pub fn advance(&mut self, by: Duration) -> Result<(), Error> {
        let now = self.elapsed.checked_add(by).ok_or(Error::ClockOverflow)?;
        self.elapsed = now;
        self.a.tick(now, self.lost_at);
        self.b.tick(now, self.lost_at);
        Ok(())
    }
}
