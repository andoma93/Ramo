use ramo_core::*;
use std::time::Duration;
use Side::{A, B};

fn pair() -> SimulatedLink {
    SimulatedLink::new(
        Peer::new(DeviceId(1), 1024),
        Peer::new(DeviceId(2), 1024),
        Route::Wifi,
    )
    .unwrap()
}

fn terms(bytes: usize) -> Terms {
    Terms {
        bytes,
        duration: Duration::from_secs(30),
    }
}

fn grant(link: &mut SimulatedLink, bytes: usize) -> Lease {
    let limits = terms(bytes);
    let req = link.from(A).unwrap().request(RequestId(1), limits).unwrap();
    let Status::Active(lease) = link.owner(B).approve(req.key, limits).unwrap() else {
        panic!("Full approval must activate the lease");
    };
    assert_eq!(lease.key, req.key);
    assert_eq!(lease.terms, limits);
    lease
}

fn assert_usage(link: &SimulatedLink, side: Side, reserved: usize, allocated: usize) {
    let usage = link.peer(side).usage();
    assert_eq!(usage.reserved, reserved);
    assert_eq!(usage.allocated, allocated);
}

#[test]
fn reciprocal_grants_keep_data_and_revocation_independent() {
    let mut link = pair();
    // Both requests are outstanding. Each direction reuses the same numeric IDs.
    let ab = link
        .from(A)
        .unwrap()
        .request(RequestId(1), terms(32))
        .unwrap();
    let ba = link
        .from(B)
        .unwrap()
        .request(RequestId(1), terms(64))
        .unwrap();
    assert!(matches!(
        link.owner(B).approve(ab.key, terms(32)),
        Ok(Status::Active(_))
    ));
    assert!(matches!(
        link.owner(A).approve(ba.key, terms(64)),
        Ok(Status::Active(_))
    ));
    let id = BlockId(1);
    for (side, key, size, data) in [(A, ab.key, 16, *b"east"), (B, ba.key, 48, *b"west")] {
        let mut remote = link.from(side).unwrap();
        remote.allocate(key, id, size).unwrap();
        remote.write(key, id, 0, &data).unwrap();
    }
    assert_usage(&link, A, 64, 48);
    assert_usage(&link, B, 32, 16);
    let mut out = [0; 4];
    link.from(A).unwrap().read(ab.key, id, 0, &mut out).unwrap();
    assert_eq!(&out, b"east");

    link.owner(B).revoke(ab.key).unwrap();
    assert_usage(&link, B, 0, 0);
    assert_usage(&link, A, 64, 48);
    assert_eq!(
        link.from(A).unwrap().read(ab.key, id, 0, &mut out),
        Err(Error::Ended(EndReason::Revoked))
    );
    let mut reverse = link.from(B).unwrap();
    reverse.read(ba.key, id, 0, &mut out).unwrap();
    assert_eq!(&out, b"west");
    reverse.write(ba.key, id, 0, b"live").unwrap();
    reverse.read(ba.key, id, 0, &mut out).unwrap();
    assert_eq!(&out, b"live");
}

#[test]
fn reconnect_before_grace_preserves_bytes_and_original_deadline() {
    let mut link = pair();
    let key = grant(&mut link, 32).key;
    let id = BlockId(1);
    let mut remote = link.from(A).unwrap();
    remote.allocate(key, id, 16).unwrap();
    remote.write(key, id, 12, b"tail").unwrap();

    link.disconnect();
    assert!(matches!(link.from(A), Err(Error::Disconnected)));
    assert!(matches!(link.from(B), Err(Error::Disconnected)));
    link.advance(Duration::from_secs(14)).unwrap();
    assert_usage(&link, B, 32, 16);
    link.reconnect(Route::Ethernet);
    link.advance(Duration::from_secs(15)).unwrap();
    let mut out = [0; 4];
    link.from(A).unwrap().read(key, id, 12, &mut out).unwrap();
    assert_eq!(&out, b"tail");

    link.advance(Duration::from_secs(1)).unwrap();
    assert_usage(&link, B, 0, 0);
    assert_eq!(
        link.from(A).unwrap().read(key, id, 12, &mut out),
        Err(Error::Ended(EndReason::Expired))
    );
}

#[test]
fn disconnect_reclaims_memory_at_grace_deadline_before_reconnection() {
    let mut link = pair();
    let key = grant(&mut link, 32).key;
    let id = BlockId(1);
    link.from(A).unwrap().allocate(key, id, 16).unwrap();
    link.disconnect();
    link.advance(Duration::from_secs(15)).unwrap();
    assert_usage(&link, B, 0, 0);
    assert!(matches!(link.from(A), Err(Error::Disconnected)));
    link.reconnect(Route::Ethernet);
    assert_eq!(
        link.from(A).unwrap().read(key, id, 0, &mut [0]),
        Err(Error::Ended(EndReason::Disconnected))
    );
}

#[test]
fn reduced_offer_requires_acceptance_and_enforces_both_new_limits() {
    let mut link = pair();
    let req = link
        .from(A)
        .unwrap()
        .request(RequestId(1), terms(64))
        .unwrap();
    let offer = Terms {
        bytes: 24,
        duration: Duration::from_secs(10),
    };
    assert_eq!(
        link.owner(B).approve(req.key, offer).unwrap(),
        Status::Offered(offer)
    );
    let id = BlockId(1);
    assert_eq!(
        link.from(A).unwrap().allocate(req.key, id, 24),
        Err(Error::NotActive)
    );
    let lease = link.from(A).unwrap().accept(req.key).unwrap();
    assert_eq!(lease.key, req.key);
    assert_eq!(lease.terms, offer);
    let mut remote = link.from(A).unwrap();
    remote.allocate(lease.key, id, 24).unwrap();
    assert_eq!(
        remote.allocate(lease.key, BlockId(2), 1),
        Err(Error::QuotaExceeded)
    );
    assert_usage(&link, B, 24, 24);
    link.advance(offer.duration).unwrap();
    assert_eq!(
        link.from(A).unwrap().read(lease.key, id, 0, &mut [0]),
        Err(Error::Ended(EndReason::Expired))
    );
    assert_usage(&link, B, 0, 0);
}

#[test]
fn deterministic_transfer_round_trips_across_different_chunk_boundaries() {
    let mut link = pair();
    let source: Vec<u8> = (0..997_u32).map(|i| (i * 37 + i / 13) as u8).collect();
    let key = grant(&mut link, source.len()).key;
    let id = BlockId(1);
    let mut remote = link.from(A).unwrap();
    remote.allocate(key, id, source.len()).unwrap();
    for (i, chunk) in source.chunks(251).enumerate() {
        remote.write(key, id, i * 251, chunk).unwrap();
    }
    let mut received = vec![0; source.len()];
    for (i, chunk) in received.chunks_mut(199).enumerate() {
        remote.read(key, id, i * 199, chunk).unwrap();
    }
    assert_eq!(received, source);
    assert_usage(&link, B, source.len(), source.len());
}
