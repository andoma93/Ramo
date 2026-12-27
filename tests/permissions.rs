use ramo_core::*;
use std::time::Duration;
use Side::{A, B};

fn pair() -> SimulatedLink {
    SimulatedLink::new(
        Peer::new(DeviceId(1), 32),
        Peer::new(DeviceId(2), 32),
        Route::Ethernet,
    )
    .unwrap()
}

fn ask(link: &mut SimulatedLink, n: u64) -> Request {
    link.from(A)
        .unwrap()
        .request(RequestId(n), Terms::new(32))
        .unwrap()
}

fn assert_blocked(link: &mut SimulatedLink, key: RequestKey, error: Error) {
    let before = link.peer(B).usage();
    let mut remote = link.from(A).unwrap();
    let mut output = [77; 2];
    let id = BlockId(1);
    assert_eq!(remote.allocate(key, id, 2), Err(error));
    assert_eq!(remote.read(key, id, 0, &mut output), Err(error));
    assert_eq!(remote.write(key, id, 0, &[1, 2]), Err(error));
    assert_eq!(remote.release(key, id), Err(error));
    assert_eq!(output, [77; 2]);
    assert_eq!(link.peer(B).usage(), before);
}

#[test]
fn same_device_or_missing_identity_cannot_form_a_pair() {
    for (id, err) in [(0, Error::InvalidId), (1, Error::SameDevice)] {
        let link = SimulatedLink::new(
            Peer::new(DeviceId(1), 4),
            Peer::new(DeviceId(id), 4),
            Route::Wifi,
        );
        assert_eq!(link.err(), Some(err));
    }
}

#[test]
fn borrowing_does_not_increase_a_peers_lending_limit() {
    let mut link = SimulatedLink::new(
        Peer::new(DeviceId(1), 0),
        Peer::new(DeviceId(2), 32),
        Route::Wifi,
    )
    .unwrap();
    let req = ask(&mut link, 1);
    link.owner(B).approve(req.key, req.requested).unwrap();
    assert_eq!(
        link.from(B).unwrap().request(RequestId(1), Terms::new(1)),
        Err(Error::SharingDisabled)
    );
    assert!(link.peer(A).latest().is_none());
    assert_eq!(link.peer(A).usage(), Usage::default());
}

#[test]
fn invalid_requests_leave_no_pending_state() {
    let mut link = pair();
    let mut remote = link.from(A).unwrap();
    assert_eq!(
        remote.request(RequestId(0), Terms::new(1)),
        Err(Error::InvalidId)
    );
    assert_eq!(
        remote.request(RequestId(1), Terms::new(0)),
        Err(Error::InvalidSize)
    );
    assert_eq!(
        remote.request(
            RequestId(1),
            Terms {
                bytes: 1,
                duration: Duration::ZERO
            }
        ),
        Err(Error::InvalidDuration)
    );
    assert_eq!(link.peer(B).latest(), None);
    assert_eq!(link.peer(B).usage(), Usage::default());
}

#[test]
fn denial_is_terminal_and_a_duplicate_cannot_open_another_prompt() {
    let mut link = pair();
    let r = ask(&mut link, 1);
    assert_eq!(r.status, Status::Pending);
    assert_blocked(&mut link, r.key, Error::NotActive);
    assert_eq!(link.from(A).unwrap().accept(r.key), Err(Error::NotOffered));
    link.owner(B).decline(r.key).unwrap();
    assert_eq!(ask(&mut link, 1).status, Status::Ended(EndReason::Declined));
    assert_eq!(
        link.owner(B).approve(r.key, r.requested),
        Err(Error::Ended(EndReason::Declined))
    );
    assert_blocked(&mut link, r.key, Error::Ended(EndReason::Declined));
    assert_eq!(link.peer(B).usage(), Usage::default());
    let next = ask(&mut link, 2);
    assert_eq!(next.status, Status::Pending);
    assert_eq!(link.owner(B).revoke(r.key), Err(Error::StaleId));
    assert_eq!(link.peer(B).latest(), Some(next));
}

#[test]
fn existing_decision_is_returned_without_changing_deadlines_or_data() {
    let mut link = pair();
    let r = ask(&mut link, 7);
    link.advance(Duration::from_secs(3)).unwrap();
    assert_eq!(ask(&mut link, 7), r);
    let mut remote = link.from(A).unwrap();
    assert_eq!(
        remote.request(RequestId(7), Terms::new(31)),
        Err(Error::DuplicateConflict)
    );
    assert_eq!(
        remote.request(RequestId(6), r.requested),
        Err(Error::StaleId)
    );
    assert_eq!(remote.request(RequestId(8), r.requested), Err(Error::Busy));
    let granted = link.owner(B).approve(r.key, r.requested).unwrap();
    assert_eq!(
        link.peer(B).usage(),
        Usage {
            reserved: 32,
            allocated: 0,
            blocks: 0
        }
    );
    let mut remote = link.from(A).unwrap();
    remote.allocate(r.key, BlockId(1), 32).unwrap();
    remote.write(r.key, BlockId(1), 0, b"ok").unwrap();
    link.advance(DEFAULT_DURATION - Duration::from_nanos(1))
        .unwrap();
    assert_eq!(ask(&mut link, 7).status, granted);
    assert_eq!(
        link.owner(B).approve(r.key, r.requested),
        Err(Error::NotPending)
    );
    let mut remote = link.from(A).unwrap();
    assert_eq!(remote.request(RequestId(8), r.requested), Err(Error::Busy));
    remote.allocate(r.key, BlockId(1), 32).unwrap();
    let mut out = [0; 2];
    remote.read(r.key, BlockId(1), 0, &mut out).unwrap();
    assert_eq!(&out, b"ok");
    link.advance(Duration::from_nanos(1)).unwrap();
    assert_eq!(link.peer(B).usage(), Usage::default());
    assert_blocked(&mut link, r.key, Error::Ended(EndReason::Expired));
}

#[test]
fn pending_and_reduced_requests_share_the_original_review_deadline() {
    for offer in [false, true] {
        let mut link = pair();
        let r = ask(&mut link, 1);
        link.advance(REVIEW_TIMEOUT - Duration::from_secs(1))
            .unwrap();
        if offer {
            let lower = Terms::new(8);
            link.owner(B).approve(r.key, lower).unwrap();
            assert_eq!(ask(&mut link, 1).status, Status::Offered(lower));
            assert_eq!(
                link.owner(B).approve(r.key, Terms::new(9)),
                Err(Error::NotPending)
            );
        }
        assert_blocked(&mut link, r.key, Error::NotActive);
        link.advance(Duration::from_secs(1)).unwrap();
        let err = Error::Ended(EndReason::RequestExpired);
        assert_eq!(link.owner(B).approve(r.key, r.requested), Err(err));
        assert_eq!(link.from(A).unwrap().accept(r.key), Err(err));
        assert_blocked(&mut link, r.key, err);
    }
}

#[test]
fn terms_cannot_exceed_either_the_request_or_local_capacity() {
    let mut link = pair();
    let r = link
        .from(A)
        .unwrap()
        .request(RequestId(1), Terms::new(40))
        .unwrap();
    for (terms, err) in [
        (r.requested, Error::QuotaExceeded),
        (Terms::new(41), Error::InvalidOffer),
        (Terms::new(0), Error::InvalidSize),
        (
            Terms {
                bytes: 4,
                duration: DEFAULT_DURATION + Duration::from_secs(1),
            },
            Error::InvalidOffer,
        ),
        (
            Terms {
                bytes: 4,
                duration: Duration::ZERO,
            },
            Error::InvalidDuration,
        ),
    ] {
        assert_eq!(link.owner(B).approve(r.key, terms), Err(err));
        assert_eq!(link.peer(B).latest(), Some(r));
        assert_eq!(link.peer(B).usage(), Usage::default());
    }
    link.owner(B).approve(r.key, Terms::new(32)).unwrap();
    assert_eq!(link.peer(B).usage(), Usage::default());
    link.from(A).unwrap().close(r.key).unwrap();
    assert_eq!(
        link.from(A).unwrap().accept(r.key),
        Err(Error::Ended(EndReason::Closed))
    );
}

#[test]
fn an_old_request_cannot_read_or_revoke_a_reused_block_number() {
    let mut link = pair();
    let old = ask(&mut link, 1);
    link.owner(B).approve(old.key, old.requested).unwrap();
    let mut remote = link.from(A).unwrap();
    remote.allocate(old.key, BlockId(1), 2).unwrap();
    remote.write(old.key, BlockId(1), 0, &[1, 2]).unwrap();
    remote.release(old.key, BlockId(1)).unwrap();
    assert_eq!(remote.allocate(old.key, BlockId(1), 2), Err(Error::StaleId));
    remote.close(old.key).unwrap();
    remote.close(old.key).unwrap();
    assert_eq!(link.peer(B).usage(), Usage::default());
    let new = ask(&mut link, 2);
    link.owner(B).approve(new.key, new.requested).unwrap();
    link.from(A)
        .unwrap()
        .allocate(new.key, BlockId(1), 2)
        .unwrap();
    assert_blocked(&mut link, old.key, Error::StaleId);
    assert_eq!(link.owner(B).revoke(old.key), Err(Error::StaleId));
    let mut out = [8; 2];
    link.from(A)
        .unwrap()
        .read(new.key, BlockId(1), 0, &mut out)
        .unwrap();
    assert_eq!(out, [0; 2]);
}

#[test]
fn endpoint_and_request_key_must_match_on_every_operation() {
    let mut link = pair();
    let r = ask(&mut link, 1);
    assert_eq!(
        link.owner(A).approve(r.key, r.requested),
        Err(Error::WrongPeer)
    );
    link.owner(B).approve(r.key, r.requested).unwrap();
    assert_eq!(link.from(B).unwrap().close(r.key), Err(Error::WrongPeer));
    assert_blocked(
        &mut link,
        RequestKey {
            provider: DeviceId(3),
            ..r.key
        },
        Error::WrongPeer,
    );
    assert_blocked(
        &mut link,
        RequestKey {
            requester: DeviceId(3),
            ..r.key
        },
        Error::WrongPeer,
    );
    assert_blocked(
        &mut link,
        RequestKey {
            id: RequestId(2),
            ..r.key
        },
        Error::UnknownRequest,
    );
    assert_eq!(link.peer(B).usage().reserved, 32);
}

#[test]
fn local_revocation_works_during_an_outage() {
    let mut link = pair();
    let r = ask(&mut link, 1);
    link.owner(B).approve(r.key, r.requested).unwrap();
    link.from(A)
        .unwrap()
        .allocate(r.key, BlockId(1), 8)
        .unwrap();
    link.disconnect();
    assert_eq!(link.route(), None);
    link.owner(B).revoke(r.key).unwrap();
    link.owner(B).revoke(r.key).unwrap();
    assert_eq!(link.peer(B).usage(), Usage::default());
    link.advance(DISCONNECT_GRACE).unwrap();
    link.reconnect(Route::Thunderbolt);
    assert_eq!(link.route(), Some(Route::Thunderbolt));
    assert_blocked(&mut link, r.key, Error::Ended(EndReason::Revoked));
}

#[test]
fn disconnect_cancels_unapproved_requests_and_does_not_renew_grace() {
    let mut link = pair();
    let pending = ask(&mut link, 1);
    link.disconnect();
    link.reconnect(Route::Wifi);
    assert_eq!(
        link.owner(B).approve(pending.key, pending.requested),
        Err(Error::Ended(EndReason::Disconnected))
    );
    let next = ask(&mut link, 2);
    link.owner(B).approve(next.key, next.requested).unwrap();
    link.disconnect();
    link.advance(Duration::from_secs(14)).unwrap();
    link.disconnect();
    link.advance(Duration::from_secs(1)).unwrap();
    assert_eq!(link.peer(B).usage(), Usage::default());
}

#[test]
fn large_time_steps_choose_the_first_terminal_event() {
    for (seconds, reason) in [
        (14, EndReason::Expired),
        (15, EndReason::Expired),
        (16, EndReason::Disconnected),
    ] {
        let mut link = pair();
        let r = ask(&mut link, 1);
        let terms = Terms {
            bytes: 1,
            duration: Duration::from_secs(seconds),
        };
        link.owner(B).approve(r.key, terms).unwrap();
        link.from(A).unwrap().accept(r.key).unwrap();
        link.disconnect();
        link.advance(Duration::from_secs(100)).unwrap();
        assert_eq!(link.peer(B).latest().unwrap().status, Status::Ended(reason));
        assert_eq!(link.peer(B).usage(), Usage::default());
    }
}

#[test]
fn clock_and_deadline_overflow_never_wrap_or_activate_a_lease() {
    let mut link = pair();
    link.advance(Duration::from_secs(1)).unwrap();
    let terms = Terms {
        bytes: 1,
        duration: Duration::MAX,
    };
    let r = link.from(A).unwrap().request(RequestId(1), terms).unwrap();
    assert_eq!(
        link.owner(B).approve(r.key, terms),
        Err(Error::ClockOverflow)
    );
    assert_eq!(link.peer(B).usage(), Usage::default());
    assert_eq!(link.advance(Duration::MAX), Err(Error::ClockOverflow));
    assert_eq!(link.elapsed(), Duration::from_secs(1));
    link.advance(Duration::MAX - link.elapsed()).unwrap();
    assert_eq!(
        link.from(A).unwrap().request(RequestId(2), Terms::new(1)),
        Err(Error::ClockOverflow)
    );
}
