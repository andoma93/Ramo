//! Exercise two independent grants without opening a socket.
use ramo_core::{
    BlockId, DeviceId, EndReason, Error, Peer, RequestId, Route,
    Side::{A, B},
    SimulatedLink, Status, Terms, Usage,
};
use std::time::Duration;

fn main() -> Result<(), Error> {
    let a = Peer::new(DeviceId(1), 1024);
    let b = Peer::new(DeviceId(2), 4096);
    let mut link = SimulatedLink::new(a, b, Route::Wifi)?;
    println!("Ramo | Two simulated peers | No network traffic");

    // Numeric IDs are local to each direction. Both peers can lend at once.
    let ab = link.from(A)?.request(RequestId(1), Terms::new(8192))?;
    let ba = link.from(B)?.request(RequestId(1), Terms::new(1024))?;
    let offer = Terms::new(4096);
    assert_eq!(
        link.owner(B).approve(ab.key, offer)?,
        Status::Offered(offer)
    );
    assert_eq!(link.peer(B).usage(), Usage::default());
    link.from(A)?.accept(ab.key)?;
    link.owner(A).approve(ba.key, ba.requested)?;
    println!("A accepts 4 KiB of the 8 KiB requested from B.");
    println!("B also borrows 1 KiB from A.");

    let block = BlockId(1);
    let input: Vec<u8> = (0..4096).map(|i| (i * 17 + 3) as u8).collect();
    let mut remote = link.from(A)?;
    remote.allocate(ab.key, block, input.len())?;
    remote.write(ab.key, block, 0, &input)?;
    let mut output = vec![0; input.len()];
    remote.read(ab.key, block, 0, &mut output)?;
    assert_eq!(input, output);
    println!("A verified every byte of the 4 KiB stored on B.");

    let mut reverse = link.from(B)?;
    reverse.allocate(ba.key, block, 1024)?;
    reverse.write(ba.key, block, 0, b"still here")?;

    link.disconnect();
    link.owner(B).revoke(ab.key)?;
    assert_eq!(link.peer(B).usage(), Usage::default());
    link.advance(Duration::from_secs(3))?;
    link.reconnect(Route::Ethernet);

    assert_eq!(
        link.from(A)?.read(ab.key, block, 0, &mut output),
        Err(Error::Ended(EndReason::Revoked))
    );
    let mut check = [0; 10];
    link.from(B)?.read(ba.key, block, 0, &mut check)?;
    assert_eq!(&check, b"still here");
    println!("B revoked access while offline. After reconnecting, only B can still read.");

    link.from(B)?.close(ba.key)?;
    assert_eq!(link.peer(A).usage(), Usage::default());
    assert_eq!(link.peer(B).usage(), Usage::default());
    println!("Done. Both peers have zero reserved and allocated bytes.");
    Ok(())
}
