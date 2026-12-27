//! Exercise the real child process through its private binary pipes.
use std::io::{Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

const BIN: &str = env!("CARGO_BIN_EXE_ramo-worker");
const CHUNK: usize = 262_144;
const ALLOCATE: u8 = 1;
const WRITE: u8 = 2;
const READ: u8 = 3;
const RELEASE: u8 = 4;
const STATUS: u8 = 5;
const CLOSE: u8 = 6;

struct Worker {
    child: Child,
    input: Option<ChildStdin>,
    output: ChildStdout,
}

impl Worker {
    fn new(quota: usize, duration: u64) -> Self {
        Self::spawn(quota, &duration.to_string())
    }

    fn spawn(quota: usize, duration: &str) -> Self {
        let mut child = Command::new(BIN)
            .arg(quota.to_string())
            .arg(duration)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        Self {
            input: child.stdin.take(),
            output: child.stdout.take().unwrap(),
            child,
        }
    }

    fn send(&mut self, data: &[u8]) {
        self.input.as_mut().unwrap().write_all(data).unwrap();
    }

    fn header(&mut self, op: u8, id: u64, offset: u64, size: u64) {
        let mut bytes = [0; 25];
        bytes[0] = op;
        bytes[1..9].copy_from_slice(&id.to_be_bytes());
        bytes[9..17].copy_from_slice(&offset.to_be_bytes());
        bytes[17..25].copy_from_slice(&size.to_be_bytes());
        self.send(&bytes);
    }

    fn reply(&mut self) -> (u8, u64) {
        let mut response = [0; 9];
        self.output.read_exact(&mut response).unwrap();
        (
            response[0],
            u64::from_be_bytes(response[1..].try_into().unwrap()),
        )
    }

    fn call(&mut self, op: u8, id: u64, offset: u64, size: u64) -> (u8, u64) {
        self.header(op, id, offset, size);
        self.reply()
    }

    fn write(&mut self, id: u64, offset: u64, bytes: &[u8]) -> (u8, u64) {
        self.header(WRITE, id, offset, bytes.len() as u64);
        self.send(bytes);
        self.reply()
    }

    fn wait(&mut self) -> ExitStatus {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return status;
            }
            assert!(Instant::now() < deadline, "worker did not exit");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn close(&mut self) {
        assert_eq!(self.call(CLOSE, 0, 0, 0), (0, 0));
        assert!(self.wait().success());
        assert_eq!(self.output.read(&mut [0]).unwrap(), 0);
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn cli_enforces_both_limits() {
    for args in [
        &[][..],
        &["1"],
        &["1", "0"],
        &["0", "1"],
        &["-1", "1"],
        &["1", "601"],
        &["0", "session"],
        &["1", "session", "600"],
        &["1", "forever"],
        &["68719476737", "1"],
        &["1", "1", "1"],
    ] {
        let result = Command::new(BIN).args(args).output().unwrap();
        assert!(!result.status.success());
        assert!(result.stdout.is_empty());
    }
    let mut w = Worker::new(64 << 30, 600);
    assert_eq!(w.call(STATUS, 0, 0, 0), (0, 0));
    w.close();
}

#[test]
fn session_worker_retains_quota_and_exits_with_its_owner() {
    let mut worker = Worker::spawn(4, "session");
    assert_eq!(worker.call(ALLOCATE, 1, 0, 4), (0, 4));
    assert_eq!(worker.write(1, 0, b"ramo"), (0, 4));
    assert_eq!(worker.call(ALLOCATE, 2, 0, 1), (2, 4));
    worker.input.take();
    assert!(worker.wait().success());
    let mut fresh = Worker::spawn(4, "session");
    assert_eq!(fresh.call(STATUS, 0, 0, 0), (0, 0));
    fresh.close();
}

#[test]
fn publication_is_atomic_and_immutable_across_interleaved_writes() {
    let mut w = Worker::new(8, 30);
    assert_eq!(w.call(ALLOCATE, 1, 0, 6), (0, 6));
    assert_eq!(w.call(READ, 1, 0, 1), (3, 6));
    assert_eq!(w.write(1, 0, b"abc"), (0, 6));
    assert_eq!(w.call(READ, 1, 0, 3), (3, 6));
    assert_eq!(w.call(ALLOCATE, 2, 0, 2), (0, 8));
    assert_eq!(w.call(ALLOCATE, 1, 0, 6), (0, 8));
    assert_eq!(w.call(ALLOCATE, 1, 0, 5), (1, 8));
    assert_eq!(w.call(ALLOCATE, 3, 0, 1), (2, 8));
    assert_eq!(w.write(2, 0, b"xy"), (0, 8));
    for (offset, data) in [(0, &b"123"[..]), (4, b"z"), (3, b"long"), (u64::MAX, b"x")] {
        assert_eq!(w.write(1, offset, data), (1, 8));
    }
    assert_eq!(w.call(READ, 1, 0, 6), (3, 8));
    assert_eq!(w.write(1, 3, b"def"), (0, 8));
    assert_eq!(w.call(ALLOCATE, 1, 0, 6), (0, 8));
    assert_eq!(w.write(1, 0, b"xxxxxx"), (1, 8));
    assert_eq!(w.call(READ, 1, 1, 5), (0, 8));
    let mut data = [0; 5];
    w.output.read_exact(&mut data).unwrap();
    assert_eq!(&data, b"bcdef");
    assert_eq!(w.call(RELEASE, 1, 0, 0), (0, 2));
    assert_eq!(w.call(READ, 2, 0, 2), (0, 2));
    w.output.read_exact(&mut data[..2]).unwrap();
    assert_eq!(&data[..2], b"xy");
    w.close();
}

#[test]
fn release_cancels_an_upload_without_reviving_old_ids() {
    let mut w = Worker::new(4, 30);
    assert_eq!(w.call(ALLOCATE, 9, 0, 4), (0, 4));
    assert_eq!(w.write(9, 0, b"abc"), (0, 4));
    assert_eq!(w.call(RELEASE, 9, 0, 0), (0, 0));
    assert_eq!(w.call(ALLOCATE, 9, 0, 4), (1, 0));
    assert_eq!(w.write(9, 3, b"d"), (1, 0));
    assert_eq!(w.call(READ, 9, 0, 4), (1, 0));
    assert_eq!(w.call(ALLOCATE, u64::MAX, 0, 4), (0, 4));
    assert_eq!(w.write(u64::MAX, 0, b"a"), (0, 4));
    w.close();
}

#[test]
fn invalid_headers_preserve_framing_and_accounting() {
    let mut w = Worker::new(8, 30);
    assert_eq!(w.call(ALLOCATE, 1, 0, 8), (0, 8));
    assert_eq!(w.write(1, 0, b"abcdefgh"), (0, 8));
    for (op, id, offset, size) in [
        (0, 0, 0, 0),
        (255, 0, 0, 0),
        (ALLOCATE, 0, 0, 1),
        (ALLOCATE, 2, 1, 1),
        (ALLOCATE, 2, 0, 0),
        (READ, 1, 0, 0),
        (READ, 1, 0, u64::MAX),
        (READ, 1, u64::MAX, 2),
        (READ, 1, 1, 8),
        (WRITE, 1, 0, 0),
        (RELEASE, 1, 0, 1),
        (RELEASE, 1, 1, 0),
        (CLOSE, 1, 0, 0),
        (STATUS, 0, 0, 9),
        (STATUS, 0, 1, 0),
    ] {
        assert_eq!(w.call(op, id, offset, size), (1, 8));
    }
    assert_eq!(w.write(0, 0, &[0; 9]), (1, 8));
    assert_eq!(w.call(STATUS, 0, 0, 0), (0, 8));
    // The following frame cannot be drained safely. The worker must exit.
    assert_eq!(w.call(WRITE, 1, 0, u64::MAX), (1, 0));
    assert!(!w.wait().success());
}

#[test]
fn eof_and_partial_frames_terminate_without_publishing() {
    for partial in 0..3 {
        let mut w = Worker::new(4, 30);
        assert_eq!(w.call(ALLOCATE, 1, 0, 4), (0, 4));
        if partial == 1 {
            w.send(&[READ, 0, 0]);
        } else if partial == 2 {
            w.header(WRITE, 1, 0, 4);
            w.send(b"ab");
        }
        drop(w.input.take());
        assert_eq!(w.wait().success(), partial == 0);
        assert_eq!(w.output.read(&mut [0]).unwrap(), 0);
    }
}

#[test]
fn deadline_expires_with_a_stalled_upload() {
    let mut w = Worker::new(8, 1);
    assert_eq!(w.call(ALLOCATE, 1, 0, 8), (0, 8));
    w.header(WRITE, 1, 0, 8);
    w.send(b"ab");
    assert_eq!(w.wait().code(), Some(4));
    assert_eq!(w.reply(), (4, 0));
    assert_eq!(w.output.read(&mut [0]).unwrap(), 0);
}

#[test]
fn deadline_survives_a_stalled_output_pipe() {
    let mut w = Worker::new(CHUNK, 1);
    let n = CHUNK as u64;
    assert_eq!(w.call(ALLOCATE, 1, 0, n), (0, n));
    assert_eq!(w.write(1, 0, &vec![7; CHUNK]), (0, n));
    w.header(READ, 1, 0, n);
    // Keep stdout open without draining the response.
    assert_eq!(w.wait().code(), Some(4));
}

#[test]
fn killed_worker_discards_payloads_and_pending_state() {
    let mut first = Worker::new(8, 30);
    assert_eq!(first.call(ALLOCATE, 1, 0, 4), (0, 4));
    assert_eq!(first.write(1, 0, b"data"), (0, 4));
    assert_eq!(first.call(ALLOCATE, 2, 0, 4), (0, 8));
    first.header(WRITE, 2, 0, 4);
    first.send(b"xy");
    first.child.kill().unwrap();
    assert!(!first.wait().success());
    assert_eq!(first.output.read(&mut [0]).unwrap(), 0);
    let mut next = Worker::new(8, 30);
    assert_eq!(next.call(STATUS, 0, 0, 0), (0, 0));
    assert_eq!(next.call(READ, 1, 0, 4), (1, 0));
    assert_eq!(next.call(READ, 2, 0, 4), (1, 0));
    next.close();
}

#[test]
fn transfer_and_verify_256_mib_with_bounded_client_buffers() {
    let total = 256 << 20;
    let mut w = Worker::new(total, 120);
    let expected = (0, total as u64);
    assert_eq!(w.call(ALLOCATE, 1, 0, total as u64), expected);
    assert_eq!(w.call(ALLOCATE, 2, 0, 1), (2, total as u64));
    let mut source: Vec<u8> = (0..CHUNK).map(|i| (i * 37 + i / 13) as u8).collect();
    for offset in (0..total).step_by(CHUNK) {
        source[..8].copy_from_slice(&(offset as u64).to_be_bytes());
        assert_eq!(w.write(1, offset as u64, &source), expected);
    }
    let mut received = vec![0; CHUNK];
    for offset in (0..total).step_by(CHUNK) {
        source[..8].copy_from_slice(&(offset as u64).to_be_bytes());
        assert_eq!(w.call(READ, 1, offset as u64, CHUNK as u64), expected);
        w.output.read_exact(&mut received).unwrap();
        assert!(
            received == source,
            "payload differs at chunk offset {offset}"
        );
    }
    w.close();
}

#[test]
fn multi_gib_reservation_and_partial_release() {
    let n: u64 = 3 << 30;
    let mut w = Worker::new(n as usize, 30);
    assert_eq!(w.call(ALLOCATE, 1, 0, n), (0, n));
    assert_eq!(w.write(1, 0, &[1; 64]), (0, n));
    assert_eq!(w.call(ALLOCATE, 2, 0, 1), (2, n));
    assert_eq!(w.call(READ, 1, 0, 1), (3, n));
    assert_eq!(w.call(RELEASE, 1, 0, 0), (0, 0));
    w.close();
}
