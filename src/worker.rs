//! Private, one-lease process. Only the local supervisor owns these pipes.
//! The supervisor handles authentication and policy before forwarding a frame.
#![forbid(unsafe_code)]

mod store;

use ramo_core::{BlockId, Error};
use std::io::{self, Read, Write};
use std::process::ExitCode;
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};
use store::Store;

const MAX_QUOTA: usize = 64 << 30;
const MAX_CHUNK: usize = 256 << 10;

const ALLOCATE: u8 = 1;
const WRITE: u8 = 2;
const READ: u8 = 3;
const RELEASE: u8 = 4;
const STATUS: u8 = 5;
const CLOSE: u8 = 6;

const OK: u8 = 0;
const INVALID: u8 = 1;
const CAPACITY: u8 = 2;
const INCOMPLETE: u8 = 3;
const EXPIRED: u8 = 4;

struct Frame {
    opcode: u8,
    id: BlockId,
    offset: u64,
    size: u64,
}

impl Frame {
    fn receive(input: &mut impl Read) -> io::Result<Option<Self>> {
        let mut op = [0];
        if input.read(&mut op)? == 0 {
            return Ok(None);
        }
        let mut number = || {
            let mut field = [0; 8];
            input.read_exact(&mut field)?;
            Ok::<_, io::Error>(u64::from_be_bytes(field))
        };
        Ok(Some(Self {
            opcode: op[0],
            id: BlockId(number()?),
            offset: number()?,
            size: number()?,
        }))
    }

    fn empty(&self) -> bool {
        self.id.0 == 0 && self.offset == 0 && self.size == 0
    }
}

struct Upload {
    id: BlockId,
    written: usize,
    total: usize,
}

struct Lease {
    store: Store,
    // At most one cursor per live block. Data stays in the quota-charged store.
    pending: Vec<Upload>,
}

fn status(err: Error) -> u8 {
    match err {
        Error::QuotaExceeded | Error::TooManyBlocks | Error::AllocationFailed => CAPACITY,
        _ => INVALID,
    }
}

impl Lease {
    fn apply(&mut self, frame: &Frame, buffer: &mut [u8]) -> Result<usize, u8> {
        let id = frame.id;
        let offset = usize::try_from(frame.offset).map_err(|_| INVALID)?;
        let size = usize::try_from(frame.size).map_err(|_| INVALID)?;
        match frame.opcode {
            ALLOCATE if offset == 0 => {
                let before = self.store.block_count();
                self.store.allocate(id, size).map_err(status)?;
                // Retrying a live allocation preserves its cursor or published state.
                if self.store.block_count() > before {
                    if self.pending.try_reserve(1).is_err() {
                        self.store.release(id).map_err(status)?;
                        return Err(CAPACITY);
                    }
                    self.pending.push(Upload {
                        id,
                        written: 0,
                        total: size,
                    });
                }
            }
            WRITE if (1..=MAX_CHUNK).contains(&size) => {
                let i = self
                    .pending
                    .iter()
                    .position(|u| u.id == id)
                    .ok_or(INVALID)?;
                let upload = &mut self.pending[i];
                if offset != upload.written || size > upload.total - upload.written {
                    return Err(INVALID);
                }
                self.store
                    .write(id, offset, &buffer[..size])
                    .map_err(status)?;
                upload.written += size;
                if upload.written == upload.total {
                    self.pending.swap_remove(i);
                }
            }
            READ if (1..=MAX_CHUNK).contains(&size) => {
                if let Some(upload) = self.pending.iter().find(|u| u.id == id) {
                    return Err(
                        if offset
                            .checked_add(size)
                            .is_some_and(|end| end <= upload.total)
                        {
                            INCOMPLETE
                        } else {
                            INVALID
                        },
                    );
                }
                self.store
                    .read(id, offset, &mut buffer[..size])
                    .map_err(status)?;
                return Ok(size);
            }
            RELEASE if offset == 0 && size == 0 => {
                self.store.release(id).map_err(status)?;
                self.pending.retain(|u| u.id != id);
            }
            STATUS if frame.empty() => {}
            _ => return Err(INVALID),
        }
        Ok(0)
    }
}

fn reply(out: &mut impl Write, code: u8, allocated: usize, bytes: &[u8]) -> io::Result<()> {
    let mut header = [0; 9];
    header[0] = code;
    header[1..].copy_from_slice(&(allocated as u64).to_be_bytes());
    out.write_all(&header)?;
    out.write_all(bytes)?;
    out.flush()
}

fn serve(quota: usize, deadline: Option<Instant>) -> io::Result<u8> {
    let mut input = io::stdin().lock();
    let mut lease = Lease {
        store: Store::new(quota),
        pending: Vec::new(),
    };
    let mut buffer = Vec::new();
    if buffer.try_reserve_exact(MAX_CHUNK).is_err() {
        reply(&mut io::stdout().lock(), CAPACITY, 0, &[])?;
        return Ok(CAPACITY);
    }
    buffer.resize(MAX_CHUNK, 0);
    while let Some(frame) = Frame::receive(&mut input)? {
        if frame.opcode == WRITE {
            if frame.size > MAX_CHUNK as u64 {
                // Never drain an unbounded payload or treat it as another header.
                drop(lease);
                reply(&mut io::stdout().lock(), INVALID, 0, &[])?;
                return Ok(INVALID);
            }
            // Consume a bounded payload even if the offset or ID will be rejected.
            input.read_exact(&mut buffer[..frame.size as usize])?;
        }
        if deadline.is_some_and(|end| Instant::now() >= end) {
            return Ok(EXPIRED);
        }
        if frame.opcode == CLOSE && frame.empty() {
            drop(lease);
            reply(&mut io::stdout().lock(), OK, 0, &[])?;
            return Ok(OK);
        }
        let result = lease.apply(&frame, &mut buffer);
        let mut out = io::stdout().lock();
        if deadline.is_some_and(|end| Instant::now() >= end) {
            return Ok(EXPIRED);
        }
        match result {
            Ok(n) => reply(&mut out, OK, lease.store.allocated(), &buffer[..n])?,
            Err(error) => reply(&mut out, error, lease.store.allocated(), &[])?,
        }
    }
    Ok(OK)
}

fn supervise(quota: usize, seconds: u64) -> io::Result<u8> {
    // Blocking stdio on a private thread lets the main thread enforce the
    // original deadline even with a partial frame or a stalled reader.
    let deadline = Instant::now() + Duration::from_secs(seconds);
    let (done, finished) = mpsc::sync_channel(1);
    thread::Builder::new().spawn(move || {
        let _ = done.send(serve(quota, Some(deadline)));
    })?;
    match finished.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
        Ok(Ok(EXPIRED)) | Err(mpsc::RecvTimeoutError::Timeout) => {
            // Send a terminal notice if the supervisor still accepts output.
            // Bound this last write too. Returning from main ends all threads.
            let (sent, receipt) = mpsc::sync_channel(1);
            thread::Builder::new().spawn(move || {
                let _ = reply(&mut io::stdout().lock(), EXPIRED, 0, &[]);
                let _ = sent.send(());
            })?;
            let _ = receipt.recv_timeout(Duration::from_millis(100));
            Ok(EXPIRED)
        }
        Ok(result) => result,
        Err(mpsc::RecvTimeoutError::Disconnected) => Ok(INVALID),
    }
}

fn main() -> ExitCode {
    let mut args = std::env::args_os().skip(1);
    let quota = args
        .next()
        .and_then(|v| v.into_string().ok()?.parse::<usize>().ok());
    let duration = args.next().and_then(|v| v.into_string().ok());
    if let (Some(quota @ 1..=MAX_QUOTA), Some(duration), None) = (quota, duration, args.next()) {
        // Only the local supervisor chooses this mode after a trusted grant.
        // Closing its private pipe or cancelling the child ends the session.
        if duration == "session" {
            return ExitCode::from(serve(quota, None).unwrap_or(INVALID));
        }
        if let Ok(seconds @ 1..=600) = duration.parse::<u64>() {
            return ExitCode::from(supervise(quota, seconds).unwrap_or(INVALID));
        }
    }
    eprintln!("Usage: ramo-worker <quota_bytes> <duration_seconds|session>");
    ExitCode::from(INVALID)
}
