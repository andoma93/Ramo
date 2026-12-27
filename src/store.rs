use crate::{BlockId, Error};
use std::ops::Range;

const MAX_BLOCKS: usize = 256;
const PAGE: usize = 1 << 20;

// Charge logical bytes up front, fault in bounded segments as data arrives.
// Never zero tens of GiB on a single pipe command. An unwritten range reads
// back as zero in the simulator. The worker keeps incomplete blocks private.
struct Payload {
    len: usize,
    pages: Vec<Vec<u8>>,
}

impl Payload {
    fn new(len: usize) -> Result<Self, Error> {
        if len > isize::MAX as usize {
            return Err(Error::AllocationFailed);
        }
        let count = len.div_ceil(PAGE);
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(count)
            .map_err(|_| Error::AllocationFailed)?;
        pages.resize_with(count, Vec::new);
        Ok(Self { len, pages })
    }
    fn read(&self, mut offset: usize, mut out: &mut [u8]) -> Result<(), Error> {
        checked_range(offset, out.len(), self.len)?;
        while !out.is_empty() {
            let page = &self.pages[offset / PAGE];
            let start = offset % PAGE;
            let n = out.len().min(PAGE - start);
            if page.is_empty() {
                out[..n].fill(0);
            } else {
                out[..n].copy_from_slice(&page[start..start + n]);
            }
            offset += n;
            out = &mut out[n..];
        }
        Ok(())
    }

    fn write(&mut self, mut offset: usize, mut data: &[u8]) -> Result<(), Error> {
        let range = checked_range(offset, data.len(), self.len)?;
        if data.is_empty() {
            return Ok(());
        }
        // Finish all fallible work before modifying any payload bytes.
        for i in range.start / PAGE..=(range.end - 1) / PAGE {
            let page = &mut self.pages[i];
            if page.is_empty() {
                let n = (self.len - i * PAGE).min(PAGE);
                page.try_reserve_exact(n)
                    .map_err(|_| Error::AllocationFailed)?;
                page.resize(n, 0);
            }
        }
        while !data.is_empty() {
            let page = &mut self.pages[offset / PAGE];
            let start = offset % PAGE;
            let n = data.len().min(PAGE - start);
            page[start..start + n].copy_from_slice(&data[..n]);
            offset += n;
            data = &data[n..];
        }
        Ok(())
    }
}

/// One lease owns one store. Its quota covers live payload bytes.
pub(crate) struct Store {
    quota: usize,
    allocated: usize,
    // IDs increase on insertion. Removing a block preserves the order.
    blocks: Vec<(BlockId, Payload)>,
    // Remember released IDs with one high-water mark per lease.
    highest_id: u64,
}

impl Store {
    pub(crate) fn new(quota: usize) -> Self {
        Self {
            quota,
            allocated: 0,
            blocks: Vec::new(),
            highest_id: 0,
        }
    }

    pub(crate) fn allocated(&self) -> usize {
        self.allocated
    }

    pub(crate) fn block_count(&self) -> usize {
        self.blocks.len()
    }

    fn index(&self, id: BlockId) -> Result<usize, Error> {
        if id.0 == 0 {
            return Err(Error::InvalidId);
        }
        self.blocks
            .binary_search_by_key(&id, |(key, _)| *key)
            .map_err(|_| Error::UnknownBlock)
    }

    pub(crate) fn allocate(&mut self, id: BlockId, len: usize) -> Result<(), Error> {
        // A live retry must also succeed when the lease is full or a newer ID exists.
        match self.index(id) {
            Ok(i) if self.blocks[i].1.len == len => return Ok(()),
            Ok(_) => return Err(Error::DuplicateConflict),
            Err(Error::UnknownBlock) => {}
            Err(err) => return Err(err),
        }
        if id.0 <= self.highest_id {
            return Err(Error::StaleId);
        }
        if len == 0 {
            return Err(Error::InvalidSize);
        }
        if self.blocks.len() >= MAX_BLOCKS {
            return Err(Error::TooManyBlocks);
        }
        let total = self
            .allocated
            .checked_add(len)
            .filter(|&n| n <= self.quota)
            .ok_or(Error::QuotaExceeded)?;

        self.blocks
            .try_reserve_exact(1)
            .map_err(|_| Error::AllocationFailed)?;
        let bytes = Payload::new(len)?;
        self.blocks.push((id, bytes));
        self.allocated = total;
        self.highest_id = id.0;
        Ok(())
    }

    pub(crate) fn read(&self, id: BlockId, offset: usize, out: &mut [u8]) -> Result<(), Error> {
        let i = self.index(id)?;
        let bytes = &self.blocks[i].1;
        bytes.read(offset, out)
    }

    pub(crate) fn write(&mut self, id: BlockId, offset: usize, data: &[u8]) -> Result<(), Error> {
        let i = self.index(id)?;
        let bytes = &mut self.blocks[i].1;
        bytes.write(offset, data)
    }

    pub(crate) fn release(&mut self, id: BlockId) -> Result<(), Error> {
        let i = self.index(id)?;
        let (_, bytes) = self.blocks.remove(i);
        self.allocated -= bytes.len;
        Ok(())
    }
}

fn checked_range(offset: usize, len: usize, capacity: usize) -> Result<Range<usize>, Error> {
    let end = offset
        .checked_add(len)
        .filter(|&n| n <= capacity)
        .ok_or(Error::OutOfBounds)?;
    Ok(offset..end)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_retries_preserve_bytes_even_when_full() {
        let mut store = Store::new(5);
        let id = BlockId(7);
        store.allocate(id, 4).unwrap();
        store.write(id, 1, &[9, 8]).unwrap();
        store.allocate(BlockId(10), 1).unwrap();
        store.allocate(id, 4).unwrap();
        assert_eq!(store.allocate(id, 3), Err(Error::DuplicateConflict));
        assert_eq!(store.allocate(BlockId(8), 1), Err(Error::StaleId));
        let mut out = [1; 4];
        store.read(id, 0, &mut out).unwrap();
        assert_eq!(out, [0, 9, 8, 0]);
        assert_eq!((store.allocated(), store.block_count()), (5, 2));
    }

    #[test]
    fn failed_allocations_do_not_consume_quota_or_ids() {
        let mut store = Store::new(3);
        assert_eq!(store.allocate(BlockId(0), 1), Err(Error::InvalidId));
        assert_eq!(store.allocate(BlockId(9), 0), Err(Error::InvalidSize));
        assert_eq!(store.allocate(BlockId(9), 4), Err(Error::QuotaExceeded));
        store.allocate(BlockId(1), 2).unwrap();
        assert_eq!(store.allocate(BlockId(2), 2), Err(Error::QuotaExceeded));
        assert_eq!(
            store.allocate(BlockId(2), usize::MAX),
            Err(Error::QuotaExceeded)
        );
        store.allocate(BlockId(2), 1).unwrap();
        assert_eq!(store.allocated(), 3);

        // Impossible Vec capacity, independent of available physical memory.
        let mut large = Store::new(usize::MAX);
        assert_eq!(
            large.allocate(BlockId(1), usize::MAX),
            Err(Error::AllocationFailed)
        );
        assert_eq!((large.allocated(), large.block_count()), (0, 0));
        large.allocate(BlockId(1), 1).unwrap();
    }

    #[test]
    fn invalid_ranges_leave_both_buffers_untouched() {
        let mut store = Store::new(4);
        let id = BlockId(1);
        store.allocate(id, 4).unwrap();
        store.write(id, 2, &[1, 2]).unwrap();
        for offset in [3, 5, usize::MAX] {
            let mut out = [7; 2];
            assert_eq!(store.read(id, offset, &mut out), Err(Error::OutOfBounds));
            assert_eq!(out, [7; 2]);
            assert_eq!(store.write(id, offset, &[8; 2]), Err(Error::OutOfBounds));
        }
        store.write(id, 4, &[]).unwrap();
        store.read(id, 4, &mut []).unwrap();
        assert_eq!(store.read(id, 5, &mut []), Err(Error::OutOfBounds));
        let mut all = [0; 4];
        store.read(id, 0, &mut all).unwrap();
        assert_eq!(all, [0, 0, 1, 2]);
    }

    #[test]
    fn release_reclaims_space_and_prevents_replay() {
        let mut store = Store::new(2);
        let old = BlockId(1);
        store.allocate(old, 2).unwrap();
        store.write(old, 0, &[9, 9]).unwrap();
        store.release(old).unwrap();
        assert_eq!((store.allocated(), store.block_count()), (0, 0));
        assert_eq!(store.release(old), Err(Error::UnknownBlock));
        assert_eq!(store.read(old, 0, &mut [0]), Err(Error::UnknownBlock));
        assert_eq!(store.write(old, 0, &[0]), Err(Error::UnknownBlock));
        assert_eq!(store.allocate(old, 2), Err(Error::StaleId));
        let last = BlockId(u64::MAX);
        store.allocate(last, 2).unwrap();
        let mut out = [7; 2];
        store.read(last, 0, &mut out).unwrap();
        assert_eq!(out, [0; 2]);
        store.release(last).unwrap();
        assert_eq!(store.allocate(last, 2), Err(Error::StaleId));
        assert_eq!(store.allocate(BlockId(2), 1), Err(Error::StaleId));
    }

    #[test]
    fn metadata_limit_counts_live_blocks_only() {
        let mut store = Store::new(MAX_BLOCKS + 1);
        for n in 1..=MAX_BLOCKS {
            store.allocate(BlockId(n as u64), 1).unwrap();
        }
        let next = BlockId(MAX_BLOCKS as u64 + 1);
        assert_eq!(store.allocate(next, 1), Err(Error::TooManyBlocks));
        store.allocate(BlockId(1), 1).unwrap();
        store.release(BlockId(1)).unwrap();
        store.allocate(next, 1).unwrap();
        assert_eq!(
            (store.allocated(), store.block_count()),
            (MAX_BLOCKS, MAX_BLOCKS)
        );
    }

    #[test]
    fn leases_can_use_the_same_id_independently() {
        let id = BlockId(1);
        let mut a = Store::new(1);
        let mut b = Store::new(1);
        a.allocate(id, 1).unwrap();
        b.allocate(id, 1).unwrap();
        a.write(id, 0, &[42]).unwrap();
        let mut out = [1];
        b.read(id, 0, &mut out).unwrap();
        assert_eq!(out, [0]);
        b.release(id).unwrap();
        a.read(id, 0, &mut out).unwrap();
        assert_eq!(out, [42]);
    }

    #[test]
    fn large_logical_blocks_commit_only_touched_pages() {
        let len = (1usize << 31) + 5;
        let mut store = Store::new(len);
        let id = BlockId(1);
        store.allocate(id, len).unwrap();
        assert_eq!(store.allocated(), len);
        assert!(store.blocks[0].1.pages.iter().all(Vec::is_empty));
        store.write(id, PAGE - 1, &[7, 8, 9]).unwrap();
        store.write(id, len - 1, &[42]).unwrap();
        let mut out = [1; 5];
        store.read(id, PAGE - 2, &mut out).unwrap();
        assert_eq!(out, [0, 7, 8, 9, 0]);
        store.read(id, len - 5, &mut out).unwrap();
        assert_eq!(out, [0, 0, 0, 0, 42]);
        assert_eq!(
            store.blocks[0].1.pages.iter().map(Vec::len).sum::<usize>(),
            2 * PAGE + 5
        );
        store.release(id).unwrap();
        assert_eq!(store.allocated(), 0);
    }
}
