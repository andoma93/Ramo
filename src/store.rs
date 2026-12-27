use crate::{BlockId, Error};
use std::ops::Range;

const MAX_BLOCKS: usize = 256;

/// One lease owns one store. Its quota covers live payload bytes.
pub(crate) struct Store {
    quota: usize,
    allocated: usize,
    // IDs increase on insertion. Removing a block preserves the order.
    blocks: Vec<(BlockId, Vec<u8>)>,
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
            Ok(i) if self.blocks[i].1.len() == len => return Ok(()),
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
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(len)
            .map_err(|_| Error::AllocationFailed)?;
        bytes.resize(len, 0);

        self.blocks.push((id, bytes));
        self.allocated = total;
        self.highest_id = id.0;
        Ok(())
    }

    pub(crate) fn read(&self, id: BlockId, offset: usize, out: &mut [u8]) -> Result<(), Error> {
        let i = self.index(id)?;
        let bytes = &self.blocks[i].1;
        let range = checked_range(offset, out.len(), bytes.len())?;
        out.copy_from_slice(&bytes[range]);
        Ok(())
    }

    pub(crate) fn write(&mut self, id: BlockId, offset: usize, data: &[u8]) -> Result<(), Error> {
        let i = self.index(id)?;
        let bytes = &mut self.blocks[i].1;
        let range = checked_range(offset, data.len(), bytes.len())?;
        bytes[range].copy_from_slice(data);
        Ok(())
    }

    pub(crate) fn release(&mut self, id: BlockId) -> Result<(), Error> {
        let i = self.index(id)?;
        let (_, bytes) = self.blocks.remove(i);
        self.allocated -= bytes.len();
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
}
