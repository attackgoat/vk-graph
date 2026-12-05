const CAPACITY: usize = 8;

/// Stores recent decisions, with the most recently used entry first.
///
/// A match only chooses a path to try. The caller verifies any condition needed for correctness
/// against its current input.
pub(super) struct BranchHints<K, V = ()> {
    entries: [Option<Hint<K, V>>; CAPACITY],
}

impl<K: Copy + Eq, V: Copy> BranchHints<K, V> {
    pub(super) const fn empty() -> Self {
        Self {
            entries: [None; CAPACITY],
        }
    }

    pub(super) fn find(&mut self, key: K) -> Option<(V, bool)> {
        let index = self.position(key)?;
        let hint = self.entries[index].expect("missing hint");
        if index != 0 {
            self.put_first(index, hint);
        }

        Some((hint.verification, hint.prefer_fast))
    }

    pub(super) fn remember(&mut self, key: K, verification: V, prefer_fast: bool) {
        let index = self.position(key).unwrap_or(CAPACITY - 1);
        self.put_first(
            index,
            Hint {
                key,
                verification,
                prefer_fast,
            },
        );
    }

    fn position(&self, key: K) -> Option<usize> {
        for (index, entry) in self.entries.iter().enumerate() {
            if entry.as_ref()?.key == key {
                return Some(index);
            }
        }

        None
    }

    fn put_first(&mut self, index: usize, hint: Hint<K, V>) {
        if index != 0 {
            self.entries.copy_within(..index, 1);
        }

        self.entries[0] = Some(hint);
    }
}

#[derive(Clone, Copy)]
struct Hint<K, V> {
    key: K,
    verification: V,
    prefer_fast: bool,
}

#[cfg(test)]
mod tests {
    use super::{BranchHints, CAPACITY};

    #[test]
    fn branch_hints_refresh_and_evict_least_recent() {
        let mut hints = BranchHints::empty();
        assert_eq!(hints.find(0), None);

        for index in 0..CAPACITY {
            hints.remember(index, index * 2, true);
        }

        assert_eq!(hints.find(0), Some((0, true)));
        hints.remember(CAPACITY, 17, true);
        assert_eq!(hints.find(1), None);
        assert_eq!(hints.find(0), Some((0, true)));

        hints.remember(0, 23, false);
        assert_eq!(hints.find(0), Some((23, false)));
        assert_eq!(hints.find(CAPACITY), Some((17, true)));
    }
}
