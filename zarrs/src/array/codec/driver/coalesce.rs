//! Coalescing of nearby byte ranges of the same key into fewer storage requests.

use smallvec::{SmallVec, smallvec};
use zarrs_codec::plan::{Reads, ResolvedRange};
use zarrs_codec::{CodecError, CowBytes};
use zarrs_storage::ReadCoalescing;
use zarrs_storage::byte_range::ByteRange;

use crate::array::Resources;

/// Resolve the effective read coalescing policy for a drive from caller `resources` and the
/// store's `hint`.
///
/// A [`ReadCoalescing`] with `max_coalesced_bytes == 0` disables coalescing.
pub(super) fn effective_read_coalescing(
    resources: &Resources,
    hint: Option<ReadCoalescing>,
) -> Option<ReadCoalescing> {
    resources
        .read_coalescing()
        .or(hint)
        .filter(|coalescing| coalescing.max_coalesced_bytes > 0)
}

/// Return `(offset, length)` if `range` has a known length without querying the object size and
/// `offset + length` does not overflow `u64`.
pub(super) fn known_range(range: ByteRange) -> Option<(u64, u64)> {
    match range {
        ByteRange::FromStart(offset, Some(length)) => {
            offset.checked_add(length).map(|_| (offset, length))
        }
        ByteRange::FromStart(_, None) | ByteRange::Suffix(_) => None,
    }
}

/// Return `true` if every range in `ranges` can be coalesced (non-empty, bounded, non-overflowing).
pub(super) fn coalescable(ranges: &[ByteRange]) -> bool {
    !ranges.is_empty() && ranges.iter().all(|range| known_range(*range).is_some())
}

/// Return `true` if the half-open ranges `(start, end)` `a` and `b` coalesce under `coalescing`:
/// the gap between them is within `max_gap` and their combined span is at most
/// `max_coalesced_bytes`.
fn ranges_coalesce(a: (u64, u64), b: (u64, u64), coalescing: ReadCoalescing) -> bool {
    let gap = b.0.saturating_sub(a.1).max(a.0.saturating_sub(b.1));
    gap <= coalescing.max_gap && a.1.max(b.1) - a.0.min(b.0) <= coalescing.max_coalesced_bytes
}

/// Find the root of `owner` in a union-find parent table with path halving.
fn uf_find(parent: &mut [usize], mut owner: usize) -> usize {
    while parent[owner] != owner {
        parent[owner] = parent[parent[owner]];
        owner = parent[owner];
    }
    owner
}

/// Union owners whose ranges coalesce under `coalescing` in O(n log n) time.
///
/// `ranges` contains `(start, end, owner)` tuples with `start <= end` and `owner < num_owners`.
fn union_coalescing_owners(
    mut ranges: Vec<(u64, u64, usize)>,
    num_owners: usize,
    coalescing: ReadCoalescing,
) -> Vec<usize> {
    ranges.sort_unstable();
    let mut parent: Vec<usize> = (0..num_owners).collect();
    let mut previous: Option<(u64, u64, usize)> = None;
    let mut reach: Option<(u64, u64, usize)> = None;
    for &(start, end, owner) in &ranges {
        for (other_start, other_end, other) in [previous, reach].into_iter().flatten() {
            if ranges_coalesce((other_start, other_end), (start, end), coalescing) {
                let a = uf_find(&mut parent, owner);
                let b = uf_find(&mut parent, other);
                parent[a] = b;
            }
        }
        if reach.is_none_or(|(_, reach_end, _)| end > reach_end) {
            reach = Some((start, end, owner));
        }
        previous = Some((start, end, owner));
    }
    parent
}

/// Return the indices of `candidates` that coalesce with `request`, directly or transitively
/// through other candidates, in candidate order.
///
/// Ranges are sorted once by offset and each is checked against the previous range and the range
/// reaching furthest so far, linking chains and overlapping ranges in O(n log n) time.
#[cfg(test)]
pub(super) fn coalescing_candidates(
    request: &[ByteRange],
    candidates: &[&[ByteRange]],
    coalescing: ReadCoalescing,
) -> Vec<usize> {
    let ranges: Vec<(u64, u64, usize)> = std::iter::once(request)
        .chain(candidates.iter().copied())
        .enumerate()
        .flat_map(|(owner, ranges)| {
            ranges.iter().filter_map(move |range| {
                known_range(*range).map(|(offset, length)| (offset, offset + length, owner))
            })
        })
        .collect();
    let mut parent = union_coalescing_owners(ranges, candidates.len() + 1, coalescing);
    let root = uf_find(&mut parent, 0);
    (0..candidates.len())
        .filter(|&candidate| uf_find(&mut parent, candidate + 1) == root)
        .collect()
}

/// Validate that a coalesced storage response matches the requested `fetch_ranges` and convert
/// each fetched buffer into a `'static` [`CowBytes`] once for zero-copy slicing.
fn validate_and_share_fetched(
    fetch_ranges: &[ByteRange],
    raw: SmallVec<[CowBytes<'_>; 1]>,
) -> Result<SmallVec<[CowBytes<'static>; 1]>, CodecError> {
    if raw.len() != fetch_ranges.len() {
        return Err(CodecError::Other(format!(
            "coalesced storage read returned {} byte ranges, expected {}",
            raw.len(),
            fetch_ranges.len()
        )));
    }
    let mut shared = SmallVec::with_capacity(fetch_ranges.len());
    for (bytes, &range) in std::iter::zip(raw, fetch_ranges) {
        if let Some((_, expected_len)) = known_range(range) {
            let actual = bytes.len() as u64;
            if actual != expected_len {
                return Err(CodecError::Other(format!(
                    "coalesced read returned {actual} bytes for range {range}, expected {expected_len}"
                )));
            }
        }
        shared.push(bytes.into_static());
    }
    Ok(shared)
}

/// Slice `[offset, offset + len)` zero-copy out of `buf` with checked bounds.
fn checked_slice<'a>(
    buf: &CowBytes<'static>,
    offset: u64,
    len: u64,
) -> Result<CowBytes<'a>, CodecError> {
    let start = usize::try_from(offset)
        .map_err(|_| CodecError::Other("coalesced slice offset overflows usize".to_string()))?;
    let length = usize::try_from(len)
        .map_err(|_| CodecError::Other("coalesced slice length overflows usize".to_string()))?;
    let end = start
        .checked_add(length)
        .ok_or_else(|| CodecError::Other("coalesced slice end overflows usize".to_string()))?;
    if end > buf.len() {
        return Err(CodecError::Other(format!(
            "coalesced slice {start}..{end} exceeds fetched buffer length {}",
            buf.len()
        )));
    }
    Ok(buf.slice(start..end))
}

/// Coalesced external ranges for a single read step (`>= 2` logical ranges).
pub(super) struct CoalescedRanges {
    /// Merged external byte ranges to request from storage.
    pub(super) fetch_ranges: Vec<ByteRange>,
    /// For each original range: `(fetch_index, offset_in_fetched, length)`.
    parts: Vec<(usize, u64, u64)>,
}

impl CoalescedRanges {
    /// Plan coalescing for `ext_ranges` under `coalescing`.
    ///
    /// Returns [`None`] if `ext_ranges` has fewer than 2 ranges, contains any unbounded or
    /// overflowing range, or no ranges actually merge.
    pub(super) fn plan(ext_ranges: &[ByteRange], coalescing: ReadCoalescing) -> Option<Self> {
        if ext_ranges.len() < 2 || !coalescable(ext_ranges) {
            return None;
        }
        let mut sorted: Vec<(u64, u64, usize)> = ext_ranges
            .iter()
            .enumerate()
            .map(|(idx, &range)| {
                let (offset, len) = known_range(range)?;
                Some((offset, offset + len, idx))
            })
            .collect::<Option<Vec<_>>>()?;
        sorted.sort_unstable_by_key(|&(start, end, _)| (start, end));

        let mut fetch_ranges: Vec<ByteRange> = Vec::new();
        let mut parts: Vec<(usize, u64, u64)> = vec![(0, 0, 0); ext_ranges.len()];
        let mut current: Option<(u64, u64)> = None;
        for (start, end, orig_idx) in sorted {
            match current {
                Some((cur_start, cur_end))
                    if start <= cur_end.saturating_add(coalescing.max_gap)
                        && end.max(cur_end) - cur_start <= coalescing.max_coalesced_bytes =>
                {
                    current = Some((cur_start, end.max(cur_end)));
                }
                _ => {
                    if let Some((cur_start, cur_end)) = current {
                        fetch_ranges
                            .push(ByteRange::FromStart(cur_start, Some(cur_end - cur_start)));
                    }
                    current = Some((start, end));
                }
            }
            if let Some((cur_start, _)) = current {
                parts[orig_idx] = (fetch_ranges.len(), start - cur_start, end - start);
            }
        }
        if let Some((cur_start, cur_end)) = current {
            fetch_ranges.push(ByteRange::FromStart(cur_start, Some(cur_end - cur_start)));
        }

        if fetch_ranges.len() >= ext_ranges.len() {
            return None;
        }
        Some(Self {
            fetch_ranges,
            parts,
        })
    }

    /// Slice the fetched buffers back into one [`CowBytes`] per original range.
    pub(super) fn extract<'a>(
        &self,
        raw: Option<SmallVec<[CowBytes<'_>; 1]>>,
    ) -> Result<Option<Vec<CowBytes<'a>>>, CodecError> {
        let Some(raw) = raw else {
            return Ok(None);
        };
        let shared = validate_and_share_fetched(&self.fetch_ranges, raw)?;
        let mut out = Vec::with_capacity(self.parts.len());
        for &(fetch_idx, offset, len) in &self.parts {
            out.push(checked_slice(&shared[fetch_idx], offset, len)?);
        }
        Ok(Some(out))
    }
}

/// One coalescable child read submitted to [`group_fork_reads`].
pub(super) struct ForkReadCandidate {
    /// Caller-supplied index identifying this candidate.
    pub(super) candidate_idx: usize,
    /// Resolved external byte ranges of this child (every range must satisfy [`known_range`]).
    pub(super) resolved: SmallVec<[ResolvedRange; 1]>,
}

/// One member child within a [`CoalescedForkGroup`].
struct GroupMember {
    candidate_idx: usize,
    resolved: SmallVec<[ResolvedRange; 1]>,
    /// For each resolved range of this member: `(fetch_range_idx, offset_in_fetched, length)`.
    parts: SmallVec<[(usize, u64, u64); 1]>,
}

/// A storage request covering one or more fork children whose ranges coalesced together.
pub(super) struct CoalescedForkGroup {
    /// External byte ranges to fetch in one storage call.
    pub(super) fetch_ranges: SmallVec<[ByteRange; 1]>,
    /// Member children satisfied by `fetch_ranges`.
    members: SmallVec<[GroupMember; 1]>,
}

impl CoalescedForkGroup {
    /// Number of fork children satisfied by this group.
    #[cfg(test)]
    pub(super) fn member_count(&self) -> usize {
        self.members.len()
    }

    /// Iterate over the `candidate_idx` values of all members in this group, in group order.
    pub(super) fn member_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.members.iter().map(|m| m.candidate_idx)
    }

    /// Slice the storage response into one `(candidate_idx, Reads)` per member child.
    pub(super) fn split_reads<'a>(
        self,
        raw: Option<SmallVec<[CowBytes<'_>; 1]>>,
    ) -> Result<SmallVec<[(usize, Reads<'a>); 1]>, CodecError> {
        let Some(raw) = raw else {
            return Ok(self
                .members
                .into_iter()
                .map(|member| (member.candidate_idx, Reads::Missing))
                .collect());
        };
        let shared = validate_and_share_fetched(&self.fetch_ranges, raw)?;
        let mut out = SmallVec::with_capacity(self.members.len());
        for member in self.members {
            let mut slices = SmallVec::with_capacity(member.resolved.len());
            for (resolved, (fetch_idx, offset, len)) in
                std::iter::zip(member.resolved, member.parts)
            {
                let sliced = checked_slice(&shared[fetch_idx], offset, len)?;
                slices.push(resolved.finish(sliced)?);
            }
            out.push((member.candidate_idx, Reads::present(slices)));
        }
        Ok(out)
    }
}

/// Group coalescable fork child reads into storage requests under `coalescing`.
///
/// When every candidate has a single range (the common subchunk-reading case), ranges are sorted
/// once and packed greedily into contiguous spans capped at `max_coalesced_bytes` so large spans
/// split cleanly into concurrent single-range requests. When any candidate has multiple ranges,
/// connected components are formed in O(n log n) time via union-find and each component's ranges
/// are merged respecting `max_gap` and `max_coalesced_bytes`.
pub(super) fn group_fork_reads(
    candidates: Vec<ForkReadCandidate>,
    coalescing: ReadCoalescing,
) -> Vec<CoalescedForkGroup> {
    if candidates.is_empty() {
        return Vec::new();
    }

    if candidates.iter().all(|c| c.resolved.len() == 1) {
        return group_single_range_candidates(candidates, coalescing);
    }

    group_multi_range_candidates(candidates, coalescing)
}

/// Fast O(M log M) greedy span-capped grouping when every candidate has exactly one range.
fn group_single_range_candidates(
    candidates: Vec<ForkReadCandidate>,
    coalescing: ReadCoalescing,
) -> Vec<CoalescedForkGroup> {
    let mut items: Vec<(u64, u64, usize)> = candidates
        .iter()
        .enumerate()
        .filter_map(|(pos, cand)| {
            let (offset, len) = known_range(cand.resolved[0].external_range())?;
            Some((offset, offset + len, pos))
        })
        .collect();
    items.sort_unstable_by_key(|&(start, end, _)| (start, end));

    let mut slots: Vec<Option<ForkReadCandidate>> = candidates.into_iter().map(Some).collect();
    let mut groups: Vec<CoalescedForkGroup> = Vec::new();
    let mut cur_span: Option<(u64, u64)> = None;
    let mut cur_members: SmallVec<[GroupMember; 1]> = SmallVec::new();

    for (start, end, pos) in items {
        let Some(cand) = slots[pos].take() else {
            continue;
        };
        let can_merge = matches!(
            cur_span,
            Some((cur_start, cur_end))
                if start <= cur_end.saturating_add(coalescing.max_gap)
                    && end.max(cur_end) - cur_start <= coalescing.max_coalesced_bytes
        );
        if can_merge {
            if let Some((cur_start, cur_end)) = cur_span {
                cur_span = Some((cur_start, end.max(cur_end)));
                cur_members.push(GroupMember {
                    candidate_idx: cand.candidate_idx,
                    resolved: cand.resolved,
                    parts: smallvec![(0, start - cur_start, end - start)],
                });
            }
        } else {
            if let Some((cur_start, cur_end)) = cur_span.take() {
                groups.push(CoalescedForkGroup {
                    fetch_ranges: smallvec![ByteRange::FromStart(
                        cur_start,
                        Some(cur_end - cur_start)
                    )],
                    members: std::mem::take(&mut cur_members),
                });
            }
            cur_span = Some((start, end));
            cur_members.push(GroupMember {
                candidate_idx: cand.candidate_idx,
                resolved: cand.resolved,
                parts: smallvec![(0, 0, end - start)],
            });
        }
    }
    if let Some((cur_start, cur_end)) = cur_span {
        groups.push(CoalescedForkGroup {
            fetch_ranges: smallvec![ByteRange::FromStart(cur_start, Some(cur_end - cur_start))],
            members: cur_members,
        });
    }
    groups
}

/// General O(n log n) union-find grouping when at least one candidate has multiple ranges.
fn group_multi_range_candidates(
    candidates: Vec<ForkReadCandidate>,
    coalescing: ReadCoalescing,
) -> Vec<CoalescedForkGroup> {
    let num_candidates = candidates.len();
    let all_ranges: Vec<(u64, u64, usize)> = candidates
        .iter()
        .enumerate()
        .flat_map(|(owner, cand)| {
            cand.resolved.iter().filter_map(move |r| {
                known_range(r.external_range()).map(|(offset, len)| (offset, offset + len, owner))
            })
        })
        .collect();
    let mut parent = union_coalescing_owners(all_ranges, num_candidates, coalescing);

    // Group candidate positions by their union-find root, preserving first-seen order.
    let mut root_to_group: Vec<Option<usize>> = vec![None; num_candidates];
    let mut components: Vec<Vec<usize>> = Vec::new();
    for pos in 0..num_candidates {
        let root = uf_find(&mut parent, pos);
        let group_idx = match root_to_group[root] {
            Some(idx) => idx,
            None => {
                let idx = components.len();
                root_to_group[root] = Some(idx);
                components.push(Vec::new());
                idx
            }
        };
        components[group_idx].push(pos);
    }

    let mut slots: Vec<Option<ForkReadCandidate>> = candidates.into_iter().map(Some).collect();
    let mut groups = Vec::with_capacity(components.len());
    for component in components {
        let mut members_raw: SmallVec<[ForkReadCandidate; 1]> =
            SmallVec::with_capacity(component.len());
        for pos in component {
            if let Some(cand) = slots[pos].take() {
                members_raw.push(cand);
            }
        }
        if members_raw.is_empty() {
            continue;
        }
        groups.push(coalesce_component(members_raw, coalescing));
    }
    groups
}

/// Coalesce the ranges of one connected component of fork candidates into a [`CoalescedForkGroup`].
fn coalesce_component(
    candidates: SmallVec<[ForkReadCandidate; 1]>,
    coalescing: ReadCoalescing,
) -> CoalescedForkGroup {
    let mut sorted: Vec<(u64, u64, usize, usize)> = candidates
        .iter()
        .enumerate()
        .flat_map(|(member_idx, cand)| {
            cand.resolved
                .iter()
                .enumerate()
                .filter_map(move |(r_idx, r)| {
                    known_range(r.external_range())
                        .map(|(offset, len)| (offset, offset + len, member_idx, r_idx))
                })
        })
        .collect();
    sorted.sort_unstable_by_key(|&(start, end, ..)| (start, end));

    let mut fetch_ranges: SmallVec<[ByteRange; 1]> = SmallVec::new();
    let mut member_parts: Vec<SmallVec<[(usize, u64, u64); 1]>> = candidates
        .iter()
        .map(|cand| smallvec![(0, 0, 0); cand.resolved.len()])
        .collect();

    let mut current: Option<(u64, u64)> = None;
    for (start, end, member_idx, range_idx) in sorted {
        match current {
            Some((cur_start, cur_end))
                if start <= cur_end.saturating_add(coalescing.max_gap)
                    && end.max(cur_end) - cur_start <= coalescing.max_coalesced_bytes =>
            {
                current = Some((cur_start, end.max(cur_end)));
            }
            _ => {
                if let Some((cur_start, cur_end)) = current {
                    fetch_ranges.push(ByteRange::FromStart(cur_start, Some(cur_end - cur_start)));
                }
                current = Some((start, end));
            }
        }
        if let Some((cur_start, _)) = current {
            member_parts[member_idx][range_idx] =
                (fetch_ranges.len(), start - cur_start, end - start);
        }
    }
    if let Some((cur_start, cur_end)) = current {
        fetch_ranges.push(ByteRange::FromStart(cur_start, Some(cur_end - cur_start)));
    }

    let members = std::iter::zip(candidates, member_parts)
        .map(|(cand, parts)| GroupMember {
            candidate_idx: cand.candidate_idx,
            resolved: cand.resolved,
            parts,
        })
        .collect();

    CoalescedForkGroup {
        fetch_ranges,
        members,
    }
}

#[cfg(test)]
mod tests {
    use zarrs_codec::plan::ByteSource;

    use super::*;

    fn range(offset: u64, length: u64) -> ByteRange {
        ByteRange::FromStart(offset, Some(length))
    }

    /// Reference implementation comparing every pair of ranges.
    fn naive_candidates(
        request: &[ByteRange],
        candidates: &[&[ByteRange]],
        coalescing: ReadCoalescing,
    ) -> Vec<usize> {
        let owners: Vec<&[ByteRange]> = std::iter::once(request)
            .chain(candidates.iter().copied())
            .collect();
        let coalesce = |a: &[ByteRange], b: &[ByteRange]| {
            a.iter().any(|a| {
                b.iter().any(|b| {
                    let (a, b) = (known_range(*a).unwrap(), known_range(*b).unwrap());
                    ranges_coalesce((a.0, a.0 + a.1), (b.0, b.0 + b.1), coalescing)
                })
            })
        };
        let mut joined = vec![false; owners.len()];
        joined[0] = true;
        let mut grew = true;
        while grew {
            grew = false;
            for i in 1..owners.len() {
                if !joined[i]
                    && (0..owners.len()).any(|j| joined[j] && coalesce(owners[i], owners[j]))
                {
                    joined[i] = true;
                    grew = true;
                }
            }
        }
        (0..candidates.len()).filter(|&i| joined[i + 1]).collect()
    }

    #[test]
    fn coalescing_candidates_match_pairwise_closure_of_equal_ranges() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        for _ in 0..500 {
            let length = 1 + next(16);
            let coalescing = ReadCoalescing::new(next(8), length + next(64));
            let owners: Vec<Vec<ByteRange>> = (0..=next(12))
                .map(|_| (0..=next(3)).map(|_| range(next(256), length)).collect())
                .collect();
            let request = owners[0].as_slice();
            let candidates: Vec<&[ByteRange]> = owners[1..].iter().map(Vec::as_slice).collect();
            assert_eq!(
                coalescing_candidates(request, &candidates, coalescing),
                naive_candidates(request, &candidates, coalescing),
                "{owners:?} {coalescing:?}"
            );
        }
    }

    #[test]
    fn coalescing_candidates_cases() {
        let coalescing = ReadCoalescing::new(2, 100);
        let request = [range(0, 10)];

        // A chain of nearby ranges, in any order
        let (a, b, c) = ([range(24, 10)], [range(12, 10)], [range(60, 10)]);
        assert_eq!(
            coalescing_candidates(&request, &[&a, &b, &c], coalescing),
            [0, 1]
        );
        // A range within a long range coalesces through the long range
        let (long, inner) = ([range(5, 80)], [range(40, 5)]);
        assert_eq!(
            coalescing_candidates(&request, &[&inner, &long], coalescing),
            [0, 1]
        );
        // A candidate with ranges far apart links the reads near each of them
        let (bridge, far) = ([range(11, 2), range(200, 5)], [range(206, 5)]);
        assert_eq!(
            coalescing_candidates(&request, &[&far, &bridge], coalescing),
            [0, 1]
        );
        // Ranges whose span exceeds the maximum do not coalesce
        let wide = [range(11, 95)];
        assert_eq!(
            coalescing_candidates(&request, &[&wide], coalescing),
            [0usize; 0]
        );
        // Ranges without a known length do not coalesce
        let unknown = [ByteRange::Suffix(10)];
        assert_eq!(
            coalescing_candidates(&request, &[&unknown], coalescing),
            [0usize; 0]
        );
        // Overflowing range end does not coalesce or panic
        let overflow = [range(u64::MAX - 5, 10)];
        assert_eq!(
            coalescing_candidates(
                &request,
                &[&overflow],
                ReadCoalescing::new(u64::MAX, u64::MAX)
            ),
            [0usize; 0]
        );
    }

    #[test]
    fn coalesced_ranges_merges_splits_and_extracts() {
        let coalescing = ReadCoalescing::new(4, 20);
        // Out-of-order ranges: [10..14], [0..5], [30..35], [7..10]
        // Expected groups: [0..14] (len 14 <= 20), [30..35] (gap 16 > 4)
        let input = [range(10, 4), range(0, 5), range(30, 5), range(7, 3)];
        let plan = CoalescedRanges::plan(&input, coalescing).unwrap();
        assert_eq!(plan.fetch_ranges, vec![range(0, 14), range(30, 5)]);

        let data: Vec<u8> = (0u8..40).collect();
        let fetched = smallvec![
            CowBytes::from(data[0..14].to_vec()),
            CowBytes::from(data[30..35].to_vec()),
        ];
        let extracted = plan.extract(Some(fetched)).unwrap().unwrap();
        assert_eq!(extracted[0].as_ref(), &data[10..14]);
        assert_eq!(extracted[1].as_ref(), &data[0..5]);
        assert_eq!(extracted[2].as_ref(), &data[30..35]);
        assert_eq!(extracted[3].as_ref(), &data[7..10]);

        // Span cap splits contiguous ranges into separate fetch spans
        let wide = [range(0, 10), range(10, 10), range(20, 10)];
        let plan = CoalescedRanges::plan(&wide, ReadCoalescing::new(0, 20)).unwrap();
        assert_eq!(plan.fetch_ranges, vec![range(0, 20), range(20, 10)]);

        // If nothing merges, plan returns None
        let disjoint = [range(0, 5), range(100, 5)];
        assert!(CoalescedRanges::plan(&disjoint, coalescing).is_none());

        // Truncated fetched buffer returns Err cleanly
        let plan = CoalescedRanges::plan(&input, coalescing).unwrap();
        assert!(
            plan.extract(Some(smallvec![
                CowBytes::from(vec![0u8; 5]),
                CowBytes::from(vec![0u8; 5])
            ]))
            .is_err()
        );
    }

    #[test]
    fn group_fork_reads_splits_large_spans_and_handles_multi_range() {
        let src = ByteSource::external();
        let make_cand = |idx: usize, ranges: &[ByteRange]| ForkReadCandidate {
            candidate_idx: idx,
            resolved: ranges
                .iter()
                .map(|&r| src.resolve_range(r).unwrap())
                .collect(),
        };

        // Single-range candidates split cleanly at max_coalesced_bytes = 20
        let cands = vec![
            make_cand(0, &[range(20, 10)]),
            make_cand(1, &[range(0, 10)]),
            make_cand(2, &[range(10, 10)]),
            make_cand(3, &[range(30, 10)]),
        ];
        let groups = group_fork_reads(cands, ReadCoalescing::new(0, 20));
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].fetch_ranges.as_slice(), &[range(0, 20)]);
        assert_eq!(groups[0].member_count(), 2);
        assert_eq!(groups[1].fetch_ranges.as_slice(), &[range(20, 20)]);
        assert_eq!(groups[1].member_count(), 2);

        // Multi-range bridging candidate groups transitively
        let cands = vec![
            make_cand(0, &[range(0, 10)]),
            make_cand(1, &[range(11, 2), range(200, 5)]),
            make_cand(2, &[range(206, 5)]),
            make_cand(3, &[range(500, 5)]),
        ];
        let groups = group_fork_reads(cands, ReadCoalescing::new(2, 100));
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].member_count(), 3);
        assert_eq!(
            groups[0].fetch_ranges.as_slice(),
            &[range(0, 13), range(200, 11)]
        );
        assert_eq!(groups[1].member_count(), 1);
        assert_eq!(groups[1].fetch_ranges.as_slice(), &[range(500, 5)]);
    }
}
