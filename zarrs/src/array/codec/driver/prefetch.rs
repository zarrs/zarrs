//! Per-drive speculative header/footer prefetch window and conditional `if_match` read state.

#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Duration;

use smallvec::SmallVec;
use zarrs_codec::plan::{ByteSource, Reads, ResolvedRange};
use zarrs_codec::{CodecError, CowBytes};
use zarrs_storage::byte_range::{ByteRange, InvalidByteRangeError};
use zarrs_storage::{Bytes, ObjectVersion, PartialReadMeta, PartialReadOptions, ReadHints};

use super::{ExternalFetch, attach_total_size, finish_many, finish_many_plain};

/// Direction of a speculative metadata prefetch.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum PrefetchKind {
    /// Leading read (`ByteRange::FromStart(0, Some(len))`).
    Prefix,
    /// Trailing read (`ByteRange::Suffix(len)`).
    Suffix,
}

/// Widened range plan for a speculative header or footer prefetch.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) struct PrefetchPlan {
    pub(super) kind: PrefetchKind,
    pub(super) requested_len: u64,
    pub(super) fetch_len: u64,
    pub(super) fetch_range: ByteRange,
    pub(super) original_range: ByteRange,
}

/// A contiguous cached slice `[start, start + bytes.len())` of the root external object.
#[derive(Clone, Debug)]
pub(super) struct PrefetchedWindow {
    start: u64,
    total_size: Option<u64>,
    bytes: Bytes,
}

impl PrefetchedWindow {
    /// Return the known total length of the root external object, if available.
    pub(super) fn total_size(&self) -> Option<u64> {
        self.total_size
    }

    /// Return the exclusive end offset of this cached window.
    fn end(&self) -> u64 {
        self.start.saturating_add(self.bytes.len() as u64)
    }

    /// Return a zero-copy slice of `range` if it is completely covered by this cached window.
    pub(super) fn try_slice(&self, range: ByteRange) -> Option<CowBytes<'static>> {
        match range {
            ByteRange::FromStart(offset, Some(len)) => {
                let end = offset.checked_add(len)?;
                if offset < self.start || end > self.end() {
                    return None;
                }
                let rel_start = usize::try_from(offset - self.start).ok()?;
                let rel_end = usize::try_from(end - self.start).ok()?;
                Some(CowBytes::Shared(self.bytes.slice(rel_start..rel_end)))
            }
            ByteRange::FromStart(offset, None) => {
                let total = self.total_size?;
                if self.end() != total || offset < self.start || offset > total {
                    return None;
                }
                let rel_start = usize::try_from(offset - self.start).ok()?;
                Some(CowBytes::Shared(self.bytes.slice(rel_start..)))
            }
            ByteRange::Suffix(len) => {
                let total = self.total_size?;
                if self.end() != total || len > self.bytes.len() as u64 {
                    return None;
                }
                let len_usize = usize::try_from(len).ok()?;
                let rel_start = self.bytes.len() - len_usize;
                Some(CowBytes::Shared(self.bytes.slice(rel_start..)))
            }
        }
    }

    /// Resolve a [`ResolvedRange`] from this cached window if its external range is covered.
    pub(super) fn try_resolve(
        &self,
        resolved: &ResolvedRange,
    ) -> Result<Option<CowBytes<'static>>, CodecError> {
        let Some(raw) = self.try_slice(resolved.external_range()) else {
            return Ok(None);
        };
        Ok(Some(resolved.finish(raw)?))
    }

    /// Return `true` if every external range in `resolved` is covered by this cached window.
    pub(super) fn covers_all(&self, resolved: &[ResolvedRange]) -> bool {
        resolved
            .iter()
            .all(|r| self.try_slice(r.external_range()).is_some())
    }
}

/// Per-drive state tracking speculative prefetching and conditional `if_match` snapshot pinning.
///
/// Mutated only on the sequential root loop before any fork; shared immutably across fork children
/// with zero lock overhead.
#[derive(Debug, Default)]
pub(super) struct DriveState {
    prefetch_bytes: Option<u64>,
    supports_conditional_read: bool,
    attempted_initial_read: bool,
    prefetched: Option<PrefetchedWindow>,
    pinned_version: Option<ObjectVersion>,
    /// Observed storage request duration in nanoseconds (`0` = not yet measured).
    ///
    /// Used on native targets to decide adaptively whether synchronous fork reads should use the
    /// shared I/O thread pool or remain inline on calling/Rayon threads.
    #[cfg(not(target_arch = "wasm32"))]
    measured_io_ns: AtomicU64,
}

impl DriveState {
    /// Construct a new [`DriveState`] from the storage handle's [`ReadHints`].
    pub(super) fn new(hints: ReadHints) -> Self {
        Self {
            prefetch_bytes: hints.prefetch_bytes.filter(|&n| n > 0),
            supports_conditional_read: hints.supports_conditional_read,
            attempted_initial_read: false,
            prefetched: None,
            pinned_version: None,
            #[cfg(not(target_arch = "wasm32"))]
            measured_io_ns: AtomicU64::new(0),
        }
    }

    /// Seed this [`DriveState`] with a previously measured storage request duration in nanoseconds
    /// (`0` leaves it unmeasured).
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn with_measured_io_ns(self, ns: u64) -> Self {
        self.measured_io_ns.store(ns, Ordering::Relaxed);
        self
    }

    /// Return the measured storage request duration in nanoseconds, if at least one external read
    /// has been timed on this drive.
    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(super) fn measured_io_ns(&self) -> Option<u64> {
        let ns = self.measured_io_ns.load(Ordering::Relaxed);
        (ns > 0).then_some(ns)
    }

    /// Record the duration of a synchronous external storage request (the first sample wins).
    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(super) fn record_io_duration(&self, elapsed: Duration) {
        let sample = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX).max(1);
        let _ =
            self.measured_io_ns
                .compare_exchange(0, sample, Ordering::Relaxed, Ordering::Relaxed);
    }

    /// Returns `true` when neither prefetching nor conditional reads are enabled for this drive.
    pub(super) fn is_inactive(&self) -> bool {
        self.prefetch_bytes.is_none() && !self.supports_conditional_read
    }

    /// Return the pinned version token to pass as `if_match`, if one was captured.
    pub(super) fn if_match(&self) -> Option<&ObjectVersion> {
        self.pinned_version.as_ref()
    }

    /// Return [`PartialReadOptions`] carrying the pinned `if_match` token, if any.
    pub(super) fn read_options(&self) -> PartialReadOptions<'_> {
        PartialReadOptions::default().with_if_match(self.pinned_version.as_ref())
    }

    /// Returns `true` if every resolved range in `resolved` can be served from the prefetched
    /// window without hitting storage.
    pub(super) fn covers_all_resolved(&self, resolved: &[ResolvedRange]) -> bool {
        self.prefetched
            .as_ref()
            .is_some_and(|w| w.covers_all(resolved))
    }

    /// Returns `true` if this drive should fetch metadata on its initial read to capture an
    /// `ObjectVersion` for subsequent conditional reads.
    pub(super) fn should_capture_version(&self) -> bool {
        !self.attempted_initial_read
            && self.supports_conditional_read
            && self.pinned_version.is_none()
    }

    /// Plan a widened speculative prefetch for an initial single-range header/footer read.
    pub(super) fn plan_initial_prefetch(&self, range: ByteRange) -> Option<PrefetchPlan> {
        if self.attempted_initial_read || self.prefetched.is_some() {
            return None;
        }
        let extra = self.prefetch_bytes?;
        match range {
            ByteRange::Suffix(req_len) if req_len > 0 => {
                let fetch_len = req_len.saturating_add(extra);
                Some(PrefetchPlan {
                    kind: PrefetchKind::Suffix,
                    requested_len: req_len,
                    fetch_len,
                    fetch_range: ByteRange::Suffix(fetch_len),
                    original_range: range,
                })
            }
            ByteRange::FromStart(0, Some(req_len)) if req_len > 0 => {
                let fetch_len = req_len.saturating_add(extra);
                Some(PrefetchPlan {
                    kind: PrefetchKind::Prefix,
                    requested_len: req_len,
                    fetch_len,
                    fetch_range: ByteRange::FromStart(0, Some(fetch_len)),
                    original_range: range,
                })
            }
            ByteRange::FromStart(..) | ByteRange::Suffix(_) => None,
        }
    }

    /// Record metadata observed from a storage read, pinning the object's version on the first
    /// successful read if conditional reads are supported.
    pub(super) fn record_meta(&mut self, meta: &PartialReadMeta) {
        self.attempted_initial_read = true;
        if self.supports_conditional_read && self.pinned_version.is_none() {
            self.pinned_version.clone_from(&meta.version);
        }
    }

    /// Mark that the initial read has completed (e.g. key missing or unprefetched).
    pub(super) fn mark_initial_read_done(&mut self) {
        self.attempted_initial_read = true;
    }

    /// Finish a speculative prefetch fetch, populating `self.prefetched` and returning the sliced
    /// requested range together with any known root object `total_size`.
    pub(super) fn finish_prefetch(
        &mut self,
        plan: PrefetchPlan,
        raw: CowBytes<'_>,
        meta: &PartialReadMeta,
        was_full_fallback: bool,
    ) -> Result<(CowBytes<'static>, Option<u64>), CodecError> {
        self.record_meta(meta);
        let buf: Bytes = match raw {
            CowBytes::Shared(b) => b,
            CowBytes::Borrowed(b) => Bytes::copy_from_slice(b),
        };
        let buf_len = buf.len() as u64;
        if buf_len < plan.requested_len {
            let reported_len = meta.total_size.unwrap_or(buf_len);
            return Err(CodecError::InvalidByteRangeError(
                InvalidByteRangeError::new(plan.original_range, reported_len),
            ));
        }
        let req_usize = usize::try_from(plan.requested_len)
            .map_err(|_| CodecError::from("prefetched byte range length overflows usize"))?;
        let (window_start, total_size, req_slice) = if was_full_fallback {
            let total = meta.total_size.unwrap_or(buf_len);
            let slice = match plan.kind {
                PrefetchKind::Prefix => buf.slice(..req_usize),
                PrefetchKind::Suffix => buf.slice(buf.len() - req_usize..),
            };
            (Some(0), Some(total), slice)
        } else {
            match plan.kind {
                PrefetchKind::Prefix => {
                    let total = meta
                        .total_size
                        .or_else(|| (buf_len < plan.fetch_len).then_some(buf_len));
                    let slice = buf.slice(..req_usize);
                    (Some(0), total, slice)
                }
                PrefetchKind::Suffix => {
                    let total = meta
                        .total_size
                        .or_else(|| (buf_len < plan.fetch_len).then_some(buf_len));
                    let start = total.and_then(|t| t.checked_sub(buf_len));
                    let slice = buf.slice(buf.len() - req_usize..);
                    (start, total, slice)
                }
            }
        };
        if let Some(start) = window_start {
            self.prefetched = Some(PrefetchedWindow {
                start,
                total_size,
                bytes: buf,
            });
        }
        Ok((CowBytes::Shared(req_slice), total_size))
    }

    /// Attempt to satisfy `fetch` entirely from `self.prefetched` without performing storage I/O.
    pub(super) fn try_serve_fetch<'a>(
        &self,
        fetch: &ExternalFetch<'_>,
        size_source: Option<&ByteSource<'a>>,
    ) -> Result<Option<Reads<'a>>, CodecError> {
        let Some(window) = &self.prefetched else {
            return Ok(None);
        };
        if size_source.is_some() && window.total_size().is_none() {
            return Ok(None);
        }
        let reads = match fetch {
            ExternalFetch::SizeOnly => {
                let (Some(src), Some(total)) = (size_source, window.total_size()) else {
                    return Ok(None);
                };
                return Ok(Some(Reads::present_with_size(
                    SmallVec::new(),
                    Some(src.resolve_total_size(total)?),
                )));
            }
            ExternalFetch::Single(resolved) => {
                let Some(slice) = window.try_resolve(resolved)? else {
                    return Ok(None);
                };
                Reads::present(SmallVec::from_buf([slice]))
            }
            ExternalFetch::ManyPlain(ranges) | ExternalFetch::CoalescedPlain { ranges, .. } => {
                let mut raw = Vec::with_capacity(ranges.len());
                for &r in *ranges {
                    let Some(slice) = window.try_slice(r) else {
                        return Ok(None);
                    };
                    raw.push(slice);
                }
                finish_many_plain(ranges, Some(raw))?
            }
            ExternalFetch::Many { resolved, .. } | ExternalFetch::Coalesced { resolved, .. } => {
                let mut raw = Vec::with_capacity(resolved.len());
                for r in resolved {
                    let Some(slice) = window.try_slice(r.external_range()) else {
                        return Ok(None);
                    };
                    raw.push(slice);
                }
                finish_many(resolved, Some(raw))?
            }
        };
        if let Some(src) = size_source {
            Ok(Some(attach_total_size(reads, src, window.total_size())?))
        } else {
            Ok(Some(reads))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_prefetch_full_and_partial_windows() {
        let hints = ReadHints::default()
            .with_prefetch_bytes(Some(64))
            .with_supports_conditional_read(true);
        let mut state = DriveState::new(hints);
        let plan = state
            .plan_initial_prefetch(ByteRange::Suffix(16))
            .expect("suffix prefetch planned");
        assert_eq!(plan.fetch_range, ByteRange::Suffix(80));

        // Clamped suffix read on a 40-byte object without explicit total_size infers total_size = 40.
        let data: Vec<u8> = (0..40).collect();
        let meta = PartialReadMeta::default().with_version(Some(ObjectVersion::new("v1")));
        let (req, total) = state
            .finish_prefetch(plan, CowBytes::from(data.clone()), &meta, false)
            .unwrap();
        assert_eq!(req.as_ref(), &data[24..40]);
        assert_eq!(total, Some(40));
        assert_eq!(state.if_match().map(ObjectVersion::as_str), Some("v1"));
        let window = state.prefetched.as_ref().unwrap();
        assert_eq!(
            window
                .try_slice(ByteRange::FromStart(0, Some(10)))
                .unwrap()
                .as_ref(),
            &data[0..10]
        );
        assert_eq!(
            window
                .try_slice(ByteRange::FromStart(10, None))
                .unwrap()
                .as_ref(),
            &data[10..40]
        );
        assert_eq!(
            window.try_slice(ByteRange::Suffix(5)).unwrap().as_ref(),
            &data[35..40]
        );
        // Subsequent prefetch is suppressed once initial read has happened.
        assert!(state.plan_initial_prefetch(ByteRange::Suffix(8)).is_none());

        // Partial tail window on a 200-byte object with total_size = Some(200).
        let mut state2 = DriveState::new(hints);
        let plan2 = state2.plan_initial_prefetch(ByteRange::Suffix(16)).unwrap();
        let tail: Vec<u8> = (120..200).collect();
        let meta2 = PartialReadMeta::default().with_total_size(Some(200));
        let (req2, total2) = state2
            .finish_prefetch(plan2, CowBytes::from(tail.clone()), &meta2, false)
            .unwrap();
        assert_eq!(req2.as_ref(), &tail[64..80]);
        assert_eq!(total2, Some(200));
        let w2 = state2.prefetched.as_ref().unwrap();
        assert!(w2.try_slice(ByteRange::FromStart(0, Some(10))).is_none());
        assert!(w2.try_slice(ByteRange::FromStart(119, Some(2))).is_none());
        assert_eq!(
            w2.try_slice(ByteRange::FromStart(120, Some(10)))
                .unwrap()
                .as_ref(),
            &tail[0..10]
        );
    }

    #[test]
    fn prefix_prefetch_and_fallback_and_short_object_error() {
        let hints = ReadHints::default().with_prefetch_bytes(Some(32));
        let mut state = DriveState::new(hints);
        let plan = state
            .plan_initial_prefetch(ByteRange::FromStart(0, Some(8)))
            .unwrap();
        assert_eq!(plan.fetch_range, ByteRange::FromStart(0, Some(40)));

        // Full fallback on a 20-byte object covers [0..20).
        let data: Vec<u8> = (0..20).collect();
        let (req, total) = state
            .finish_prefetch(
                plan,
                CowBytes::from(data.clone()),
                &PartialReadMeta::default(),
                true,
            )
            .unwrap();
        assert_eq!(req.as_ref(), &data[0..8]);
        assert_eq!(total, Some(20));
        assert_eq!(
            state
                .prefetched
                .as_ref()
                .unwrap()
                .try_slice(ByteRange::FromStart(8, Some(12)))
                .unwrap()
                .as_ref(),
            &data[8..20]
        );

        // Object shorter than requested_len returns InvalidByteRangeError.
        let mut short_state = DriveState::new(hints);
        let short_plan = short_state
            .plan_initial_prefetch(ByteRange::Suffix(16))
            .unwrap();
        let err = short_state
            .finish_prefetch(
                short_plan,
                CowBytes::from(vec![1u8; 8]),
                &PartialReadMeta::default(),
                true,
            )
            .unwrap_err();
        assert!(matches!(err, CodecError::InvalidByteRangeError(_)));
    }
}
