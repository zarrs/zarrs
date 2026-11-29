# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased](https://github.com/zarrs/zarrs/compare/zarrs_storage-v0.4.5...HEAD)

### Added
- Add `ByteRange::{checked_range,checked_range_usize}`, the range of a byte range within bytes of a given length, or `None` if it is out of bounds or overflows
- Implement `FromStr` for `StoreKey` and `StorePrefix`, preserving `TryFrom<&str>` support
- Add `PerformanceMetricsStorageAdapter::size_queries`, the number of key size requests
- Move `NodeName`, `NodeNameError`, `NodePath`, and `NodePathError` from `zarrs` into `zarrs_storage`
- Add `WritePayload` and `{Sync,Async}WritableStorageTraits::set_payload` for non-contiguous writes, forwarded by `StorageHandle` and all storage adapters
- Add `WriteHints`, `MultipartCapabilities`, `MultipartPatch`, and `{Sync,Async}WritableStorageTraits::write_hints`, forwarded by `StorageHandle` and all storage adapters
- Add `{Sync,Async}MultipartWriter` in `zarrs_storage::multipart` and defaulted `{Sync,Async}WritableStorageTraits::set_multipart`, forwarded by `StorageHandle` and all storage adapters (requiring `'static` on `SyncToAsyncSpawnBlocking` and `AsyncToSyncBlockOn` in writable adapter impls)
- Add `store_test::{store_multipart,async_store_multipart}`
- **Breaking**: Add `{Sync,Async}WritableStorageTraits::flush`, a durability barrier for the writes that have returned, forwarded by `StorageHandle` and all storage adapters
  - It has no default implementation, so that a store wrapping another cannot silently skip forwarding it; stores whose completed writes are already durable (e.g. object stores, `MemoryStore`) return `Ok(())`
  - The trait docs say which stores must make writes durable, forward, or return `Ok(())`
- Add `DeferredWriteStorageAdapter`, which stages writes in one store (e.g. `MemoryStore`) and applies them to another (e.g. an object store) on `flush`
  - Reads see staged writes immediately, and a failed `flush` keeps them for a retry
  - An asynchronous `flush` copies up to `with_flush_concurrency` keys at once (default 16)
- Add `ReadHints`, `ReadCoalescing`, and `{Sync,Async}ReadableStorageTraits::read_hints`, implemented on `MemoryStore` and forwarded by `StorageHandle` and all storage adapters
- Make `SyncBytesIterator` and `AsyncBytesIterator` public
- Add `ObjectVersion`, `PartialReadMeta`, `PartialReadOptions`, `StorageError::PreconditionFailed`, and defaulted `{Sync,Async}ReadableStorageTraits::get_partial_many_with_meta`, implemented on `MemoryStore` (reporting `total_size`) and forwarded by `StorageHandle` and all storage adapters

### Changed
- **Breaking**: Re-export `MaybeSend` and `MaybeSync` from the `maybe_send_sync` crate
  - They are marker traits rather than aliases of `Send` and `Sync`, so they cannot be added to trait objects (e.g. `dyn Trait + MaybeSend`)
  - They are no-ops only on single-threaded wasm targets (`wasm32-unknown-unknown`, `wasm32v1-none`, `wasm32-unknown-emscripten` and `wasm32-wasip2`, without `atomics`), and require `Send` and `Sync` on other targets such as `wasm32-wasip1` and `wasm32-wasip1-threads`
  - They are implemented for unsized types, matching `Send` and `Sync`
- **Breaking**: Async storage traits are `?Send` only on single-threaded wasm targets, rather than on every `wasm32` target
  - Implement them with `#[maybe_send_sync::async_trait]`, from a direct `maybe_send_sync` dependency with the `async_trait` feature
  - `AsyncMaybeBytesIterator` is a `LocalBoxStream` where `MaybeSend` does not require `Send`, so stores whose streams are not `Send` are supported there
- **Breaking**: Prefix synchronous storage traits and type aliases with `Sync` to match their `Async`-prefixed counterparts
  - Rename `{Readable,Writable,Listable,ReadableWritable,ReadableListable,ReadableWritableListable}Storage[Traits]` to `Sync*`, and `MaybeBytesIterator` to `SyncMaybeBytesIterator`
- **Breaking**: Unify `MemoryStore` and `AsyncMemoryStore`: `MemoryStore` now implements `Async{Readable,Writable,Listable}StorageTraits` behind the `async` feature, and `AsyncMemoryStore` is removed
- **Breaking**: `{Sync,Async}WritableStorageTraits::{set,set_partial}` and `OffsetBytesIterator` take `CowBytes` instead of `Bytes`, so stores can write borrowed data
  - Add the `cowbytes` dependency, re-exported as `zarrs_storage::CowBytes`
  - `{Sync,Async}WritableStorageTraits::set_partial_many` names the iterator lifetime, `fn set_partial_many<'a>(&'a self, ..., offset_values: OffsetBytesIterator<'a>)`
- **Breaking**: Bump MSRV to 1.92 (11 December, 2025)
- Improve `MemoryStore` performance
  - Use `std::sync::RwLock` to allow concurrent reads
  - Convert values and drop replaced or erased values outside the lock in `MemoryStore::{set,erase}`
  - Clone keys only for new entries in sync `set` and use a single lookup in async `set`
  - Acquire the lock and resolve the key once per `set_partial_many` call rather than once per offset
  - Avoid a redundant copy in `set`
  - Move child prefixes into the `list_dir` result without cloning them
- `MemoryStore` and `StorageHandle` implement `get_partial` directly, rather than through `get_partial_many` (which allocates an iterator of byte ranges and of values)
- Avoid copying partially written values in `UsageLogStorageAdapter::set_partial_many`
- Reserve capacity for byte-range extraction, concatenation, and sync/async adapter result collections
- Move byte range types and extraction utilities into the `zarrs_byte_range` crate, re-exported as `zarrs_storage::byte_range`
- Bump `itertools` to 0.15.0
- Remove the `unsafe_cell_slice` dependency

### Fixed
- `MaybeSend` and `MaybeSync` are the same traits as `zarrs_plugin::{MaybeSend,MaybeSync}` on `wasm32`, rather than distinct traits
- `extract_byte_ranges` and `extract_byte_ranges_concat` return an `InvalidByteRangeError` rather than panicking for a byte range whose end overflows
- `MemoryStore::get_partial_many` returns an `InvalidByteRangeError` rather than panicking for a suffix longer than the value, a start beyond its end, or an end that overflows
- Clamp `StorageValueIO` reads at the end of a value instead of requesting an out-of-bounds byte range
- `PerformanceMetricsStorageAdapter` counts async erase operations, and `reset` resets `keys_erased`
- Make sync and async `UsageLogStorageAdapter` output consistent and fix malformed sync `erase_many` log messages
- Fix compilation of the storage adapter tests in default all-targets checks

### Removed
- **Breaking**: Remove `AtomicWriteStorageAdapter` and `AtomicRenameStorageTraits` in favour of store-native atomic writes (e.g. `SyncFilesystemStore` atomic writes enabled by default)

## [0.4.5](https://github.com/zarrs/zarrs/releases/tag/zarrs_storage-v0.4.5) - 2026-07-23

### Added
- Add `AtomicWriteStorageAdapter` and `AtomicRenameStorageTraits`
- Add `AsyncMemoryStore`

## [0.4.4](https://github.com/zarrs/zarrs/releases/tag/zarrs_storage-v0.4.4) - 2026-07-05

### Added
- Add `StoreKey::root()`

### Changed
- Allow empty `StoreKey`

## [0.4.3] - 2026-03-03

### Fixed
- `MemoryStore`: avoid unnecessary value cloning in `get` and `get_partial_many`

## [0.4.2] - 2026-01-13

### Added
- Add `test::[async_]store_list_size` to check size aggregation methods return expected values for uncompressed stores

### Fixed
- Move size aggregation tests out of `test::[async_]store_list`, as these are not applicable to stores that compress data (e.g. `zarrs_zip`)

## [0.4.1] - 2025-12-31

### Fixed
- Replace use of removed `doc_auto_cfg` feature with `doc_cfg` (fixes `docs.rs` build)
- Remove unused `parking_lot` dependency

## [0.4.0] - 2025-09-18

### Added
- Implement `Clone` for `Error` structs
- Add `MaybeSend`/`MaybeSync` for WASM compatibility ([#245] by [@keller-mark])
- Add missing `AsyncReadableWritableStorage`
- Add `[Async]MaybeBytesIterator`
- Add `OffsetBytesIterator`
- Add `[Async]ReadableStorageTraits::get_partial`
- Add `[Async]WritableStorageTraits::set_partial`
- Add `SyncToAsyncStorageAdapter` and the `SyncToAsyncSpawnBlocking` trait

### Changed
- **Breaking**: Increase MSRV to 1.82
- **Breaking**: Add upcasting methods to storage traits (`readable()`, `writable()`, etc.)
- **Breaking**: Change `byte_ranges: &[ByteRange]` parameter to `byte_ranges: ByteRangeIterator` for
  - `extract_byte_ranges[{_concat,_read_seek}]`
- **Breaking**: Rename `[Async]ReadableStorageTraits::get_partial_values` to `get_partial_many`
  - Change parameter `byte_ranges: &[ByteRange]` to `byte_ranges: ByteRangeIterator`
  - Change return value to an `[Async]MaybeBytesIterator`
- **Breaking**: Rename `[Async]WritableStorageTraits::set_partial_values` to `set_partial_many` and `[async_]store_set_partial_values` to `[async_]store_set_partial_many`
  - Change parameter `key_offset_values: &[StoreKeyOffsetValue]` to `key: &StoreKey` and `offset_values: OffsetBytesIterator`
- **Breaking**: Rename `[Async]WritableStorageTraits::erase_values` to `erase_many`
- **Breaking**: Add `[Async]WritableStorageTraits::supports_set_partial`
- **Breaking**: Add `[Async]ReadableStorageTraits::supports_get_partial`
- Optimise `MemoryStore`

### Removed
- **Breaking**: Remove `extract_byte_ranges_unchecked`
- **Breaking**: Remove `extract_byte_ranges_concat_unchecked`
- **Breaking**: Remove `extract_byte_ranges_read`, no longer needed by `zarrs_zip`
- **Breaking**: Remove `StoreKeyRange`
- **Breaking**: Remove `StoreKeyOffsetValue`
- **Breaking**: Remove `[Async]ReadableStorageTraits::get_partial_values_batched_by_key`

[#245]: https://github.com/zarrs/zarrs/pull/245

## [0.3.4] - 2025-05-16

### Changed
- Update URLs to point to new `zarrs` GitHub organisation

## [0.3.3] - 2025-04-26

### Added
- Add additional tests

### Changed
- auto derive storage traits for Arc stores

## [0.3.2] - 2025-03-10

### Changed
- Bump `derive_more` to 2.0.0
- Bump `thiserror` to 2.0.12
- Fix clippy lints

## [0.3.1] - 2025-01-10

### Changed
- Bump `itertools` to 0.14

### Fixed
- Fix `unsafe_op_in_unsafe_fn` in lint

## [0.3.0] - 2024-11-15

### Added
 - Add `ByteRange::new` and `From` for `RangeBounds<u64>`
 - Add `PerformanceMetricsStorageAdapter::{keys_erased,reset}()`
 - Implement `Ord` and `PartialOrd` for `ByteRange`

### Changed
 - Bump `unsafe_cell_slice` to 0.2.0
 - **Breaking**: Change `ByteRange::FromEnd` to `ByteRange::Suffix`
 - **Breaking**: implement `AsyncReadableWritableStorageTraits` for `T: AsyncReadableStorageTraits + AsyncWritableStorageTraits`
 - **Breaking**: Bump MSRV to 1.77 (21 March, 2024)
 - **Breaking**: Rename `StoreKeyStartValue` to `StoreKeyOffsetValue`
   - Adds `offset` method and removes `start` and `end`
 - Count missing values as reads in `PerformanceMetricsStorageAdapter`
 - Print value lengths rather than values in `UsageLogStorageAdapter::set_partial_values()`

### Removed
 - **Breaking**: Remove `ByteRange::offset()`

## [0.2.2] - 2024-10-17

### Changed
 - Validate that chunk keys do not contain '//'

### Fixed
 - Fix new clippy warnings

## [0.2.1] - 2024-09-22

### Added
 - Add `storage_adapter::usage_log::UsageLogStorageAdapter`
 - Add `storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter`

## [0.2.0] - 2024-09-15

### Changed
 - Remove unused code related to store plugins
 - **Breaking**: Move filesystem/http/zip store implementations into separate crates:
   - `zarrs_filesystem`
   - `zarrs_http`
   - `zarrs_zip`

### Removed
 - **Breaking**: remove `http` and `zip` features

## [0.1.2] - 2024-09-03

### Changed
 - Use `doc_auto_cfg` on [docs.rs](https://docs.rs/)

## [0.1.1] - 2024-09-03

### Changed
 - Build with all features on [docs.rs](https://docs.rs/)

## [0.1.0] - 2024-09-02

### Added
 - Initial release
 - Split from the `storage` module of `zarrs` 0.17.0-dev

[0.4.3]: https://github.com/zarrs/zarrs/releases/tag/zarrs_storage-v0.4.3
[0.4.2]: https://github.com/zarrs/zarrs/releases/tag/zarrs_storage-v0.4.2
[0.4.1]: https://github.com/zarrs/zarrs/releases/tag/zarrs_storage-v0.4.1
[0.4.0]: https://github.com/zarrs/zarrs/releases/tag/zarrs_storage-v0.4.0
[0.3.4]: https://github.com/zarrs/zarrs/releases/tag/zarrs_storage-v0.3.4
[0.3.3]: https://github.com/LDeakin/zarrs/releases/tag/zarrs_storage-v0.3.3
[0.3.2]: https://github.com/LDeakin/zarrs/releases/tag/zarrs_storage-v0.3.2
[0.3.1]: https://github.com/LDeakin/zarrs/releases/tag/zarrs_storage-v0.3.1
[0.3.0]: https://github.com/LDeakin/zarrs/releases/tag/zarrs_storage-v0.3.0
[0.2.2]: https://github.com/LDeakin/zarrs/releases/tag/zarrs_storage-v0.2.2
[0.2.1]: https://github.com/LDeakin/zarrs/releases/tag/zarrs_storage-v0.2.1
[0.2.0]: https://github.com/LDeakin/zarrs/releases/tag/zarrs_storage-v0.2.0
[0.1.2]: https://github.com/LDeakin/zarrs/releases/tag/zarrs_storage-v0.1.2
[0.1.1]: https://github.com/LDeakin/zarrs/releases/tag/zarrs_storage-v0.1.1
[0.1.0]: https://github.com/LDeakin/zarrs/releases/tag/zarrs_storage-v0.1.0

[@keller-mark]: https://github.com/keller-mark
