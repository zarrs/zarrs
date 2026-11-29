# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased](https://github.com/zarrs/zarrs/compare/zarrs_filesystem-v0.3.14...HEAD)

### Added
- Add `WriteDurability` and `FilesystemStoreOptions::write_durability` to configure what a write guarantees after a power failure
  - `None` (default) leaves synchronisation to `flush`, `Ordered` calls `File::sync_data` before returning or renaming into place, and `Durable` also synchronises the directory holding the file after creating, renaming or erasing it, and the parent of each directory created or erased for it
- Write whole values (`set`, `set_payload`) atomically by default via unique sibling temporary files (`.<name>.<pid>.<counter>.zarrs.tmp`) and `rename`, configured with `FilesystemStoreOptions::write_atomicity`
  - `set_payload` uses vectored I/O (`write_vectored`) without concatenating parts
  - `list`, `list_prefix`, `list_dir`, and `size` exclude `.zarrs.tmp` temporary files, and `size` no longer panics if a file disappears concurrently
  - `set_partial_many` stays in place and non-atomic with the default `WriteAtomicity::WholeValues`; the opt-in `WriteAtomicity::All` stages it too, copying the value (`copy_file_range` on Linux, a reflink on btrfs/XFS), patching the copy and renaming it into place
    - Every partial write then copies the whole value: appending 64 KiB to a 64 MiB value took 28–99 ms on ext4, against 0.01–1.4 ms in place
- Implement `SyncWritableStorageTraits::flush` on `SyncFilesystemStore`, synchronising what `WriteDurability::{None,Ordered}` writes leave unsynchronised
  - On Linux, it calls `syncfs` on the filesystem holding the store (1024 × 4 KiB files: 6 ms, vs 1321 ms for `fdatasync` on each file on ext4); elsewhere, it synchronises each file and directory written since the last `flush`
- Implement `SyncWritableStorageTraits::write_hints` on `SyncFilesystemStore`
- Implement `SyncReadableStorageTraits::read_hints` on `SyncFilesystemStore` (coalescing 4 KiB gap / 1 MiB span, reporting `total_size` on partial reads)
- Implement `SyncReadableStorageTraits::get_partial_many_with_meta` on `SyncFilesystemStore` (returning `total_size` with no extra I/O on both normal/handle-cached and direct I/O paths)
- Implement `SyncWritableStorageTraits::set_multipart` on `SyncFilesystemStore` (when `direct_io` is disabled), staging parts into `.zarrs.tmp` files with vectored writes, arbitrary offset `patch` (`MultipartPatch::Anywhere`), configured durability, and atomic `rename` on `finish`

### Changed
- Rename `FilesystemStore` to `SyncFilesystemStore` and keep `FilesystemStore` as an alias
- **Breaking**: Bump `zarrs_storage` to 0.5.0
- **Breaking**: Bump MSRV to 1.92 (11 December, 2025)
- *Behavioural change*: `SyncFilesystemStore` no longer serialises operations on the same key
  - A read of a key concurrent with a write of that key is now undefined, which is aligned with the `zarrs` store expectations
- `SyncFilesystemStore` implements `get_partial` directly, rather than through `get_partial_many`
- Bump `itertools` to 0.15.0 and `lru` to 0.19.0

### Removed
- **Breaking**: Remove the `AtomicRenameStorageTraits` implementation on `SyncFilesystemStore` (superseded by built-in atomic writes)

### Fixed
- `SyncFilesystemStore::get_partial_many` returns an `InvalidByteRangeError` for a byte range beyond the end of the file, rather than allocating the requested length or reading from the start of the file (`Suffix`)
  - With direct I/O, such a byte range no longer panics or reads pages beyond the end of the file

## [0.3.14](https://github.com/zarrs/zarrs/releases/tag/zarrs_filesystem-v0.3.14) - 2026-10-13

### Fixed
- `FilesystemStore::set_partial_many` writes values in place instead of reading the whole value and rewriting it
  - Partial encoding of `sharding_indexed` arrays (`experimental_partial_encoding`) appended each inner chunk by rewriting the entire shard file

## [0.3.13](https://github.com/zarrs/zarrs/releases/tag/zarrs_filesystem-v0.3.13) - 2026-10-07

### Fixed
- Synchronize file contents and metadata after `set` and `set_partial_many`, returning synchronization errors instead of silently discarding write-back errors ([#462](https://github.com/zarrs/zarrs/issues/462))

## [0.3.12](https://github.com/zarrs/zarrs/releases/tag/zarrs_filesystem-v0.3.12) - 2026-07-23

### Added
- Implement `AtomicRenameStorageTraits` for `FilesystemStore`

### Changed
- Bump `zarrs_storage` to 0.4.5
- Increase the minimum supported Rust version to 1.87

## [0.3.11](https://github.com/zarrs/zarrs/releases/tag/zarrs_filesystem-v0.3.11) - 2026-07-21

### Added
- Add `FilesystemStoreOptions::file_handle_cache_size`: an opt-in least-recently-used cache of open file handles that are reused across partial reads, greatly reducing `open`/`stat`/`close` metadata operations (e.g. on Lustre/NFS) when reading many byte ranges from the same files

## [0.3.10](https://github.com/zarrs/zarrs/releases/tag/zarrs_filesystem-v0.3.10) - 2026-07-05

### Changed
- Bump `zarrs_storage` to 0.4.4

### Fixed
- Remove docs stating that a `FilesystemStore` cannot be created at a file `base_path`

## [0.3.9] - 2026-01-13

### Changed
- Use `FileExt::{read_exact_at,write_all_at}` for operations (via `positioned-io` crate)

## [0.3.8] - 2026-01-09

### Changed
- Use `FileExt::read_at` for DirectIO reads rather than calling `libc::pread` directly

## [0.3.7] - 2025-12-31

### Changed
- Remove `parking_lot` dependency (use `std::sync::RwLock` instead)

## [0.3.6] - 2025-12-26

### Fixed
- Improve read performance

## [0.3.5] - 2025-11-14

### Fixed
- Fix test compilation on non-linux platforms since 0.22.2 ([#300] by [@clbarnes])

[#300]: https://github.com/zarrs/zarrs/pull/300

## [0.3.4] - 2025-10-31

### Fixed
- Raise the MSRV from 1.77 to 1.82
  - 1.82 has been the true MSRV since 0.3.0

## [0.3.3] - 2025-10-30

### Changed
- Failed write operations on a read-only filesystem return a more specific `std::io::ErrorKind::PermissionDenied` or `ReadOnlyFilesystem` instead of `StorageError::ReadOnly`

### Fixed
- Avoid brittle read-only check on `FilesystemStore` initialisation
  - This could fail when initialising from multiple threads/processes

## [0.3.2] - 2025-10-07

### Fixed
- Fix compilation on 32-bit systems

## [0.3.1] - 2025-10-05

### Added
- Add direct I/O read support ([#249] by [@ilan-gold])

[#249]: https://github.com/zarrs/zarrs/pull/249

## [0.3.0] - 2025-09-18

### Changed
- **Breaking**: Bump `zarrs_storage` to 0.4.0

## [0.2.3] - 2025-06-16

## Changed
- Update URLs to point to new `zarrs` GitHub organisation

## [0.2.2] - 2025-05-04

### Changed
- Move integration tests into `tests/`

### Fixed
- Skip `direct_io` test on linux systems that do not support direct IO

## [0.2.1] - 2025-04-26

### Changed
- Bump `itertools` to 0.14
- Bump `derive_more` to 2.0.0
- Bump `thiserror` to 2.0.12
- Bump `zarrs_storage` to 0.3.3

### Fixed
- Fix `clippy::single_char_pattern` lint

## [0.2.0] - 2024-11-15

### Changed
 - Bump `zarrs_storage` to 0.3.0
 - **Breaking**: Bump MSRV to 1.77 (21 March, 2024)

## [0.1.0] - 2024-09-15

### Added
 - Split from the `zarrs_storage` crate

[0.3.9]: https://github.com/zarrs/zarrs/releases/tag/zarrs_filesystem-v0.3.9
[0.3.8]: https://github.com/zarrs/zarrs/releases/tag/zarrs_filesystem-v0.3.8
[0.3.7]: https://github.com/zarrs/zarrs/releases/tag/zarrs_filesystem-v0.3.7
[0.3.6]: https://github.com/zarrs/zarrs/releases/tag/zarrs_filesystem-v0.3.6
[0.3.5]: https://github.com/zarrs/zarrs/releases/tag/zarrs_filesystem-v0.3.5
[0.3.4]: https://github.com/zarrs/zarrs/releases/tag/zarrs_filesystem-v0.3.4
[0.3.3]: https://github.com/zarrs/zarrs/releases/tag/zarrs_filesystem-v0.3.3
[0.3.2]: https://github.com/zarrs/zarrs/releases/tag/zarrs_filesystem-v0.3.2
[0.3.1]: https://github.com/zarrs/zarrs/releases/tag/zarrs_filesystem-v0.3.1
[0.3.0]: https://github.com/zarrs/zarrs/releases/tag/zarrs_filesystem-v0.3.0
[0.2.3]: https://github.com/zarrs/zarrs/releases/tag/zarrs_filesystem-v0.2.3
[0.2.2]: https://github.com/LDeakin/zarrs/releases/tag/zarrs_filesystem-v0.2.2
[0.2.1]: https://github.com/LDeakin/zarrs/releases/tag/zarrs_filesystem-v0.2.1
[0.2.0]: https://github.com/LDeakin/zarrs/releases/tag/zarrs_filesystem-v0.2.0
[0.1.0]: https://github.com/LDeakin/zarrs/releases/tag/zarrs_filesystem-v0.1.0

[@ilan-gold]: https://github.com/ilan-gold
[@clbarnes]: https://github.com/clbarnes
