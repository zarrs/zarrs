# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Add `ChunkKeyEncodingError`
- Add `ChunkKeyEncodingCreateError` for chunk key encoding creation failures
- Add `ChunkKeyEncodingTraits::encode_into`, which appends a chunk key to a string so a store key can be built in one allocation
- Add the `prelude` module for implementing chunk key encodings

### Changed
- **Breaking change.** `ChunkKeyEncoding` is an `Arc<dyn ChunkKeyEncodingTraits>` alias. Pass an existing `Arc<ConcreteEncoding>` directly or import `ChunkKeyEncodingExt` to call `ChunkKeyEncoding::new(encoding)` and `ChunkKeyEncoding::from_metadata`.
  - Use `ExtensionName::name_v3()` and `ChunkKeyEncodingTraits::configuration()` to read the components previously returned by `metadata()`.
- **Breaking**: `ChunkKeyEncodingTraits::encode` returns a `Result<String, ChunkKeyEncodingError>` instead of a `StoreKey`
  - The returned key is relative to the array path and is validated when combined with it, rather than being wrapped unvalidated
- **Breaking**: Chunk key encoding creation (`ChunkKeyEncoding::from_metadata`, `ChunkKeyEncodingTraits::create`, `ChunkKeyEncoding[Runtime]Plugin`) returns `ChunkKeyEncodingCreateError` rather than `PluginCreateError`
- **Breaking**: Bump MSRV to 1.92 (11 December, 2025)
- **Breaking**: Bump `zarrs_plugin` to 0.5.0
- Bump `zarrs_metadata` to 0.7.6
- Add the `serde_json` dependency

### Removed
- **Breaking**: Remove the `zarrs_storage` dependency

## [0.2.0] - 2026-02-02

### Changed
- **Breaking**: Add `create()` method to `ChunkKeyEncodingTraits` trait
- **Breaking**: Remove `create_fn` parameter from `ChunkKeyEncodingPlugin::new()` and add `T: ChunkKeyEncodingTraits` bound

## [0.1.0] - 2026-01-14

### Added
- Split from the `zarrs::array::chunk_key_encoding` module of `zarrs` 0.23.0-beta.5

[unreleased]: https://github.com/zarrs/zarrs/compare/zarrs_chunk_key_encoding-v0.2.0...HEAD
[0.2.0]: https://github.com/zarrs/zarrs/releases/tag/zarrs_chunk_key_encoding-v0.2.0
[0.1.0]: https://github.com/zarrs/zarrs/releases/tag/zarrs_chunk_key_encoding-v0.1.0
