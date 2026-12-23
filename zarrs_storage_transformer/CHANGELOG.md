# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial release
- Split from the `zarrs::array::storage_transformer` module of `zarrs` 0.24.0-dev
- Add the `sync` feature, gating `SyncStorageTransformerTraits`, `StorageTransformerTraits::into_sync` and the synchronous `StorageTransformerChain` methods
- Add the `prelude`, `sync_prelude`, and `async_prelude` modules for implementing storage transformers

### Changed
- Replace `StorageTransformerChain::create_metadatas` with `try_metadata`. It returns a `StorageTransformerCreateError` if a transformer has no Zarr V3 name.
- **Breaking**: Split the storage creation methods of `StorageTransformerTraits` into `SyncStorageTransformerTraits` and `AsyncStorageTransformerTraits`
  - Implementations opt in to each variant via `StorageTransformerTraits::{into_sync,into_async}`; a chain returns `StorageError::Unsupported` for an unsupported variant
  - A sync-only implementation no longer fails to compile when another crate enables the `async` feature
