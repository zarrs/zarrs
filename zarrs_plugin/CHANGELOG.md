# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- **Breaking**: Re-export `MaybeSend` and `MaybeSync` from the `maybe_send_sync` crate
  - They are marker traits rather than aliases of `Send` and `Sync`, so they cannot be added to trait objects (e.g. `dyn Trait + MaybeSend`)
  - They are no-ops only on single-threaded wasm targets (`wasm32-unknown-unknown`, `wasm32v1-none`, `wasm32-unknown-emscripten` and `wasm32-wasip2`, without `atomics`), and require `Send` and `Sync` on other targets such as `wasm32-wasip1` and `wasm32-wasip1-threads`
  - They are implemented for unsized types, matching `Send` and `Sync`
- **Breaking**: Add the required `TError` generic and the `TMatch` generic (defaulting to `str`) to `[Runtime]Plugin[2]`, so plugins return the creation error of their extension point and can match on other than a name

### Removed
- **Breaking**: Remove `PluginCreateError`, `PluginUnsupportedError` and `PluginConfigurationInvalidError`, superseded by the creation error of each extension point (e.g. `zarrs_codec::CodecCreateError`)
- **Breaking**: Remove `ExtensionType` and the `ExtensionType{ChunkGrid,ChunkKeyEncoding,Codec,DataType,StorageTransformer}` marker structs
- Remove the `serde_json` and `thiserror` dependencies

### Fixed
- `RuntimeRegistry::with_plugins` releases its read lock before invoking the closure, so plugin factories can register or create nested extensions without deadlocking

## [0.4.1] - 2026-02-02

### Added
- Implement `From<Arc<serde_json::Error>>` for `PluginCreateError`
- Change to Rust 2024 edition

## [0.4.0] - 2026-01-13

### Added
- Add `ExtensionName` and `ExtensionNameStatic` traits
- Add `ExtensionAliases{V2,V3}` traits with blanket implementations
- Add `PluginConfigurationInvalidError` replacing `PluginMetadataInvalidError`

### Changed
- **Breaking**: Rename `ZarrVersion` to `ZarrVersionTraits`
- **Breaking**: Rename `ZarrVersions` to `ZarrVersion`
- **Breaking**: Remove simple form  `impl_extension_aliases!`, explicitly use `v3:` and `v2:` prefixes
- **Breaking** Revise `PluginCreateError::NameInvalid` enum
  - Add `NameInvalid` variant
  - Replace `MetadataInvalid` with `ConfigurationInvalid`

### Removed
- **Breaking**: Remove `PluginMetadataInvalidError`
- **Breaking**: Remove `ExtensionIdentifier`
- **Breaking**: Remove `ExtensionAliases::{default_name,set_default_name}()`
- **Breaking**: Remove `[Runtime]Plugin[2]::identifier()` method
- **Breaking**: Remove `[Runtime]Plugin[2]::default_name()` method

## [0.3.1] - 2026-01-09

### Fixed
- Use `paste` re-export in the `impl_extension_aliases` macro

## [0.3.0] - 2025-12-31

### Added
- Add `Plugin::default_name()` method
- Add `ExtensionAliasesConfig` struct for per-extension alias configuration
- Add `ExtensionAliases<V>` trait for version-specific alias handling
- Add `ExtensionIdentifier` trait for extensions with unique identifiers
- Add `ZarrVersions` enum with `V2` and `V3` variants
- Implement `From<ZarrVersion2>` and `From<ZarrVersion3>` for `ZarrVersions`
- Add `ExtensionType*` and `ZarrVersion{2,3}` types (moved from `zarrs_registry`)
- Add `RuntimePlugin[2]`, `RuntimeRegistry`, and `RegistrationHandle` for runtime plugin registration

### Changed
- **Breaking**: `Plugin[2]::new()` now takes a `default_name_fn` parameter
- **Breaking**: `Plugin[2]::match_name()` now takes a `ZarrVersions` parameter
- **Breaking**: Bump MSRV to 1.88

## [0.2.3] - 2025-12-26

### Added
- Add `Plugin2` for plugins with two input parameters

### Changed
- Bump `zarrs_plugin` to 0.2.3

## [0.2.2] - 2025-09-18

### Added
- Implement `Clone` for `Error` structs
- Add `MaybeSend`/`MaybeSync` for WASM compatibility in dependent crates ([#245] by [@keller-mark])

[#245]: https://github.com/zarrs/zarrs/pull/245

## [0.2.1] - 2025-05-16

### Added
- Add licence info to crate root docs

### Changed
- Update URLs to point to new `zarrs` GitHub organisation

## [0.2.0] - 2025-04-26

### Added
- Add additional tests

### Changed
- Bump `thiserror` to 2.0.12
- **Breaking**: `PluginUnsupportedError` no longer has a `configuration` parameter
- **Breaking**: `PluginMetadataInvalidError` now uses a `String` representation of metadata

### Removed
- Dependency on `zarrs_metadata`

### Fixed
- Broken Zarr spec URLs

## [0.1.0] - 2025-03-02

### Added
 - Initial release
 - Split from the `plugin` module of `zarrs` 0.20.0-dev

[unreleased]: https://github.com/zarrs/zarrs/compare/zarrs_plugin-v0.4.1...HEAD
[0.4.1]: https://github.com/zarrs/zarrs/releases/tag/zarrs_plugin-v0.4.1
[0.4.0]: https://github.com/zarrs/zarrs/releases/tag/zarrs_plugin-v0.4.0
[0.3.1]: https://github.com/zarrs/zarrs/releases/tag/zarrs_plugin-v0.3.1
[0.3.0]: https://github.com/zarrs/zarrs/releases/tag/zarrs_plugin-v0.3.0
[0.2.3]: https://github.com/zarrs/zarrs/releases/tag/zarrs_plugin-v0.2.3
[0.2.2]: https://github.com/zarrs/zarrs/releases/tag/zarrs_plugin-v0.2.2
[0.2.1]: https://github.com/zarrs/zarrs/releases/tag/zarrs_plugin-v0.2.1
[0.2.0]: https://github.com/LDeakin/zarrs/releases/tag/zarrs_plugin-v0.2.0
[0.1.0]: https://github.com/LDeakin/zarrs/releases/tag/zarrs_plugin-v0.1.0

[@keller-mark]: https://github.com/keller-mark
