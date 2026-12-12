# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

This crate is not published. Releases are `zarrs_regression_testing-vX.Y.Z` tags, and its interface is described in `PROTOCOL.md`.

## [Unreleased]

### Changed
- Use `SyncFilesystemStore` for local Zarr data
- Update to the layout-based data type API, retaining innermost optional payload sizes when generating codec metadata and returning errors for unsupported layouts
- Pass explicit operation resources when reading and writing compatibility samples
- Update `zarrs` with optional `jiff` 1.0.0 support
- Include faster `numcodecs.packbits` partial reads and synchronous shard decoder preparation in the current workspace subject

### Fixed
- Report errors generating codec configurations as case errors
- Report fill-buffer size errors from the current `zarrs` reader as case errors

### Added
- Report non-conformant `numcodecs.fletcher32` checksums written by releases, and add `schema::REJECTS_CONFORMANT` for releases that reject the conformant equivalent of the non-conformant data they write (known issues rather than regressions)
- Compare lossy data read by other subjects approximately (`schema::Data::approx_eq`), as decodings may differ slightly between implementations, and add `schema::DataType::numeric`
- Sample `numcodecs.fixedscaleoffset` data that is encoded in the range of the encoded data type, as out-of-range values are unspecified
- Add `schema::describe` to describe a case from its metadata, shape and chunk shape
- Add `schema::FLETCHER32_ODD_LENGTH`, the non-conformance in `schema::REJECTS_CONFORMANT`
- Report `packbits` padding compatibility issues with `zarrs` 0.20-0.23 as known issues, including current not reading their chunks (`schema::UNREAD_BY_REFERENCE`), and expand coverage of padding encodings and `numcodecs.packbits`

### Changed
- Avoid compiling asynchronous codec dependencies for synchronous compatibility runs

## [0.1.0] - Unreleased

### Added
- Test data compatibility between the current `zarrs` and previous releases, with a text summary
- Write cases and results as JSON with `--json`
- Add the `cases`, `serve` and `build` subcommands
- Add the `schema` module: the helper protocol, case manifest and results without a `zarrs` dependency (with `default-features = false`)

[unreleased]: https://github.com/zarrs/zarrs/compare/zarrs_regression_testing-v0.1.0...HEAD
[0.1.0]: https://github.com/zarrs/zarrs/releases/tag/zarrs_regression_testing-v0.1.0
