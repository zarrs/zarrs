# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.2] - 2026-12-17

### Added
- Add `ArrayToArrayCodecTraits::decoded_partial_decode_granularity`, which defaults to the codec's existing `partial_decode_granularity` (backport of #388)
- Add `ArrayToBytesCodecTraits::is_decode_passthrough`, which defaults to `false`
- Add `ArrayBytesFixedDisjointView::{copy_elements_from_slice,fill_elements}`

### Changed
- Only enable the `async-trait` dependency with the `async` feature (backport of `57c9bf45`)
- `ArrayBytesFixedDisjointView` accepts an empty subset whatever its start, and computes its contiguous regions on first use
- Document that a `CodecOptions` concurrent target of zero is unconstrained
- Bump `zarrs_chunk_grid` to 0.5.2, `zarrs_data_type` to 0.9.1, `zarrs_metadata` to 0.7.6, `zarrs_plugin` to 0.4.2 and `zarrs_storage` to 0.4.6

### Fixed
- `{Async,}ByteIntervalPartialDecoder` returns `CodecError::InvalidByteRangeError` for byte ranges outside the interval
  - Open-ended ranges previously read past the end of the interval
- Default partial decoders and encoders validate the indexer against the chunk shape before reading or writing

## [0.2.1] - 2026-03-21

### Added
- Add `CodecSpecificOptions` for codec-specific runtime configuration
- Add `with_codec_specific_options` default method to `ArrayToArrayCodecTraits`, `ArrayToBytesCodecTraits`, and `BytesToBytesCodecTraits`

## [0.2.0] - 2026-02-02

### Added
- Add `CodecTraitsV2` and  `CodecTraitsV3` traits
- Add `CodecError::UnsupportedDataTypeCodec` variant for data type codec support errors
- Add `ExpectedFixedLengthBytesError`, `ExpectedVariableLengthBytesError`, and `ExpectedOptionalBytesError` error types

### Changed
- **Breaking**: Remove `create_fn` parameter from `CodecPluginV2::create()` and add `T: CodecTraitsV2` bound
- **Breaking**: Remove `create_fn` parameter from `CodecPluginV3::create()` and add `T: CodecTraitsV3` bound
- **Breaking**: Rename `ArrayRawBytesOffsetsOutOfBoundsError` to `ArrayBytesRawOffsetsOutOfBoundsError`
- **Breaking**: Rename `ArrayRawBytesOffsetsCreateError` to `ArrayBytesRawOffsetsCreateError`
- **Breaking**: `ArrayBytes::into_fixed()` now returns `Result<_, ExpectedFixedLengthBytesError>` instead of `Result<_, CodecError>`
- **Breaking**: `ArrayBytes::into_variable()` now returns `Result<_, ExpectedVariableLengthBytesError>` instead of `Result<_, CodecError>`
- **Breaking**: `ArrayBytes::into_optional()` now returns `Result<_, ExpectedOptionalBytesError>` instead of `Result<_, CodecError>`
- **Breaking**: `CodecError::ExpectedFixedLengthBytes`, `CodecError::ExpectedVariableLengthBytes`, and `CodecError::ExpectedOptionalBytes` now wrap their respective dedicated error types

### Removed
- **Breaking**: Remove `CodecError::ExpectedNonOptionalBytes` (replaced with `CodecError::ExpectedOptionalBytes`)
- **Breaking**: Remove `ArrayBytes::into_optional_bytes()` method (use `into_optional()` instead)
- **Breaking**: Remove `optional_nesting_depth`, `build_nested_optional_target`, `merge_chunks_vlen`, `merge_chunks_vlen_optional`, and `extract_decoded_regions_vlen` (moved to `zarrs` as private functions)

## [0.1.0] - 2026-01-14

### Added
- Split from the `zarrs::array::codec` module of `zarrs` 0.23.0-beta.5

[unreleased]: https://github.com/zarrs/zarrs/compare/zarrs_codec-v0.2.2...HEAD
[0.2.2]: https://github.com/zarrs/zarrs/releases/tag/zarrs_codec-v0.2.2
[0.2.1]: https://github.com/zarrs/zarrs/releases/tag/zarrs_codec-v0.2.1
[0.2.0]: https://github.com/zarrs/zarrs/releases/tag/zarrs_codec-v0.2.0
[0.1.0]: https://github.com/zarrs/zarrs/releases/tag/zarrs_codec-v0.1.0
