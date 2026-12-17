# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased](https://github.com/zarrs/zarrs/compare/zarrs_metadata_ext-v0.4.5...HEAD)

## [0.4.5](https://github.com/zarrs/zarrs/releases/tag/zarrs_metadata_ext-v0.4.5) - 2026-12-17

### Added
- Add `FixedScaleOffsetCodecConfiguration::NumcodecsF64` and `FixedScaleOffsetCodecConfigurationNumcodecsF64`
  - *Behavioural change*: `fixedscaleoffset` configurations now deserialise to this variant, so `offset` and `scale` are no longer rounded to `f32`
- Add `PcodecCodecConfiguration::Legacy` and `PcodecCodecConfigurationLegacy` (with `to_v1`) to read `pcodec` configurations written by `zarrs` 0.11 to 0.15

### Changed
- Bump `zarrs_metadata` to 0.7.6

### Fixed
- Read the `zfp` modes `fixedrate`, `fixedprecision` and `fixedaccuracy` written by `zarrs` 0.10 to 0.15
- Read string `zfpy` modes (e.g. `"fixed_rate"`) written by `zarrs` 0.20 to 0.22

## [0.4.4](https://github.com/zarrs/zarrs/releases/tag/zarrs_metadata_ext-v0.4.4) - 2026-05-16

### Added
- Add `FixedLengthUTF32DataTypeConfigurationV1` for the `fixed_length_utf32` data type

## [0.4.3](https://github.com/zarrs/zarrs/releases/tag/zarrs_metadata_ext-v0.4.3) - 2026-05-13

### Added
- Add metadata types for the `cast_value` codec

## [0.4.2] - 2026-03-26

### Added
- Add `rectilinear` chunk grid submodule

## [0.4.1] - 2026-02-02

- Add `Crc32cCodecConfiguration::Numcodecs`, `Crc32cCodecConfigurationNumcodecs`, `Crc32cCodecConfigurationLocation`

## [0.4.0] - 2025-12-31

### Removed
- **Breaking**: Remove `v2_to_v3` module (moved to `zarrs::v2_to_v3`)
- Dependency on `zarrs_registry`

## [0.3.0] - 2025-12-26

### Added
- Add `optional` data type
- Add `optional` codec

### Changed
- **Breaking**: bump `zarrs_metadata` to 0.7.0
- Bump `zarrs_registry` to 0.1.9
- Bump `monostate` to 1.0.2

### Removed
- Remove unused `half` and `log` dependencies

## [0.2.2] - 2025-10-26

### Fixed
- `packbits` codec: skip serialising `padding_encoding` if `"none"`

## [0.2.1] - 2025-10-13

### Added
- Warn when mapping `null` fill values to a default value in Zarr V2 metadata
- Warn when mapping a `0` fill value to `""` for the `string` data type in Zarr V2 metadata

## [0.2.0] - 2025-09-18

### Added
- Add `index_location` field to `vlen` codec metadata
  - Adds `VlenIndexLocation` and `VlenCodecConfigurationV0_1` structs
  - Adds `V0_1` variant to `VlenCodecConfiguration` enum
- Add `Adler32CodecConfiguration[V1]`

### Changed
- **Breaking**: add `data_type` parameter to `v2_to_v3::fill_value_metadata_v2_to_v3()` ([#207] by [@jder])
- Map Zarr V2 `null` fill values to a default for more data types ([#207] by [@jder])
  - This matches the behaviour of `zarr-python` 3.0.3+
- Bump minimum `half` to 2.4.1

[#207]: https://github.com/zarrs/zarrs/pull/207

## [0.1.1] - 2025-06-16

### Added
- Add `data_type::numpy_datetime64::NumpyDateTime64DataTypeConfigurationV1`
- Add `data_type::numpy_timedelta64::NumpyTimeDelta64DataTypeConfigurationV1`
- Add `data_type::NumpyTimeUnit`

### Changed
- Bump minimum `serde` to 1.0.203

## [0.1.0] - 2025-05-16

### Added
- Split from the `zarrs_metadata` module of `zarrs_metadata` 0.4.0

### Changed
- rename `ArrayMetadataV2ToV3ConversionError` to `ArrayMetadataV2ToV3Error`
- rename `InvalidPermutationError` to `TransposeOrderError`
- change the suffix of experimental codec configurations from V1 to V0 (`gdeflate`, `squeeze`, `vlen`, `vlen_v2`)

[0.4.2]: https://github.com/zarrs/zarrs/releases/tag/zarrs_metadata_ext-v0.4.2
[0.4.1]: https://github.com/zarrs/zarrs/releases/tag/zarrs_metadata_ext-v0.4.1
[0.4.0]: https://github.com/zarrs/zarrs/releases/tag/zarrs_metadata_ext-v0.4.0
[0.3.0]: https://github.com/zarrs/zarrs/releases/tag/zarrs_metadata_ext-v0.3.0
[0.2.2]: https://github.com/zarrs/zarrs/releases/tag/zarrs_metadata_ext-v0.2.2
[0.2.1]: https://github.com/zarrs/zarrs/releases/tag/zarrs_metadata_ext-v0.2.1
[0.2.0]: https://github.com/zarrs/zarrs/releases/tag/zarrs_metadata_ext-v0.2.0
[0.1.1]: https://github.com/zarrs/zarrs/releases/tag/zarrs_metadata_ext-v0.1.1
[0.1.0]: https://github.com/zarrs/zarrs/releases/tag/zarrs_metadata_ext-v0.1.0

[@jder]: https://github.com/jder
