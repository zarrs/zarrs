# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Add `BytesDataTypeTraits::decode_in_place()` for optional allocation-free in-place decoding, with built-in implementations
- Add `{Codec}DataTypeTraitsArc` for retained codec support, and `DataType::downcast_arc()`
- Add the `codec_traits::cast_value` module for data types supported by the `cast_value` codec
  - Add `codec_traits::impl_cast_value_data_type_traits_{float,signed_integer,unsigned_integer}` macros
  - `CastValueKernel::cast_into` casts into a (possibly uninitialised) output slice, which it writes in full on success, and `CastValueKernel::{source_size,target_size}` return the element sizes
- Add `BytesDataTypeTraits::is_decode_passthrough()`
- Add `FillValue::equals_all_bytes`, which checks bytes against a borrowed fill value byte pattern
- Add `DataTypeCreateError` for data type creation failures
- Add the `prelude` module for implementing data types

### Changed
- **Breaking**: Make `DataType` a non-exhaustive enum with `Fixed`, `Variable`, and `Optional` variants backed by `FixedDataTypeTraits`, `VariableDataTypeTraits`, and `OptionalDataTypeTraits`, all extending `DataTypeTraits`
  - `DataTypeTraits` requires `into_data_type(self: Arc<Self>)`, preserving generic construction and the original shared instance
  - Move `size` to `FixedDataTypeTraits`, returning `usize`, and remove `DataType::fixed_size` and `OptionalDataType::{inner_size,is_fixed,fixed_size}`; match the fixed variant to query its size, traversing optional layers explicitly when needed
  - `DataType::{is_fixed,is_variable,is_optional}` classify the variant, `DataType::{as_fixed,as_variable,as_optional}` return the corresponding trait objects, and `Deref` targets `dyn DataTypeTraits`
  - External optional implementations use the same dense inner data, validity masks, and internal fill-value representation as `OptionalDataType`
- **Breaking**: Use `CowBytes` for data type bytes, added as a `cowbytes` dependency and re-exported as `zarrs_data_type::CowBytes`
  - `BytesDataTypeTraits::{encode,decode}` take and return `CowBytes` instead of `Cow<'a, [u8]>`
  - This matches `ArrayToBytesCodecTraits::{encode,decode}` and lets shared bytes pass through the `bytes` codec without a copy
- **Breaking**: `PackBitsDataTypeTraits` requires `BytesDataTypeTraits`
- **Breaking**: Data type creation (`DataType::from_metadata`, `DataTypeTraitsV{2,3}::create`, `DataType[Runtime]PluginV{2,3}`) returns `DataTypeCreateError` rather than `PluginCreateError`
- **Breaking**: Bump MSRV to 1.92 (11 December, 2025)
- **Breaking**: Require `{Codec}DataTypePlugin::arc_caster` and `{Codec}DataTypeExt::codec_{codec}_arc()`; `register_data_type_extension_codec!` supplies `arc_caster`
- **Breaking**: `DataTypeTraits` requires `Any`, and `{Codec}DataTypeTraits` require `Debug`
- **Breaking**: Bump `zarrs_plugin` to 0.5.0
- Add the `maybe_send_sync` dependency; `{Codec}DataTypeTraitsArc` requires `Send + Sync` except on single-threaded wasm targets, matching `MaybeSend`/`MaybeSync`
- Document that `DataTypeTraits::metadata_fill_value` must reject invalid fill values, including those whose length differs from a fixed data type size
  - `OptionalDataType::metadata_fill_value` relies on this to check inner fill values
- `FillValue::equals_all` does not allocate for fill values of 2, 4 or 8 bytes
- Bump `zarrs_metadata` to 0.7.6

### Fixed
- `OptionalDataType::metadata_fill_value` rejects fill values other than `[0]` (null) or a valid inner fill value with a `1` suffix
- `OptionalDataType` accepts metadata without an inner data type `configuration`, which is optional in the specification

## [0.9.0] - 2026-02-02

### Added
- Add `DataTypeTraits::compatible_element_types()` method for declaring compatible Rust element types
- Add `DataTypeTraitsV2` and `DataTypeTraitsV3` traits
- Add `DataTypeCodecError` for codec support methods
- Add `codec_traits` module with data type traits/plugins/macros for codec support
  - These were moved from `zarrs` with various revisions (e.g. `zfp` enums simplified, rename impl macros, more useful `bytes` impl macro)
- Add `impl_bitround_codec` macro and bitround helper functions (`round_bytes_*`) to `codec_traits::bitround`
- Add `Display` impl for `DataType`

### Changed
- Add `paste` dependency
- **Breaking**: Remove `create_fn` parameter from `DataTypePluginV2::create()` and add `T: DataTypeTraitsV2` bound
- **Breaking**: Remove `create_fn` parameter from `DataTypePluginV3::create()` and add `T: DataTypeTraitsV3` bound
- **Breaking**: Bump the MSRV to 1.91 and Rust 2024 edition

## [0.8.1] - 2026-01-14

### Added
- Add `OptionalDataType`
- Add `DataType::{is,downcast_ref,fixed_size,is_fixed,is_variable,is_optional,as_optional,optional_inner,to_optional}()`

## [0.8.0] - 2026-01-13

### Added
- Add `DataType::fill_value_{v2,v3}()`
- Add `DataType::configuration_{v2,v3}()`

### Changed
- **Breaking**: Change `DataType::from_metadata` parameter to `&DataTypeMetadata` instead of `&MetadataV3`
- **Breaking**: Add `ZarrVersion` parameter to `DataTypeTraits::configuration()`
- **Breaking**: Change `DataTypeTraits::fill_value` parameter to `&FillValueMetadata` instead of `&FillValueMetadataV3`
- **Breaking**: Remove `DataTypeTraits::identifier()` method
- **Breaking**: Add `DataTypeTraits` supertrait: `ExtensionName`
- **Breaking**: Remove `DataTypeTraits::default_name()` method
- **Breaking**: Change `DataType[Runtime]Plugin` to the new `Plugin` system from `zarrs_plugin`

## [0.7.0] - 2025-12-31

### Changed
- **Breaking**: Change `DataType` from an alias of `Arc<dyn DataTypeTraits>` to a newtype
- **Breaking**: Rename `DataTypeExtension` to `DataTypeTraits`

### Removed
- **Breaking**: Remove `DataTypeExtensionError` type

## [0.6.0] - 2025-12-31

### Added
- Add `DataType` type alias (`Arc<dyn DataTypeExtension>`)
- Add `DataTypeExtension::default_name()` method
- Add `DataTypeExtension::eq()` method with default implementation
- **Breaking**: Add `DataTypeExtension::as_any()` method
- Add runtime data type registration: `[un]register_data_type` and `DataTypeRuntime{Plugin,RegistryHandle}`

### Changed
- **Breaking**: `DataTypePlugin::new()` now takes a `default_name_fn` parameter
- **Breaking**: `DataTypePlugin::match_name()` now takes a `ZarrVersions` parameter
- Bump the MSRV to 1.88

### Removed
- **Breaking**: Remove `DataTypeExtensionBytesCodec` trait and `DataTypeExtensionBytesCodecError` enum
- **Breaking**: Remove `DataTypeExtensionPackBitsCodec` trait
- **Breaking**: Remove `DataTypeExtension::codec_bytes()` method
- **Breaking**: Remove `DataTypeExtension::codec_packbits()` method
- **Breaking**: Remove `DataTypeExtensionError::BytesCodec` variant

## [0.5.0] - 2025-12-26

### Added
- Add `FillValue::into_optional()`
- Implement `From<Option<T>>` for `FillValue` where `FillValue: From<T>`

### Changed
- **Breaking**: Rename `FillValue::new_null()` to `new_optional_null()`
- **Breaking**: bump `zarrs_metadata` to 0.7.0
- Bump `zarrs_plugin` to 0.2.3

### Removed
- **Breaking**: Remove `FillValue::is_null()`

## [0.4.2] - 2025-10-31

## Fixed
- Fix unintended MSRV increase to 1.80 from 1.77

## [0.4.1] - 2025-10-26

### Added
- Add support for `null` fill values: `FillValue::new_null()` and `is_null()`

## [0.4.0] - 2025-09-19

### Added
- Implement `Clone` for `Error` structs

### Changed
- **Breaking**: bump `zarrs_metadata` to 0.6.0

## [0.3.3] - 2025-09-18

*This release was yanked.*

## [0.3.2] - 2025-06-19

### Changed
- Implement `From<num::complex::Complex<T>>` for `FillValue: From<T>`
- Bump minimum `half` to 2.4.1

## [0.3.1] - 2025-06-08

### Added
- Implement `From<num::complex::Complex<half::{bf16,f16}>>` for `FillValue`

## [0.3.0] - 2025-05-16

### Changed
- **Breaking**: Bump `zarrs_metadata` to 0.5.0
- Update URLs to point to new `zarrs` GitHub organisation

## [0.2.0] - 2025-05-03

### Added
- Add support for data type extensions
  - Add `DataTypePlugin` and `DataTypeExtension`
  - Add `DataTypeExtensionBytesCodec`, `DataTypeExtensionBytesCodecError`
  - Add `DataTypeExtensionPackBitsCodec`
  - This crate no longer defines explicit data types

### Changed
- **Breaking**: Rename `IncompatibleFillValueError` to `DataTypeFillValueError`
- **Breaking**: Rename `IncompatibleFillValueMetadataError` to `DataTypeFillValueMetadataError`
- Bump `derive_more` to 2.0.0
- Bump `half` to 2.3.1
- Bump `thiserror` to 2.0.12

### Removed
- **Breaking**: Move `DataType` to `zarrs::array[::data_type]::DataType`
- **Breaking**: Remove `UnsupportedDataTypeError`

## [0.1.0] - 2025-01-24

### Added
- Initial release
- Split from the `zarrs::array::{data_type,fill_value}` modules of `zarrs` 0.20.0-dev

[unreleased]: https://github.com/zarrs/zarrs/compare/zarrs_data_type-v0.9.0...HEAD
[0.9.0]: https://github.com/zarrs/zarrs/releases/tag/zarrs_data_type-v0.9.0
[0.8.1]: https://github.com/zarrs/zarrs/releases/tag/zarrs_data_type-v0.8.1
[0.8.0]: https://github.com/zarrs/zarrs/releases/tag/zarrs_data_type-v0.8.0
[0.7.0]: https://github.com/zarrs/zarrs/releases/tag/zarrs_data_type-v0.7.0
[0.6.0]: https://github.com/zarrs/zarrs/releases/tag/zarrs_data_type-v0.6.0
[0.5.0]: https://github.com/zarrs/zarrs/releases/tag/zarrs_data_type-v0.5.0
[0.4.2]: https://github.com/zarrs/zarrs/releases/tag/zarrs_data_type-v0.4.2
[0.4.1]: https://github.com/zarrs/zarrs/releases/tag/zarrs_data_type-v0.4.1
[0.4.0]: https://github.com/zarrs/zarrs/releases/tag/zarrs_data_type-v0.4.0
[0.3.3]: https://github.com/zarrs/zarrs/releases/tag/zarrs_data_type-v0.3.3
[0.3.2]: https://github.com/zarrs/zarrs/releases/tag/zarrs_data_type-v0.3.2
[0.3.1]: https://github.com/zarrs/zarrs/releases/tag/zarrs_data_type-v0.3.1
[0.3.0]: https://github.com/zarrs/zarrs/releases/tag/zarrs_data_type-v0.3.0
[0.2.0]: https://github.com/LDeakin/zarrs/releases/tag/zarrs_data_type-v0.2.0
[0.1.0]: https://github.com/LDeakin/zarrs/releases/tag/zarrs_data_type-v0.1.0
