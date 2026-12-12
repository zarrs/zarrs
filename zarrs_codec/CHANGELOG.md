# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Name shared `Arc<dyn ...Traits>` codec handles with type aliases such as `BytesToBytesCodec` and `ArrayToBytesCodec`
- Expose `CodecChain` and `CodecChainBound` from `zarrs_codec`, retaining the existing `zarrs` re-exports
- Add `CodecChainBound::{new, can_decode_whole_directly}`
- Add `stream::BytePayload`, an encoded byte payload
- Add `plan` module (`Task` with `map`/`and_then`/`deferred`/`read_with_size`/`size`/`exists`, `TaskStep`, `DeferredStep`, `Outcome` with `Write`, `Children`, `IndexedTasks`, `ChildStep`, `Join`, `JoinCollectFn`, `JoinThenFn`, `Reads` with `into_single`/`into_single_with_size`, `ReadIntent`, `ComputeCtx`, `TaskValue`, `ByteSource` with `missing`, `ByteSourceKind` with `Missing`, `RangeDecoder`, `ResolvedRange`, `SubdividedTarget` with `take_target`/`take_uninit`/`take_target_uninit`, `SlotInit`, `OwnedOutput` with `new`/`new_strided`/`into_array_bytes` (unwritten elements are zero or null), `OwnedFixedTarget`, `DecodeRequest`, `PlanIndexer`, `TaskTarget` with `Owned`, `ArrayToArrayDecodePlan`, `ArrayToArrayEncodePlan`, `MappedDecodeFn`, `place_decoded`, `plan_decode_whole`, `PreparedDecoder`, `PrepareDecode` with `map_prepared`/`into_outcome`, `SourceDecoder`, `DecodedDecoder`, `MissingDecoder`, `prepare_decode_default`, `WriteOp`, `PartialWriteMode` with `ReturnBytes` and `omit_empty`/`whole`/`erased`/`encoded`, `PartialEncodeState`, `PartialEncodeStateTraits`, `PartialEncodeRequest`, `decode_and_update`, `encode_or_erase`, `plan_elementwise_encode_request`, `plan_partial_encode_whole`), `SourceStep` (`Materialize`, `Strip`, `RangeDecode`), `BytesToBytesCodecTraits::source_step`, `ArrayToArrayCodecTraits::{supports_partial_decode, plan_decode_request, as_partial_encoder}`, `ArrayToArrayCodecPartialEncodeTraits`, `ArrayToBytesCodecTraits::{plan_decode, prepare_decode, supports_partial_decode, plan_partial_encode, supports_partial_encode}`
- Add `read_decoded_bytes_into` for exact-length streaming decoding, stopping after the first extra decoded byte
- Add the `unsafe` `BytesToBytesCodecDirectDecodeTraits` trait, `BytesToBytesCodecTraits::as_direct_decoder`, `BytesDecodeSource::decode_into`, `copy_decoded_bytes_into`, and the `unsafe` `ArrayBytesFixedDisjointView::as_mut_slice` for exact-length decoding into (possibly uninitialised) output views
- Add `BytesDecodeInput` and `BytesDecodeSource` for single-use deferred decoding into array targets
- Add `ArrayBytesFixedDisjointView::copy_from_slice_with` to transform each region of a view once it is copied
- Add per-operation `Resources` and `ComputeResources`
  - Use `ComputeResources::new` to set an explicit compute target
- Add `UnboundArrayTo{Array,Bytes}CodecTraits`, the codecs held by `Codec::ArrayTo{Array,Bytes}`
  - `with_context` binds a codec to a data type, fill value, and `CodecSpecificOptions`, and codecs must bind any nested codecs with the same options
  - The fill value is `None` if it is undefined (e.g. in the `data_codecs` of an `optional` codec with a `null` fill value), and codecs whose encoded representation depends on the fill value must reject it
- Add `CodecCreateError` for codec creation, metadata generation, reconfiguration, and binding failures, and `CodecError::CodecCreateError`
- Add `CodecError::UndefinedFillValue`, returned by partial decoders and encoders for missing input if the fill value is undefined
- Add `ChunkGrid{Encoded,Decoded}[Ref]` and `{Sync,Async}ArrayPartialDecoderSubchunkingTraits::local_subchunk_grid[s]` for chunk-local subchunk grids
- Add `validate_chunk_{element_indices,subset}`
- Add `ArrayToBytesCodecTraits::is_decode_passthrough`
- Add `ArrayToBytesCodecTraits::as_subchunking`, returning the optional `ArrayToBytesCodecSubchunkingTraits` capability for codecs that expose subchunks
  - `decoded_subchunk_grids` resolves ordered subchunk-grid hierarchies, and `subchunk_codecs` returns the shape-independent codec for each level (outermost first)
- Add `ArrayBytesFixedDisjointView::{copy_elements_from_slice,fill_elements}` for scattering elements into a view
- Add `permute_axes_in_place` and `reshape_in_place` to `ArrayBytesFixedDisjointView` and `ArrayBytesTarget`
- Add `ArrayBytesTarget::{with_optional_mask,with_optional_masks,shape,subdivide,permuted_axes,reshaped,reborrow}` to build, subdivide, transform and reborrow targets without depending on their structure
  - `with_optional_mask(s)` return the new `WithOptionalMaskError`, which holds the target and mask(s) and converts to the new `IncompatibleOptionalMaskError` (`CodecError::IncompatibleOptionalMask`), unless each mask has one byte per element and addresses the same elements of its bytes as the data (the same shape, offset and strides)
- Add `ArrayBytesTarget::check_data_type` to check the structure and element size of a target against a data type
- Add `ArrayToArrayCodecTraits::preserves_fill_value` for bound codecs that exactly reproduce the outer fill value on decode.
- Add `ArrayToArrayCodecTraits::as_direct_decoder`, the `unsafe` `ArrayToArrayCodecDirectDecodeTraits` trait, and the blanket-implemented `ArrayToArrayCodecDecodeIntoExt::decode_into`, which decodes into an output target (with `decode` and a copy for codecs without a direct decoder), and which a codec chain calls for the outermost array-to-array codec that cannot remap the target
  - `ArrayToArrayCodecDirectDecodeTraits::encoded_target` (default `None`) lets a codec that only reorders or relabels elements on decode express its decode as a transform of the output target, so a codec chain decodes the encoded representation directly into it
  - `ArrayToArrayCodecDirectDecodeTraits::decode_into_direct` defaults to `decode` and a checked copy, so such a codec need not implement it
- Add the `unsafe` `ArrayBytesFixedDisjointView::for_each_region_mut` for writing the (possibly uninitialised) contiguous regions of a view in order
- Add `ArrayBytesFixedDisjointView::{new_strided,offset,strides}` for views of strided grids of elements (e.g. column-major or transposed outputs), and the safe `ArrayBytesFixedDisjointView::{permuted_axes,reshaped}`, which return a view of the same elements with permuted dimensions or another shape
- Add `ArrayBytesFixedDisjointView::data_type_size`
- Add `ArrayBytes::extract_runs` for extracting fixed, variable-length, and optional elements along contiguous linearised index runs, and `ArrayBytes::extract_runs_into` for copying fixed and optional elements along runs directly into an `ArrayBytesTarget`
  - Direct copying enforces the same selection-count limit as extraction, irrespective of the target layout
- Add `ArrayBytes::with_optional_masks`, with masks ordered from outermost to innermost like `ArrayBytesTarget::with_optional_masks`
- Add `copy_fill_value_into_elements` and `decode_into_array_bytes_target_elements` for scattering elements into a decode target
- Add `ArrayBytesOffsets{Slice,Iter,RangesIter}` and `ArrayBytesOffsetsElement`, and implement `IntoIterator` for `&ArrayBytesOffsets` and `&ArrayBytesOffsetsSlice`
- Add `ArrayBytesMask`, an optional validity mask whose bytes are 0 (null) or 1 (present) by construction
  - `ArrayBytesMask::new` checks raw bytes once, returning the new `ArrayBytesMaskCreateError` (`CodecError::ArrayBytesMaskCreate`), and `From<Vec<bool>>`/`From<&[bool]>` convert without copying or checking
- Implement `{Sync,Async}BytesPartial{Encoder,Decoder}Traits` for `(TStorage: *StorageTraits, StoreKey)`
- Implement `From<CowBytes>` for `ArrayBytes`

### Changed
- Borrow the chunk shape during encoding when the codec chain has no array-to-array stages
- Avoid allocating codec representation vectors during whole-chunk decoding when the corresponding codec stages are absent
- Avoid allocating unused codec representation vectors when computing recommended concurrency
- **Breaking change.** `CodecTraits` and `Codec` configuration methods return `Result<Option<Configuration>, CodecCreateError>`. Return `Ok(None)` to omit a codec from chain metadata for the requested version or options.
- **Breaking change.** Replace `CodecChain::create_metadatas` with `try_metadata`. It returns configuration errors and errors for codecs with a configuration but no Zarr V3 name.
- **Breaking change.** Chunk and subchunk grids in codec APIs use the `ChunkGrid` alias for `Arc<dyn ChunkGridTraits>`. Pass an existing `Arc<ConcreteGrid>` directly or import `zarrs_chunk_grid::ChunkGridExt` to call `ChunkGrid::new(grid)`.
- **Breaking**: `ArrayToBytesCodecTraits::decode_into` and `{Sync,Async}ArrayPartialDecoderTraits::partial_decode_into` move to the blanket-implemented `ArrayToBytesCodecDecodeIntoExt` and `{Sync,Async}ArrayPartialDecoderDecodeIntoExt` traits, which cannot be overridden and must be in scope to call them
  - Return `Ok(ArrayToBytesCodecDirectDecoder)` from `ArrayToBytesCodecTraits::try_into_direct_decoder` to opt into targeted planned decoding. The default returns the owned codec in `Err` for fallback decoding.
  - To decode directly into (possibly uninitialised) targets, implement the `unsafe` `ArrayToBytesCodecDirectDecodeTraits::decode_into_direct` or `{Sync,Async}ArrayPartialDecoderDirectDecodeTraits::partial_decode_into_direct` and return `Some(self)` from the new `as_direct_decoder`; otherwise `decode_into` and `partial_decode_into` decode and copy
- **Breaking**: Async codec and partial codec traits are `?Send` only on single-threaded wasm targets, rather than on every `wasm32` target
  - Implement them with `#[maybe_send_sync::async_trait]`, from a direct `maybe_send_sync` dependency with the `async_trait` feature
  - Replace the `async-trait` dependency with `maybe_send_sync`
- **Breaking**: Prefix synchronous partial codec traits with `Sync` to match their `Async`-prefixed counterparts
  - Rename `{Array,Bytes}Partial{Decoder,Encoder}Traits` to `Sync*` and `ArrayPartialDecoderSubchunkingTraits` to `SyncArrayPartialDecoderSubchunkingTraits`
- **Breaking**: `ArrayBytes` and `ArrayBytesTarget` are non-exhaustive, so downstream matches require a wildcard arm
- **Breaking**: `decode_into_array_bytes_target` takes the `&DataType` of the bytes, and checks the bytes and target against it before writing
- **Breaking**: `update_array_bytes` takes `&DataType` instead of `DataTypeSize`, checking fixed, variable, and nested optional layouts against both the original bytes and update bytes
- **Breaking**: Box `CodecError::CodecCreateError` to retain the error-size limits after `DataType` becomes an enum; conversion from `CodecCreateError` is retained
- **Breaking**: `ArrayToBytesCodecDecodeIntoExt::decode_into` accepts `BytesDecodeInput`, resolving immediate or deferred encoded bytes without cloning them
- **Breaking**: The `ArrayToBytesCodecDirectDecodeTraits` safety contract also covers planned and prepared decodes into targets (including through the prepared decoders of partial encode states), and `CodecChainBound` implements it, withholding targets from codecs that do not and copying their decoded values into the targets instead
- **Breaking**: Pass `ComputeResources` after codec options on in-memory operations and `Resources` on storage-capable partial interfaces and factories; remove compute-target control and `chunk_concurrent_minimum` (including its getter, setter, and `with_` method) from `CodecOptions`
- **Breaking**: Refactor `ArrayTo{Array,Bytes}CodecTraits` into codecs _bound_ to a data type and fill value and validated at array creation time
  - Add `ArrayCodecTraits::{as_any,data_type,fill_value}`, and `ArrayCodecTraits` no longer requires `CodecTraits`
  - `ArrayCodecTraits::fill_value()` and `ArrayToArrayCodecTraits::encoded_fill_value()` return `Option<&FillValue>`, which is `None` if the fill value is undefined; `encoded_fill_value` no longer has a default implementation
  - Remove the `data_type` and `fill_value` parameters from encoding, decoding, representation, and partial encoder/decoder methods
  - Replace `ArrayCodecTraits::partial_decode_granularity` and `ArrayToArrayCodecTraits::decoded_shape` with `ArrayToArrayCodecTraits::partial_decode_granularity`, which maps an encoded granularity to the decoded representation
- **Breaking**: Add the `ArrayToArrayCodecGeometryTraits` supertrait, which maps shapes, element indices, subsets, and chunk grids between the decoded and encoded representations of a codec
  - The `ArrayToArrayCodecGeometryIdentityTraits` marker trait implements it for codecs that preserve chunk shape and element ordering
  - `encoded_shape` moves here from `ArrayToArrayCodecTraits` and no longer has a default implementation
  - `encoded_chunk_grid` and `decoded_subchunk_grid` map whole-array chunk and subchunk grids
  - `decoded_local_subchunk_grid[s]` map chunk-local subchunk grids back to a decoded chunk
  - `encoded_element_indices` maps element indices to an encoded chunk
  - `encoded_subset` maps a decoded subset to an exact rectangular subset of an encoded chunk
- **Breaking**: Add the `{Sync,Async}ArrayPartialDecoderSubchunkingTraits` supertraits of `{Sync,Async}ArrayPartialDecoderTraits`, which hold the subchunking surface of a partial decoder
  - The `ArrayPartialDecoderNoSubchunkingTraits` marker trait default implements both for partial decoders without subchunks
- **Breaking**: Codec creation (`Codec::from_metadata`, `CodecTraitsV{2,3}::create`, `Codec[Runtime]PluginV{2,3}`) returns `CodecCreateError` rather than `PluginCreateError`, and `BytesToBytesCodecTraits::with_codec_specific_options` is fallible
- **Breaking**: Add the required `{Sync,Async}BytesPartialEncoderTraits::encode` method, which replaces the entire chunk
- **Breaking**: Use `CowBytes` for encoded and raw bytes throughout the crate to avoid copies in some circumstances
  - Replaces `ArrayBytesRaw = Cow<'a, [u8]>`, and is re-exported as `zarrs_codec::CowBytes`
  - `{Sync,Async}BytesPartialDecoderTraits` is implemented for `CowBytes<'static>` rather than `Cow<'static, [u8]>`
- **Breaking**: `ArrayBytesOffsets` stores native-endian `u32` or `u64` offsets in a `CowBytes<'static>` instead of a `Cow<'a, [usize]>` and no longer has a lifetime parameter
  - Cloning shares the offset allocation rather than copying its elements
  - Add `ArrayBytesOffsets::from_ne_bytes`, which retains shared and suitably aligned bytes without copying
  - Add `ArrayBytesOffsets::{as_ne_bytes,into_u32_ne_bytes,into_u64_ne_bytes}`, which do not copy if the width matches
  - `Deref<Target = [usize]>` is removed, use the new accessors instead (e.g. `element_range`, `element_ranges`, `iter`, `get`, `last`, `as_slice`, `as_u32`, `as_u64`, `into_u32_vec`, `into_u64_vec`)
  - `ArrayBytesOffsets::new[_unchecked]` and the `TryFrom` implementations accept `u32` or `u64` offsets (via the sealed `ArrayBytesOffsetsElement` trait) rather than `usize`
  - `ArrayBytesOffsets::into_owned` is removed and `ArrayBytesVariableLength::{offsets,into_parts}` return offsets without a lifetime, as the offsets are always owned
- **Breaking**: `ArrayBytesOptional` holds an `ArrayBytesMask` rather than `CowBytes`
  - `ArrayBytesOptional::new` and `ArrayBytes::with_optional_mask` take `impl Into<ArrayBytesMask>`, so `bool` masks convert directly and `u8` masks go through `ArrayBytesMask::new`
  - `ArrayBytesOptional::{mask,into_parts}` return `ArrayBytesMask`
  - Implementations of `decode_into_direct` and `partial_decode_into_direct` must write only 0 or 1 to optional mask targets
- **Breaking**: Rename `ArrayBytesRawOffsets{Create,OutOfBounds}Error` to `ArrayBytesOffsets{Create,OutOfBounds}Error` and `CodecError::RawBytesOffsets{Create,OutOfBounds}` to `CodecError::ArrayBytesOffsets{Create,OutOfBounds}`
  - Add `ArrayBytesOffsetsCreateError::{ExceedsUsizeMax,InvalidBytesLength}`
- **Breaking**: `ArrayBytesFixedDisjointView::new` takes `impl Into<UnsafeCellSlice<MaybeUninit<u8>>>` so views can cover uninitialised memory (e.g. `Vec::spare_capacity_mut()`), and `UnsafeCellSlice<u8>` arguments still work
  - Views never write uninitialised bytes
- **Breaking**: `ArrayBytesFixedDisjointView` is a strided view of elements in C order of its own shape
  - `shape()` returns the shape of the view rather than of the underlying array, and `subset()` is removed
  - `subdivide` takes a subset relative to the view rather than to the underlying array
  - `new` no longer borrows `shape` for the lifetime of the view
- **Breaking**: Rename `ArrayBytesDecodeIntoTarget` to `ArrayBytesTarget`; its variants own their `ArrayBytesFixedDisjointView`s rather than borrowing them, and `From<ArrayBytesFixedDisjointView>` replaces `From<&mut ArrayBytesFixedDisjointView>`
  - `ArrayBytesTarget::Optional` holds the new `ArrayBytesTargetOptional`, which can only be created with `with_optional_mask` and has read-only `data`/`mask` accessors and `into_parts`
  - `ArrayToBytesCodecDecodeIntoExt::decode_into`, `{Sync,Async}ArrayPartialDecoderDecodeIntoExt::partial_decode_into`, `copy_fill_value_into`, and `decode_into_array_bytes_target` take `&mut ArrayBytesTarget`, so targets are not moved through each layer of decoding
- **Breaking**: Bump `zarrs_chunk_grid` to 0.6.0, `zarrs_data_type` to 0.10.0, `zarrs_plugin` to 0.5.0, and `zarrs_storage` to 0.5.0
- **Breaking**: Bump MSRV to 1.92 (11 December, 2025)
- The default array-to-array and array-to-bytes partial encoders do not read the existing chunk if the update replaces the entire chunk
- Only compile asynchronous dependencies when the `async` feature is enabled
- Document that a `CodecOptions` concurrent target of zero is unconstrained
- Improve performance
  - Copy small contiguous regions and elements directly when extracting array subsets and writing or filling output views
  - `ArrayBytesFixedDisjointView::{copy_elements_from_slice,fill_elements}` map ascending positions by stepping through the contiguous regions of the view, rather than unravelling each position
  - `ArrayBytes::extract_array_subset` copies the contiguous runs of a subset into an output of the subset size without boxed iterators, rather than first collecting the runs
  - `ArrayBytes::validate` checks the number of offsets and the last offset of variable length bytes, rather than iterating over the offsets, which are monotonically increasing and within the bytes by construction
  - `ArrayBytes::validate` checks the length of optional masks, rather than iterating over them, as their values are 0 or 1 by construction
  - Compute the contiguous regions of `ArrayBytesFixedDisjointView` once per view, without allocating for up to four dimensions
  - Reserve capacity for storage-backed partial decoding, mutex-backed decoding, and fallible output-shape conversions
  - Box the private array subsets in `SubsetOutOfBoundsError` to keep codec errors small
- Bump `zarrs_metadata` to 0.7.6, `itertools` to 0.15.0, and `unsafe_cell_slice` to 0.2.4

### Removed
- **Breaking**: Remove the `zarrs_storage`, `futures`, and direct `rayon` dependencies and drop the `async` feature from `zarrs_codec` (now depending directly on `zarrs_byte_range`, `cowbytes`, and `maybe_send_sync`, and re-exporting `zarrs_byte_range` as `zarrs_codec::byte_range`)
- **Breaking**: Move `Resources` into `zarrs` and default `ComputeResources` to `std::thread::available_parallelism()` instead of Rayon's thread count
- **Breaking**: Remove `CodecError::StorageError` (storage I/O failures are separated from pure codec errors via `zarrs::array::codec::CodecIoError`)
- **Breaking**: Move `{Sync,Async}{Array,Bytes}Partial{Decoder,Encoder}Traits` and their type aliases, `{Sync,Async}ArrayPartialDecoderSubchunkingTraits`, and `ArrayPartialDecoderNoSubchunkingTraits` (and their `(storage, key)` and in-memory implementations) into `zarrs`
- **Breaking**: Remove partial decoder and encoder factory methods (`partial_decoder`, `async_partial_decoder`, `partial_encoder`, and `async_partial_encoder`) from `ArrayToArrayCodecTraits`, `ArrayToBytesCodecTraits`, and `BytesToBytesCodecTraits`, remove `CodecPartialDefault`, `PartialDecoderCapability`, `PartialEncoderCapability`, `CodecTraits::partial_decoder_capability`, `CodecTraits::partial_encoder_capability`, and `ByteIntervalPartialDecoder`
  - Custom codecs now participate in partial decoding and encoding through `BytesToBytesCodecTraits::source_step`, `ArrayToArrayCodecTraits::{supports_partial_decode, plan_decode_request, as_partial_encoder}`, and `ArrayToBytesCodecTraits::{plan_decode, prepare_decode, supports_partial_decode, plan_partial_encode, supports_partial_encode}`
  - Out-of-tree codecs that do not override these methods automatically fall back to whole-chunk decoding (`SourceStep::Materialize`, `ArrayToArrayDecodePlan::Whole`, `plan_decode_whole`, `prepare_decode_default`) and whole-chunk read-modify-write encoding (no `as_partial_encoder`, `plan_partial_encode_whole`)
- **Breaking**: Remove `[Async]StoragePartial{Encoder,Decoder}`, use `(storage, key)` instead
- **Breaking**: Remove `[Async]{Array,Bytes}PartialEncoderTraits::into_dyn_decoder()`
- **Breaking**: Remove `ArrayTo{Array,Bytes}CodecTraits::with_codec_specific_options`, codecs read their options in `UnboundArrayTo{Array,Bytes}CodecTraits::with_context` instead
- **Breaking**: Remove `CodecTraits::as_any`, superseded by `ArrayCodecTraits::as_any` for bound codecs
- **Breaking**: Remove `CodecError::UnsupportedDataTypeCodec`, unsupported data types are rejected when binding with `CodecCreateError::UnsupportedDataType`

### Fixed
- Reject incompatible data type layouts when extracting array bytes with arbitrary indexers, and preserve optional layers in empty outputs from default partial decoders
- `SyncBytesPartialDecoderTraits` for `Mutex<Option<Vec<u8>>>` returns `InvalidByteRangeError` instead of panicking on out-of-bounds suffix, offset, or overflowing byte ranges
- `ArrayBytes::validate` rejects overflowing fixed byte lengths and optional masks of the wrong length, including expected mask counts greater than `usize::MAX`. `ArrayBytesMask::new` rejects mask values other than 0 or 1
- `ArrayBytes::new_fill_value` returns an error if the element count or a required fill buffer exceeds platform limits
- `ArrayBytes::is_fill_value` compares variable-length elements individually using their offsets, rather than comparing concatenated bytes
- `ArrayBytesOptional` equality ignores elements beneath nulls, is symmetric, and no longer panics on malformed masks
- The default bytes-to-bytes partial encoder replaces the entire chunk, rather than leaving trailing bytes of the existing chunk if the re-encoded chunk is shorter
  - The existing chunk is also read once rather than once per stacked bytes-to-bytes codec
- The default array-to-array and array-to-bytes partial encoders replace an existing chunk rather than erasing it first, so a failed encode or write leaves it intact
- Planned partial decode and encode through `CodecChainBound` return the outer fill value for missing chunks and avoid erasing non-fill chunks whose encoded output matches the encoded fill value
- `CodecChainBound::{encode, encode_from, finish_encode_from, decode_from}` return an error instead of overflowing or panicking when the chunk element count exceeds `u64::MAX`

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

[unreleased]: https://github.com/zarrs/zarrs/compare/zarrs_codec-v0.2.1...HEAD
[0.2.1]: https://github.com/zarrs/zarrs/releases/tag/zarrs_codec-v0.2.1
[0.2.0]: https://github.com/zarrs/zarrs/releases/tag/zarrs_codec-v0.2.0
[0.1.0]: https://github.com/zarrs/zarrs/releases/tag/zarrs_codec-v0.1.0
