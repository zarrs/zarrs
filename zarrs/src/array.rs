//! Zarr arrays.
//!
//! An array is a node in a Zarr hierarchy used to hold multidimensional array data and associated metadata.
//! See <https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html#array>.
//!
//! A Zarr V3 array is defined by the following parameters (which are encoded in its JSON metadata):
//!  - **shape**: defines the length of the array dimensions,
//!  - **data type**: defines the numerical representation array elements,
//!  - **chunk grid**: defines how the array is subdivided into chunks,
//!  - **chunk key encoding**: defines how chunk grid cell coordinates are mapped to keys in a store,
//!  - **fill value**: an element value to use for uninitialised portions of the array,
//!  - **codecs**: used to encode and decode chunks.
//!  - (optional) **attributes**: user-defined attributes,
//!  - (optional) **storage transformers**: used to intercept and alter the storage keys and bytes of an array before they reach the underlying physical storage, and
//!  - (optional) **dimension names**: defines the names of the array dimensions.
//!
//! See <https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html#array-metadata> for more information on array metadata.
//!
//! `zarrs` supports a subset of Zarr V2 arrays which are a compatible subset of Zarr V3 arrays.
//! This encompasses Zarr V2 array that use supported codecs and **could** be converted to a Zarr V3 array with only a metadata change.
//!
//! The documentation for [`Array`] details how to interact with arrays.

mod array_bytes_internal;
mod array_cached;
mod array_errors;
mod array_metadata_options;
mod array_ops;
mod element;
mod element_layout;
mod element_order;
mod from_array_bytes;
mod into_array_bytes;
mod tensor;

pub mod builder;
pub mod cache;
pub mod chunk_grid;
pub mod chunk_key_encoding;
pub mod codec;
pub mod concurrency;
pub mod data_type;
pub mod storage_transformer;

#[cfg(feature = "dlpack")]
mod tensor_dlpack;

use std::borrow::Cow;
use std::sync::Arc;

pub use self::array_cached::ArrayCached;
pub use self::builder::ArrayBuilder;
use self::chunk_grid::RegularBoundedChunkGridConfiguration;
use self::chunk_key_encoding::V2ChunkKeyEncoding;
use crate::config::{MetadataEraseVersion, global_config};
use crate::convert::{ArrayMetadataV2ToV3Error, array_metadata_v2_to_v3};
use crate::node::NodePath;
pub use zarrs_chunk_grid::{
    ArrayIndices, ArrayShape, ArraySubset, ArraySubsetError, ArraySubsetTraits, ChunkGrid,
    ChunkGridCreateError, ChunkGridExt, ChunkGridTraits, ChunkGridTraitsIterators, ChunkShape,
    ChunkShapeTraits, DimensionRange, IncompatibleDimensionError, IncompatibleDimensionalityError,
    Indexer, IndexerError, ResolveArraySubset, ResolveIndexer, ResolvedIndexer, iterators, subset,
};
pub use zarrs_chunk_key_encoding::{ChunkKeyEncoding, ChunkKeyEncodingExt, ChunkKeyEncodingTraits};
pub use zarrs_codec::{
    ArrayBytes, ArrayBytesError, ArrayBytesFixedDisjointView,
    ArrayBytesFixedDisjointViewCreateError, ArrayBytesMask, ArrayBytesMaskCreateError,
    ArrayBytesOffsets, ArrayBytesOffsetsCreateError, ArrayBytesOffsetsElement,
    ArrayBytesOffsetsIter, ArrayBytesOffsetsOutOfBoundsError, ArrayBytesOffsetsRangesIter,
    ArrayBytesOffsetsSlice, ArrayBytesOptional, ArrayBytesTarget, ArrayBytesTargetOptional,
    ArrayBytesVariableLength, ArrayCodecTraits, ArrayPartialDecoderNoSubchunkingTraits,
    ArrayToArrayCodec, ArrayToArrayCodecDecodeIntoExt, ArrayToArrayCodecTraits, ArrayToBytesCodec,
    ArrayToBytesCodecDecodeIntoExt, ArrayToBytesCodecSubchunkingTraits, ArrayToBytesCodecTraits,
    BytesDecodeInput, BytesDecodeSource, BytesRepresentation, BytesToBytesCodec,
    BytesToBytesCodecTraits, ChunkGridDecoded, ChunkGridDecodedRef, Codec, CodecCreateError,
    CodecError, CodecMetadataOptions, CodecOptions, CodecSpecificOptions, CodecTraits,
    CodecTraitsV2, CodecTraitsV3, ComputeResources, CowBytes, IncompatibleOptionalMaskError,
    RecommendedConcurrency, Resources, SyncArrayPartialDecoder,
    SyncArrayPartialDecoderDecodeIntoExt, SyncArrayPartialDecoderSubchunkingTraits,
    SyncArrayPartialDecoderTraits, SyncArrayPartialEncoder, SyncArrayPartialEncoderTraits,
    SyncBytesPartialDecoder, SyncBytesPartialDecoderTraits, SyncBytesPartialEncoder,
    SyncBytesPartialEncoderTraits, UnboundArrayToArrayCodec, UnboundArrayToArrayCodecTraits,
    UnboundArrayToBytesCodec, UnboundArrayToBytesCodecTraits, ValidateChecksums,
    WithOptionalMaskError, copy_fill_value_into, update_array_bytes,
};
#[cfg(feature = "async")]
pub use zarrs_codec::{
    AsyncArrayPartialDecoder, AsyncArrayPartialDecoderDecodeIntoExt,
    AsyncArrayPartialDecoderSubchunkingTraits, AsyncArrayPartialDecoderTraits,
    AsyncArrayPartialEncoder, AsyncArrayPartialEncoderTraits, AsyncBytesPartialDecoder,
    AsyncBytesPartialDecoderTraits, AsyncBytesPartialEncoder, AsyncBytesPartialEncoderTraits,
};
pub use zarrs_data_type::{
    DataType, DataTypeTraits, DataTypeTraitsV2, DataTypeTraitsV3, FillValue,
};
use zarrs_metadata::Configuration;
pub use zarrs_metadata::v2::ArrayMetadataV2;
use zarrs_metadata::v2::DataTypeMetadataV2;
use zarrs_metadata::v3::MetadataV3;
pub use zarrs_metadata::v3::{
    ArrayMetadataV3, ZARR_NAN_BF16, ZARR_NAN_F16, ZARR_NAN_F32, ZARR_NAN_F64,
};
pub use zarrs_metadata::{
    ArrayMetadata, ChunkKeySeparator, DataTypeSize, DimensionName, Endianness, FillValueMetadata,
};
#[cfg(feature = "blosc")]
use zarrs_plugin::ExtensionAliasesV2;
use zarrs_plugin::{ExtensionAliasesV3, ExtensionName, ZarrVersion};

pub use self::array_errors::{
    AdditionalFieldUnsupportedError, ArrayCreateError, ArrayError, ChunkRetrieveError,
};
pub use self::array_metadata_options::ArrayMetadataOptions;
pub use self::array_ops::{
    ArrayMutOps, ArrayOps, SyncArrayReadOps, SyncArrayUpdateOps, SyncArrayWriteOps,
};
#[cfg(feature = "async")]
pub use self::array_ops::{AsyncArrayReadOps, AsyncArrayUpdateOps, AsyncArrayWriteOps};
use self::chunk_grid::RegularChunkGrid;
pub use self::codec::{CodecChain, CodecChainBound};
pub use self::element::{Element, ElementError, ElementOwned};
pub use self::element_order::ElementOrder;
pub use self::from_array_bytes::FromArrayBytes;
pub use self::into_array_bytes::IntoArrayBytes;
pub use self::storage_transformer::{
    StorageTransformerChain, StorageTransformerCreateError, StorageTransformerTraits,
};
pub use self::tensor::{Tensor, TensorError};

/// Convert a [`ChunkShape`] reference to an [`ArrayShape`].
#[must_use]
pub fn chunk_shape_to_array_shape(chunk_shape: &[std::num::NonZeroU64]) -> ArrayShape {
    chunk_shape.iter().map(|i| i.get()).collect()
}

/// A Zarr array.
///
/// ## Initilisation
/// The easiest way to create a *new* Zarr V3 array is with an [`ArrayBuilder`].
/// Alternatively, a new Zarr V2 or Zarr V3 array can be created with [`Array::new_with_metadata`].
///
/// An *existing* Zarr V2 or Zarr V3 array can be initialised with [`Array::open`] or [`Array::open_opt`] with metadata read from the store.
///
/// [`Array`] initialisation will error if [`ArrayMetadata`] contains:
///  - unsupported extension points, including extensions which are supported by `zarrs` but have not been enabled with the appropriate features gates, or
///  - incompatible codecs (e.g. codecs in wrong order, codecs incompatible with data type, etc.),
///  - a chunk grid incompatible with the array shape,
///  - a fill value incompatible with the data type, or
///  - the metadata is in invalid in some other way.
///
/// ## Array Metadata
/// Array metadata **must be explicitly stored** with [`store_metadata`](Array::store_metadata) if an array is newly created or its metadata has been mutated.
///
/// The underlying metadata of an [`Array`] can be accessed with [`metadata`](Array::metadata) or [`metadata_opt`](Array::metadata_opt).
/// The latter applies the array's [`ArrayMetadataOptions`], which can convert array metadata from Zarr V2 to V3, for example.
/// Use [`Array::with_metadata_options`] / [`ArrayMutOps::set_metadata_options`] to control them.
/// [`metadata_opt`](Array::metadata_opt) is used internally by [`store_metadata`](Array::store_metadata).
/// Use [`serde_json::to_string`] or [`serde_json::to_string_pretty`] on [`ArrayMetadata`] to convert it to a JSON string.
///
/// ### Immutable Array Metadata / Properties
///  - [`metadata`](Array::metadata): the underlying [`ArrayMetadata`] structure containing all array metadata
///  - [`data_type`](Array::data_type)
///  - [`fill_value`](Array::fill_value)
///  - [`chunk_grid`](Array::chunk_grid)
///  - [`chunk_key_encoding`](Array::chunk_key_encoding)
///  - [`codecs`](Array::codecs)
///  - [`storage_transformers`](Array::storage_transformers)
///  - [`path`](Array::path)
///  - [`dimensionality`](Array::dimensionality), see [Array Dimensionality](#array-dimensionality) below
///
/// ### Mutable Array Metadata
/// Do not forget to store metadata after mutation.
///  - [`shape`](Array::shape) / [`set_shape`](Array::set_shape) / [`set_shape_and_chunk_grid`](Array::set_shape_and_chunk_grid)
///  - [`attributes`](Array::attributes) / [`attributes_mut`](Array::attributes_mut)
///  - [`dimension_names`](Array::dimension_names) / [`set_dimension_names`](Array::set_dimension_names)
///
/// ### Array Dimensionality
/// The dimensionality of an array is **fixed** for the lifetime of an [`Array`].
/// It is established when the array is created or opened, and the data type, codec chain, chunk grid, chunk keys and dimension names are all bound to it.
///
/// An array can be resized within its dimensionality, but it cannot gain or lose dimensions:
/// [`set_shape`](Array::set_shape) and [`set_shape_and_chunk_grid`](Array::set_shape_and_chunk_grid) return [`ArrayCreateError::ChangedDimensionality`] if the new shape has a different number of dimensions.
///
/// ### `zarrs` Metadata
/// By default, the `zarrs` version and a link to its source code is written to the `_zarrs` attribute in array metadata when calling [`store_metadata`](Array::store_metadata).
/// Override this behaviour globally with [`Config::set_include_zarrs_metadata`](crate::config::Config::set_include_zarrs_metadata), or per array with [`Array::with_metadata_options`] / [`ArrayMutOps::set_metadata_options`].
///
/// ## Array Data
/// Array operations are divided into several categories based on the traits implemented for the backing [storage](crate::storage).
/// The core array methods are:
///  - [`[Async]SyncReadableStorageTraits`](crate::storage::SyncReadableStorageTraits): read array data and metadata
///    - [`retrieve_chunk_if_exists`](Array::retrieve_chunk_if_exists)
///    - [`retrieve_chunk`](Array::retrieve_chunk)
///    - [`retrieve_chunks`](Array::retrieve_chunks)
///    - [`retrieve_partial_chunk`](Array::retrieve_partial_chunk)
///    - [`retrieve_array_subset`](Array::retrieve_array_subset)
///    - [`retrieve_encoded_chunk`](Array::retrieve_encoded_chunk)
///    - [`partial_decoder`](Array::partial_decoder)
///  - [`[Async]SyncWritableStorageTraits`](crate::storage::SyncWritableStorageTraits): store/erase array data and metadata
///    - [`store_metadata`](Array::store_metadata)
///    - [`erase_metadata`](Array::erase_metadata)
///    - [`store_chunk`](Array::store_chunk)
///    - [`store_chunks`](Array::store_chunks)
///    - [`store_encoded_chunk`](Array::store_encoded_chunk)
///    - [`erase_chunk`](Array::erase_chunk)
///    - [`erase_chunks`](Array::erase_chunks)
///  - [`[Async]SyncReadableWritableStorageTraits`](crate::storage::SyncReadableWritableStorageTraits): store operations requiring reading *and* writing
///    - [`store_partial_chunk`](Array::store_partial_chunk)
///    - [`store_array_subset`](Array::store_array_subset)
///    - [`partial_encoder`](Array::partial_encoder)
///
/// `async_` prefix variants can be used with async stores (requires `async` feature).
///
/// [`ArrayCached`] offers the same operations, except with [Chunk Caching](#chunk-caching) support.
///
/// ### Store/Retrieve Element Representations
/// Array `retrieve_*` methods are generic over the return type.
/// For example, the following variants are available for retrieving chunks or array subsets:
/// - Raw bytes variants: [`ArrayBytes`]
/// - Typed element variants: e.g. `Vec<T>` where `T: Element`
/// - `ndarray` variants: `ndarray::ArrayD<T>` where `T: Element` (requires `ndarray` feature)
/// - `dlpack` variants: [`Tensor`], where a `Tensor<'static>` is convertible into a `DLPack` managed tensor (requires `dlpack` feature)
///
/// Similarly, array `store_*` methods are generic over the input type.
///
/// ### Element Order
/// Generic `retrieve_*` methods return, and `store_*` methods take, elements in the [`ElementOrder`] of the array, which is row-major ([`ElementOrder::C`]) by default.
/// Use [`with_element_order`](Array::with_element_order) or [`set_element_order`](Array::set_element_order) to read and write column-major ([`ElementOrder::F`]) elements, such as for Fortran or MATLAB interoperability.
/// `ndarray` arrays and [`Tensor`]s carry their own layout: they are returned with a layout in the array's order, and stored by their logical elements in either order.
/// Fixed length data is decoded directly into column-major output, which is cheapest for chunks encoded with a `transpose` codec (e.g. Zarr V2 arrays with `"order": "F"`).
///
/// ### Codec Options
/// The [`CodecOptions`] of an array control checksum validation, storing empty chunks, and partial encoding.
/// Set them with [`with_codec_options`](Array::with_codec_options) or [`set_codec_options`](Array::set_codec_options).
/// All encode/decode operations also take [`Resources`] to set their compute target.
/// In-memory codec methods receive only [`ComputeResources`].
/// Codec-specific options (e.g. [`ShardingCodecOptions`](codec::array_to_bytes::sharding::ShardingCodecOptions)) are set via [`CodecSpecificOptions`] and set at the array level with [`with_codec_specific_options`](Array::with_codec_specific_options) or [`set_codec_specific_options`](Array::set_codec_specific_options).
///
/// - **[`CodecOptions`]** — settings applied to every encode/decode operation of the array.
///   Controls checksum validation, storing empty chunks, and partial encoding.
///   Use [`with_codec_options`](Array::with_codec_options) for a copy of the array with non-default [`CodecOptions`].
///
/// - **[`CodecSpecificOptions`]** — codec-specific configuration applied when the codec chain is bound to the array.
///   Used to pass options that are specific to a particular codec, such as [`ShardingCodecOptions`](codec::ShardingCodecOptions).
///   Apply these via [`with_codec_specific_options`](Array::with_codec_specific_options) or [`set_codec_specific_options`](Array::set_codec_specific_options).
///
///   ```rust,ignore
///   use zarrs::array::{CodecSpecificOptions, codec::ShardingCodecOptions};
///   
///   let opts = CodecSpecificOptions::default().with_option(
///     ShardingCodecOptions::default().with_some_option(...)
///   );
///   
///   array.set_codec_specific_options(&opts);
///   ```
///
/// ### Chunks and Array Subsets
/// Several convenience methods are available for querying the underlying chunk grid:
///  - [`chunk_origin`](Array::chunk_origin)
///  - [`chunk_shape`](Array::chunk_shape)
///  - [`chunk_subset`](Array::chunk_subset)
///  - [`chunk_subset_bounded`](Array::chunk_subset_bounded)
///  - [`chunks_subset`](Array::chunks_subset) / [`chunks_subset_bounded`](Array::chunks_subset_bounded)
///  - [`chunks_in_array_subset`](Array::chunks_in_array_subset)
///
/// Codec-defined subchunk grids and codecs are ordered from outermost to innermost. Query them with
/// [`subchunk_grids`](Array::subchunk_grids),
/// [`subchunk_grid_at_level`](Array::subchunk_grid_at_level),
/// [`subchunk_shape_at_level`](Array::subchunk_shape_at_level),
/// [`subchunk_codecs`](Array::subchunk_codecs), and
/// [`subchunk_codec_at_level`](Array::subchunk_codec_at_level).
/// The [`subchunk_grid`](Array::subchunk_grid), [`subchunk_shape`](Array::subchunk_shape), and
/// [`subchunk_codec`](Array::subchunk_codec) methods select level zero.
///
/// A level is a [`ChunkGridDecoded`], which distinguishes a grid resolvable for the whole array
/// ([`Array`](ChunkGridDecoded::Array)) from one that is only resolvable per chunk
/// ([`ChunkLocal`](ChunkGridDecoded::ChunkLocal), see
/// [`local_subchunk_grid`](SyncArrayReadOps::local_subchunk_grid)) and from an absent grid
/// ([`None`](ChunkGridDecoded::None)).
/// Use [`as_chunk_grid`](ChunkGridDecoded::as_chunk_grid) when only the globally resolvable case
/// is of interest.
///
/// Note that the chunk grid is not considered a subchunk grid.
/// For a typical `sharding_indexed` encoded array, the level zero subchunk grid will be aligned to the subchunks within each shard.
///
/// ### Selecting Elements and Chunks
/// Methods that take an array subset, chunks, or an indexer accept an [`ArraySubset`] or ranges.
/// The shape of the array is not needed to select all of it, or all of a dimension:
/// - `..` is everything,
/// - a list has a range per dimension, such as `[5.., 2..]`, and
/// - [`subset!`](crate::array::subset) creates a list of ranges of different types, such as `subset![0..5, ..]`.
///
/// A range without an end extends to the end of what the method indexes: the array for an array subset, the chunk for a partial chunk, or the chunk grid for chunks.
/// Ranges with an end are not clamped, so `..10` is equivalent to `0..10`.
///
/// ```rust
/// # use std::sync::Arc;
/// # use zarrs::array::{Array, ArrayBuilder, Resources, data_type, subset};
/// # let store = Arc::new(zarrs::storage::store::MemoryStore::new());
/// # let array = ArrayBuilder::new(vec![8, 8], vec![4, 4], data_type::uint8(), 0u8).build(store, "/array")?;
/// # let resources = Resources::default();
/// // The whole array
/// let elements: Vec<u8> = array.retrieve_array_subset(&.., &resources)?;
/// # assert_eq!(elements.len(), 64);
/// // The first 5 rows
/// let elements: Vec<u8> = array.retrieve_array_subset(&subset![0..5, ..], &resources)?;
/// # assert_eq!(elements.len(), 40);
/// // The first 3 columns of a chunk
/// let elements: Vec<u8> = array.retrieve_partial_chunk(&[0, 0], &subset![.., 0..3], &resources)?;
/// # assert_eq!(elements.len(), 12);
/// // Every chunk
/// array.erase_chunks(&.., &resources)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// [`subset_all`](Array::subset_all) returns the [`ArraySubset`] spanning the entire array.
///
/// ## Example: Update an Array Chunk-by-Chunk (in Parallel)
/// In the below example, an array is updated chunk-by-chunk in parallel.
/// This makes use of [`chunk_subset_bounded`](Array::chunk_subset_bounded) to retrieve and store only the subset of chunks that are within the array bounds.
/// This can occur when a regular chunk grid does not evenly divide the array shape, for example.
///
/// ```rust
/// # use std::sync::Arc;
/// # use zarrs::array::{Array, ArrayBytes, ArrayIndices, Indexer, Resources};
/// # use zarrs::array::ArraySubset;
/// # use zarrs::array::iterators::Indices;
/// # use rayon::iter::{IntoParallelIterator, ParallelIterator};
/// # let store = Arc::new(zarrs_filesystem::SyncFilesystemStore::new("tests/data/array_write_read.zarr")?);
/// # let array = Array::open(store, "/group/array")?;
/// // Get an iterator over the chunk indices
/// //   The array shape must have been set (i.e. non-zero), otherwise the
/// //   iterator will be empty
/// let chunk_grid_shape = array.chunk_grid_shape();
/// let chunks: Indices = ArraySubset::new_with_shape(chunk_grid_shape).indices();
///
/// let resources = Resources::default();
///
/// // Iterate over chunk indices (in parallel)
/// chunks.into_par_iter().try_for_each(|chunk_indices: ArrayIndices| {
///     // Retrieve the array subset of the chunk within the array bounds
///     //   This partially decodes chunks that extend beyond the array end
///     let subset: ArraySubset = array.chunk_subset_bounded(&chunk_indices)?;
///     let chunk_bytes: ArrayBytes = array.retrieve_array_subset(&subset, &resources)?;
///
///     // ... Update the chunk bytes
///
///     // Write the updated chunk
///     //   Elements beyond the array bounds in straddling chunks are left
///     //   unmodified or set to the fill value if the chunk did not exist.
///     array.store_array_subset(&subset, chunk_bytes, &resources)
/// })?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// ## Optimising Writes
/// For optimum write performance, an array should be written using [`store_chunk`](Array::store_chunk) or [`store_chunks`](Array::store_chunks) where possible.
///
/// [`store_partial_chunk`](Array::store_partial_chunk) and [`store_array_subset`](Array::store_array_subset) may incur decoding overhead, and they require careful usage if executed in parallel (see [Parallel Writing](#parallel-writing) below).
/// However, these methods will use a fast path and avoid decoding if the subset covers entire chunks.
///
/// ### Direct IO (Linux)
/// If using Linux, enabling direct IO with the [`SyncFilesystemStore`](https://docs.rs/zarrs_filesystem/latest/zarrs_filesystem/struct.SyncFilesystemStore.html) may improve write performance.
///
/// Currently, the most performant path for uncompressed writing is to reuse page aligned buffers via [`store_encoded_chunk`](Array::store_encoded_chunk).
/// See [`zarrs` GitHub issue #58](https://github.com/zarrs/zarrs/pull/58) for a discussion on this method.
//  TODO: Add example?
///
/// ### Parallel Writing
/// `zarrs` does not currently offer a "synchronisation" API for locking chunks or array subsets.
///
/// **It is the responsibility of `zarrs` consumers to ensure that a chunk is not written to concurrently with any other read or write of that chunk**.
///
/// Reads and writes of *different* chunks may proceed concurrently.
///
/// If a chunk is written more than once, its element values depend on whichever operation wrote to the chunk last.
/// The [`store_partial_chunk`](Array::store_partial_chunk) and [`store_array_subset`](Array::store_array_subset) methods and their variants internally retrieve, update, and store chunks.
/// So do [`partial_encoder`](Array::partial_encoder)s, which may be used internally by the above methods.
///
/// It is the responsibility of `zarrs` consumers to ensure that:
///   - [`store_array_subset`](Array::store_array_subset) is not called concurrently on array subsets sharing chunks,
///   - [`store_partial_chunk`](Array::store_partial_chunk) is not called concurrently on the same chunk,
///   - [`partial_encoder`](Array::partial_encoder)s are not created or used concurrently for the same chunk,
///   - or any combination of the above are called concurrently on the same chunk.
///
/// **Partial writes to a chunk may be lost if these rules are not respected.**
///
/// Retrieving a chunk while it is being written is unsupported for the same reason, but fails differently: the retrieval may observe the chunk in any state, including a partially written one.
/// With an [`ArrayCached`], it may also leave the pre-write value cached indefinitely, because the write invalidates the cache before the retrieval inserts into it.
///
/// ## Optimising Reads
/// It is fastest to load arrays using [`retrieve_chunk`](Array::retrieve_chunk) or [`retrieve_chunks`](Array::retrieve_chunks) where possible.
/// In contrast, the [`retrieve_partial_chunk`](Array::retrieve_partial_chunk) and [`retrieve_array_subset`](Array::retrieve_array_subset) may use partial decoders which can be less efficient with some codecs/stores.
/// Like their write counterparts, these methods will use a fast path if subsets cover entire chunks.
///
/// **Standard [`Array`] retrieve methods do not perform any caching**.
/// For this reason, retrieving multiple subsets in a chunk with [`retrieve_partial_chunk`](Array::retrieve_partial_chunk) is very inefficient and strongly discouraged.
/// For example, consider that a compressed chunk may need to be retrieved and decoded in its entirety even if only a small part of the data is needed.
/// In such situations, prefer to initialise a partial decoder for a chunk with [`partial_decoder`](Array::partial_decoder) and then retrieve multiple chunk subsets with [`partial_decode`](zarrs_codec::SyncArrayPartialDecoderTraits::partial_decode).
/// The underlying codec chain will use a cache where efficient to optimise multiple partial decoding requests (see [`CodecChain`]).
/// Another alternative is to use [Chunk Caching](#chunk-caching).
///
/// ### Chunk Caching
/// Refer to the [`cache`] module.
///
/// ## Reading Sharded Arrays
/// The `sharding_indexed` codec ([`ShardingCodec`](codec::array_to_bytes::sharding)) enables multiple subchunks ("inner chunks") to be stored in a single chunk ("shard").
/// With a sharded array, the [`chunk_grid`](Array::chunk_grid) and chunk indices in store/retrieve methods reference the chunks ("shards") of an array.
///
/// [`Array`] provides methods to query if an array is sharded and retrieve the subchunk shape.
/// Additionally, the *subchunk grid* can be queried, which is a [`ChunkGrid`](chunk_grid) where chunk indices refer to subchunks rather than shards.
///
/// [`SyncArrayReadOps`] adds methods to conveniently access the data in a sharded array:
///  - [`retrieve_subchunk`](SyncArrayReadOps::retrieve_subchunk)
///  - [`retrieve_subchunks`](SyncArrayReadOps::retrieve_subchunks)
///
/// For unsharded arrays, these methods gracefully fallback to referencing standard chunks.
///
/// ## Parallelism and Concurrency
/// ### Sync API
/// Codecs run in parallel using a dedicated threadpool.
/// Array store and retrieve methods will also run in parallel when they involve multiple chunks.
/// `zarrs` will automatically choose where to prioritise parallelism between codecs/chunks based on the codecs and number of chunks.
///
/// By default, all available CPU cores will be used (where possible/efficient).
/// Concurrency can be limited per operation with the [`Resources`] argument (see [`Resources::set_compute_target`]).
///
/// ### Async API
/// This crate is async runtime-agnostic.
/// Async methods do not spawn tasks internally, so asynchronous storage calls are concurrent but not parallel.
/// Codec encoding and decoding operations still execute in parallel (where supported) in an asynchronous context.
///
/// Due the lack of parallelism, methods like [`async_retrieve_array_subset`](Array::async_retrieve_array_subset) or [`async_retrieve_chunks`](Array::async_retrieve_chunks) do not parallelise over chunks and can be slow compared to the sync API.
/// Parallelism over chunks can be achieved by spawning tasks outside of `zarrs`.
/// A crate like [`async-scoped`](https://crates.io/crates/async-scoped) can enable spawning non-`'static` futures.
/// If executing many tasks concurrently, consider reducing the [`compute_target`](Resources::set_compute_target) of each task.
///
/// ## Custom Extensions
/// `zarrs` can be extended with custom data types, codecs, chunk grids, chunk key encodings, and storage transformers.
/// The best way to learn how to create extensions is to study the source code of existing extensions in the `zarrs` crate.
/// [The `zarrs` book](https://book.zarrs.dev) also has a chapter on creating custom extensions.
///
/// `zarrs` uses a plugin system to create extension point implementations (e.g. data types, codecs, chunk grids, chunk key encodings, and storage transformers) from metadata.
/// Plugins are registered at compile time using the [`inventory`] crate.
/// Runtime plugins are also supported, which take precedence over compile-time plugins.
/// Each plugin has a name matching function that identifies whether it should handle given metadata.
///
/// Extensions support name aliases, which can be tied to specific Zarr versions.
/// This allows experimental codecs (e.g. `zarrs.zfp`) to be later promoted to registered Zarr codecs (e.g. `zfp`) without breaking support for older arrays.
/// The aliasing system allows matching against string aliases or regex patterns.
///
/// The key traits for each extension type are:
/// - Data types ([`zarrs_data_type`]): [`DataTypeTraits`], [`DataTypeTraitsV2`], [`DataTypeTraitsV3`]
/// - Codecs ([`zarrs_codec`]): [`CodecTraits`], [`CodecTraitsV2`], [`CodecTraitsV3`])
///   - Array-to-array codecs: [`UnboundArrayToArrayCodecTraits`] and bound [`ArrayToArrayCodecTraits`]
///     - [`SyncArrayPartialEncoderTraits`], [`AsyncArrayPartialEncoderTraits`]
///     - [`SyncArrayPartialDecoderTraits`], [`AsyncArrayPartialDecoderTraits`]
///   - Array-to-bytes codecs: [`UnboundArrayToBytesCodecTraits`] and bound [`ArrayToBytesCodecTraits`]
///     - [`SyncBytesPartialEncoderTraits`], [`AsyncBytesPartialEncoderTraits`]
///     - [`SyncBytesPartialDecoderTraits`], [`AsyncBytesPartialDecoderTraits`]
///   - Bytes-to-bytes codecs: [`BytesToBytesCodecTraits`]
///     - [`SyncBytesPartialEncoderTraits`], [`AsyncBytesPartialEncoderTraits`]
///     - [`SyncBytesPartialDecoderTraits`], [`AsyncBytesPartialDecoderTraits`]
///   - Chunk grids ([`zarrs_chunk_grid`]): [`ChunkGridTraits`]
///   - Chunk key encodings ([`zarrs_chunk_key_encoding`]): [`ChunkKeyEncodingTraits`]
///   - Storage transformers ([`zarrs_storage_transformer`]): [`StorageTransformerTraits`]
///
/// Extensions are registered via the following:
/// - Data types: [`DataTypePluginV2`](zarrs_data_type::DataTypePluginV2), [`DataTypePluginV3`](zarrs_data_type::DataTypePluginV3) [`DataTypeRuntimePluginV2`](zarrs_data_type::DataTypeRuntimePluginV2), [`DataTypeRuntimePluginV3`](zarrs_data_type::DataTypeRuntimePluginV3)
/// - Codecs: [`CodecPluginV3`](zarrs_codec::CodecPluginV3), [`CodecPluginV2`](zarrs_codec::CodecPluginV2), [`CodecRuntimePluginV2`](zarrs_codec::CodecRuntimePluginV2), [`CodecRuntimePluginV3`](zarrs_codec::CodecRuntimePluginV3)
/// - Chunk grids: [`ChunkGridPlugin`](zarrs_chunk_grid::ChunkGridPlugin), [`ChunkGridRuntimePlugin`](zarrs_chunk_grid::ChunkGridRuntimePlugin)
/// - Chunk key encodings: [`ChunkKeyEncodingPlugin`](zarrs_chunk_key_encoding::ChunkKeyEncodingPlugin), [`ChunkKeyEncodingRuntimePlugin`](zarrs_chunk_key_encoding::ChunkKeyEncodingRuntimePlugin)
/// - Storage transformers: [`StorageTransformerPlugin`](zarrs_storage_transformer::StorageTransformerPlugin), [`StorageTransformerRuntimePlugin`](zarrs_storage_transformer::StorageTransformerRuntimePlugin)
#[derive(Debug)]
pub struct Array<TStorage: ?Sized> {
    /// The storage (including storage transformers).
    storage: Arc<TStorage>,
    /// The path of the array in a store.
    path: NodePath,
    /// The data type of the Zarr array.
    data_type: DataType,
    /// The chunk grid of the Zarr array.
    chunk_grid: ChunkGrid,
    /// The subchunk grid hierarchy exposed by the codec chain, outermost first.
    subchunk_grids: Vec<zarrs_codec::ChunkGridDecoded>,
    /// The subchunk codec hierarchy exposed by the codec chain, outermost first.
    subchunk_codecs: Vec<ArrayToBytesCodec>,
    /// The mapping from chunk grid cell coordinates to keys in the underlying store.
    chunk_key_encoding: ChunkKeyEncoding,
    /// Provides an element value to use for uninitialised portions of the Zarr array. It encodes the underlying data type.
    fill_value: FillValue,
    /// Specifies a list of codecs to be used for encoding and decoding chunks.
    codecs: Arc<CodecChain>,
    /// The codec chain bound to this array's data type, fill value, and codec-specific options.
    codecs_bound: Arc<CodecChainBound>,
    /// The codec-specific options the codec chain is bound with.
    codec_specific_options: CodecSpecificOptions,
    /// An optional list of storage transformers.
    storage_transformers: StorageTransformerChain,
    /// An optional list of dimension names.
    dimension_names: Option<Vec<DimensionName>>,
    /// Metadata used to create the array.
    metadata: Arc<ArrayMetadata>,
    /// Options
    codec_options: CodecOptions,
    /// Preferred minimum concurrency for multi-chunk operations.
    chunk_concurrent_minimum: usize,
    /// The order of the elements that array operations decode into and encode from.
    element_order: ElementOrder,
    metadata_options: ArrayMetadataOptions,
    metadata_erase_version: MetadataEraseVersion,
}

impl<TStorage: ?Sized> Clone for Array<TStorage> {
    fn clone(&self) -> Self {
        Self {
            storage: self.storage.clone(),
            path: self.path.clone(),
            data_type: self.data_type.clone(),
            chunk_grid: self.chunk_grid.clone(),
            subchunk_grids: self.subchunk_grids.clone(),
            subchunk_codecs: self.subchunk_codecs.clone(),
            chunk_key_encoding: self.chunk_key_encoding.clone(),
            fill_value: self.fill_value.clone(),
            codecs: self.codecs.clone(),
            codecs_bound: self.codecs_bound.clone(),
            codec_specific_options: self.codec_specific_options.clone(),
            storage_transformers: self.storage_transformers.clone(),
            dimension_names: self.dimension_names.clone(),
            metadata: self.metadata.clone(),
            codec_options: self.codec_options,
            chunk_concurrent_minimum: self.chunk_concurrent_minimum,
            element_order: self.element_order,
            metadata_options: self.metadata_options,
            metadata_erase_version: self.metadata_erase_version,
        }
    }
}

impl<TStorage: ?Sized> Array<TStorage> {
    /// Replace the storage backing an array.
    pub fn with_storage<TStorage2: ?Sized>(&self, storage: Arc<TStorage2>) -> Array<TStorage2> {
        Array {
            storage,
            path: self.path.clone(),
            data_type: self.data_type.clone(),
            chunk_grid: self.chunk_grid.clone(),
            subchunk_grids: self.subchunk_grids.clone(),
            subchunk_codecs: self.subchunk_codecs.clone(),
            chunk_key_encoding: self.chunk_key_encoding.clone(),
            fill_value: self.fill_value.clone(),
            codecs: self.codecs.clone(),
            codecs_bound: self.codecs_bound.clone(),
            codec_specific_options: self.codec_specific_options.clone(),
            storage_transformers: self.storage_transformers.clone(),
            dimension_names: self.dimension_names.clone(),
            metadata: self.metadata.clone(),
            codec_options: self.codec_options,
            chunk_concurrent_minimum: self.chunk_concurrent_minimum,
            element_order: self.element_order,
            metadata_options: self.metadata_options,
            metadata_erase_version: self.metadata_erase_version,
        }
    }

    /// Create an array in `storage` at `path` with `metadata`.
    /// This does **not** write to the store, use [`store_metadata`](Array<SyncWritableStorageTraits>::store_metadata) to write `metadata` to `storage`.
    ///
    /// # Errors
    /// Returns [`ArrayCreateError`] if:
    ///  - any metadata is invalid or,
    ///  - a plugin (e.g. data type/chunk grid/chunk key encoding/codec/storage transformer) is invalid.
    pub fn new_with_metadata(
        storage: Arc<TStorage>,
        path: &str,
        metadata: ArrayMetadata,
    ) -> Result<Self, ArrayCreateError> {
        let path = NodePath::new(path)?;

        match metadata {
            ArrayMetadata::V3(v3) => Self::new_with_metadata_v3(storage, path, v3),
            ArrayMetadata::V2(v2) => Self::new_with_metadata_v2(storage, path, v2),
        }
    }

    /// Create an array from V3 metadata.
    fn new_with_metadata_v3(
        storage: Arc<TStorage>,
        path: NodePath,
        v3: ArrayMetadataV3,
    ) -> Result<Self, ArrayCreateError> {
        // Create codec chain from V3 metadata
        let codecs = Arc::new(
            CodecChain::from_metadata(&v3.codecs).map_err(ArrayCreateError::CodecsCreateError)?,
        );
        Self::new_with_codec_chain(storage, path, v3, codecs, CodecSpecificOptions::default())
    }

    /// Create an array from V3 metadata, a pre-built codec chain, and codec-specific options.
    ///
    /// Used by [`ArrayBuilder`](crate::array::ArrayBuilder) to preserve the original codec objects
    /// with their runtime options without round-tripping through metadata deserialisation.
    pub(crate) fn new_with_codec_chain(
        storage: Arc<TStorage>,
        path: NodePath,
        v3: ArrayMetadataV3,
        codecs: Arc<CodecChain>,
        codec_specific_options: CodecSpecificOptions,
    ) -> Result<Self, ArrayCreateError> {
        // Create data type from V3 metadata
        let data_type = DataType::from_metadata(&v3.data_type)
            .map_err(ArrayCreateError::DataTypeCreateError)?;

        // Create fill value from V3 metadata
        let fill_value = data_type.fill_value_v3(&v3.fill_value).map_err(|_| {
            ArrayCreateError::InvalidFillValueMetadata {
                data_type_name: v3.data_type.name().to_string(),
                fill_value_metadata: v3.fill_value.clone(),
            }
        })?;

        // Create bound codecs
        let codecs_bound = codecs.with_context(
            data_type.clone(),
            Some(fill_value.clone()),
            &codec_specific_options,
        )?;

        // Create chunk grid
        let chunk_grid = ChunkGrid::from_metadata(&v3.chunk_grid, &v3.shape)
            .map_err(ArrayCreateError::ChunkGridCreateError)?;
        if chunk_grid.dimensionality() != v3.shape.len() {
            return Err(ArrayCreateError::InvalidChunkGridDimensionality(
                chunk_grid.dimensionality(),
                v3.shape.len(),
            ));
        }
        let (subchunk_grids, subchunk_codecs) = match codecs_bound.as_subchunking() {
            Some(codec) => (
                codec.decoded_subchunk_grids((&chunk_grid).into())?,
                codec.subchunk_codecs(),
            ),
            None => (Vec::new(), Vec::new()),
        };

        // Create storage transformers
        let storage_transformers =
            StorageTransformerChain::from_metadata(&v3.storage_transformers, &path)
                .map_err(ArrayCreateError::StorageTransformersCreateError)?;

        // Create chunk key encoding
        let chunk_key_encoding = ChunkKeyEncoding::from_metadata(&v3.chunk_key_encoding)
            .map_err(ArrayCreateError::ChunkKeyEncodingCreateError)?;

        // Validate dimension names
        if let Some(dimension_names) = &v3.dimension_names
            && dimension_names.len() != v3.shape.len()
        {
            return Err(ArrayCreateError::InvalidDimensionNames(
                dimension_names.len(),
                v3.shape.len(),
            ));
        }

        let (codec_options, chunk_concurrent_minimum, metadata_options, metadata_erase_version) = {
            let config = global_config();
            (
                config.codec_options(),
                config.chunk_concurrent_minimum(),
                config.array_metadata_options(),
                config.metadata_erase_version(),
            )
        };

        Ok(Self {
            storage,
            path,
            data_type,
            chunk_grid,
            subchunk_grids,
            subchunk_codecs,
            chunk_key_encoding,
            fill_value,
            codecs,
            codecs_bound,
            codec_specific_options,
            storage_transformers,
            dimension_names: v3.dimension_names.clone(),
            metadata: Arc::new(ArrayMetadata::V3(v3)),
            codec_options,
            chunk_concurrent_minimum,
            element_order: ElementOrder::C,
            metadata_options,
            metadata_erase_version,
        })
    }

    /// Create an array from V2 metadata.
    ///
    /// This uses the plugin system directly without converting the entire V2 metadata to V3.
    fn new_with_metadata_v2(
        storage: Arc<TStorage>,
        path: NodePath,
        v2: ArrayMetadataV2,
    ) -> Result<Self, ArrayCreateError> {
        use zarrs_metadata::v2::data_type_metadata_v2_to_endianness;

        // Create data type from V2 metadata directly using the plugin system
        let data_type =
            DataType::from_metadata(&v2.dtype).map_err(ArrayCreateError::DataTypeCreateError)?;

        // Create chunk grid from V2 chunks
        let chunk_grid: ChunkGrid = Arc::new(
            RegularChunkGrid::new(v2.shape.clone(), v2.chunks.clone())
                .map_err(|e| ArrayCreateError::ChunkGridCreateError(e.into()))?,
        );

        // Create fill value from V2 metadata directly
        // The data type handles V2-specific quirks (null -> default, 0/1 -> bool, etc.)
        let fill_value = data_type.fill_value_v2(&v2.fill_value).map_err(|_| {
            let data_type_name = match &v2.dtype {
                DataTypeMetadataV2::Simple(s) => s.clone(),
                DataTypeMetadataV2::Structured(_) => data_type
                    .name_v3()
                    .map_or_else(String::new, Cow::into_owned),
            };
            ArrayCreateError::InvalidFillValueMetadata {
                data_type_name,
                fill_value_metadata: v2.fill_value.clone(),
            }
        })?;

        // Get endianness from V2 data type
        let endianness = data_type_metadata_v2_to_endianness(&v2.dtype)
            .map_err(|e| ArrayCreateError::UnsupportedZarrV2Array(e.to_string()))?;

        // Create codec chain from V2 filters and compressor using the plugin system
        // This handles some special cases for V2.
        let codecs = Arc::new(
            create_codec_chain_from_v2(
                v2.order,
                v2.shape.len(),
                &data_type,
                endianness,
                v2.filters.as_ref(),
                v2.compressor.as_ref(),
            )
            .map_err(|e| ArrayCreateError::UnsupportedZarrV2Array(e.to_string()))?,
        );
        let codec_specific_options = CodecSpecificOptions::default();
        let codecs_bound = codecs.with_context(
            data_type.clone(),
            Some(fill_value.clone()),
            &codec_specific_options,
        )?;
        let (subchunk_grids, subchunk_codecs) = match codecs_bound.as_subchunking() {
            Some(codec) => (
                codec.decoded_subchunk_grids((&chunk_grid).into())?,
                codec.subchunk_codecs(),
            ),
            None => (Vec::new(), Vec::new()),
        };

        // Create chunk key encoding from V2 dimension separator
        let chunk_key_encoding = Arc::new(V2ChunkKeyEncoding::new(v2.dimension_separator));

        // V2 has no storage transformers or dimension names
        let storage_transformers = StorageTransformerChain::default();

        let (codec_options, chunk_concurrent_minimum, metadata_options, metadata_erase_version) = {
            let config = global_config();
            (
                config.codec_options(),
                config.chunk_concurrent_minimum(),
                config.array_metadata_options(),
                config.metadata_erase_version(),
            )
        };

        Ok(Self {
            storage,
            path,
            data_type,
            chunk_grid,
            subchunk_grids,
            subchunk_codecs,
            chunk_key_encoding,
            fill_value,
            codecs,
            codecs_bound,
            codec_specific_options,
            storage_transformers,
            dimension_names: None,
            codec_options,
            chunk_concurrent_minimum,
            element_order: ElementOrder::C,
            metadata: Arc::new(ArrayMetadata::V2(v2)),
            metadata_options,
            metadata_erase_version,
        })
    }

    /// Rebind the codec chain with codec-specific options and return the updated array.
    ///
    /// Each codec in the chain, including codecs nested in other codecs, may read its own options type from `opts`.
    /// Codecs that do not recognise any option are left unchanged.
    /// This replaces any codec-specific options previously set on the array.
    ///
    /// # Errors
    /// Returns a [`CodecCreateError`] if the codec chain cannot be rebound.
    ///
    /// # Example
    /// ```rust,no_run
    /// # use std::sync::Arc;
    /// # use zarrs::array::Array;
    /// use zarrs::array::codec::ShardingCodecOptions;
    /// use zarrs_codec::CodecSpecificOptions;
    /// # let store = Arc::new(zarrs::storage::store::MemoryStore::new());
    /// # let array = Array::open(store, "/group/array")?;
    /// let opts = CodecSpecificOptions::default()
    ///     .with_option(ShardingCodecOptions::default());
    /// let array = array.with_codec_specific_options(&opts);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_codec_specific_options(
        &self,
        opts: &CodecSpecificOptions,
    ) -> Result<Self, CodecCreateError> {
        let mut array = self.clone();
        array.set_codec_specific_options(opts)?;
        Ok(array)
    }

    /// Set the array shape and chunk grid from chunk grid metadata.
    ///
    /// This method allows setting both the array shape and chunk grid simultaneously.
    /// Some chunk grids depend on the array shape (e.g. `rectilinear`), so this method ensures that the chunk grid is correctly configured for the new array shape.
    ///
    /// The dimensionality of an array is fixed once it has been created or opened, so
    /// `array_shape` must have the same length as the current [`shape`](ArrayOps::shape).
    ///
    /// # Errors
    /// Returns an [`ArrayCreateError`] if:
    ///  - `array_shape` changes the array dimensionality,
    ///  - the chunk grid is not compatible with `array_shape`, or
    ///  - the chunk grid metadata is invalid.
    ///
    /// # Safety
    /// This method does not validate that existing chunks in the store are compatible with the new chunk grid.
    /// If the chunk grid is changed such that existing chunks are no longer valid, subsequent read or write operations may fail or produce incorrect results.
    ///
    /// It is the caller's responsibility to ensure that the new chunk grid is compatible with any existing data in the store.
    /// This may involve deleting or rewriting existing chunks to match the new chunk grid.
    /// Use with caution!
    pub unsafe fn set_shape_and_chunk_grid(
        &mut self,
        array_shape: ArrayShape,
        chunk_grid_metadata: impl Into<builder::ArrayBuilderChunkGridMetadata>,
    ) -> Result<&mut Self, ArrayCreateError> {
        let chunk_grid_metadata: builder::ArrayBuilderChunkGridMetadata =
            chunk_grid_metadata.into();
        let chunk_grid_metadata = chunk_grid_metadata.to_metadata()?;

        // The dimensionality of an array is fixed once it exists: the codec chain, chunk keys and
        // dimension names are all bound to it. Checked before any mutation.
        if array_shape.len() != self.dimensionality() {
            return Err(ArrayCreateError::ChangedDimensionality(
                array_shape.len(),
                self.dimensionality(),
            ));
        }

        // Create the new chunk grid
        self.chunk_grid = ChunkGrid::from_metadata(&chunk_grid_metadata, &array_shape)
            .map_err(ArrayCreateError::ChunkGridCreateError)?;
        self.subchunk_grids = self
            .codecs_bound
            .as_subchunking()
            .map(|codec| codec.decoded_subchunk_grids((&self.chunk_grid).into()))
            .transpose()?
            .unwrap_or_default();

        // Update metadata based on version
        match Arc::make_mut(&mut self.metadata) {
            ArrayMetadata::V3(metadata) => {
                metadata.shape = array_shape;
                metadata.chunk_grid = chunk_grid_metadata;
            }
            ArrayMetadata::V2(metadata) => {
                let err = || {
                    ArrayCreateError::ChunkGridCreateError(ChunkGridCreateError::Other(
                        "Only regular chunk grids are supported in Zarr V2".to_string(),
                    ))
                };

                if !RegularChunkGrid::matches_name_v3(chunk_grid_metadata.name()) {
                    return Err(err());
                }
                let regular_chunk_grid_configuration = chunk_grid_metadata
                    .to_typed_configuration::<RegularBoundedChunkGridConfiguration>()
                    .map_err(|_| err())?;
                let regular_chunk_grid = RegularChunkGrid::new(
                    array_shape.clone(),
                    regular_chunk_grid_configuration.chunk_shape,
                )
                .map_err(|e| ArrayCreateError::ChunkGridCreateError(e.into()))?;
                metadata.shape = array_shape;
                metadata.chunks = regular_chunk_grid.chunk_shape().to_vec();
            }
        }
        Ok(self)
    }

    pub(crate) fn fill_value_metadata(&self) -> FillValueMetadata {
        self.data_type
            .metadata_fill_value(&self.fill_value)
            .expect("data type and fill value are compatible")
    }

    /// Convert the array to Zarr V3.
    ///
    /// # Errors
    /// Returns a [`ArrayMetadataV2ToV3Error`] if the metadata is not compatible with Zarr V3 metadata.
    pub fn to_v3(self) -> Result<Self, ArrayMetadataV2ToV3Error> {
        let ArrayMetadata::V2(metadata) = &*self.metadata else {
            return Ok(self);
        };
        let mut metadata = array_metadata_v2_to_v3(metadata)?;
        // Zarr V2 metadata has no dimension names to convert, so take the array's.
        metadata.dimension_names.clone_from(&self.dimension_names);
        Ok(Self {
            metadata: Arc::new(ArrayMetadata::V3(metadata)),
            ..self
        })
    }

    /// Reject the array if it contains unsupported extensions or additional fields with `"must_understand": true`.
    fn validate_metadata(metadata: &ArrayMetadata) -> Result<(), ArrayCreateError> {
        match &metadata {
            ArrayMetadata::V2(_) => {}
            ArrayMetadata::V3(_metadata) => {
                // for extension in &metadata.extensions {
                //     if extension.must_understand() {
                //         return Err(ArrayCreateError::AdditionalFieldUnsupportedError(
                //             AdditionalFieldUnsupportedError::new(
                //                 extension.name().to_string(),
                //                 extension
                //                     .configuration()
                //                     .map(|configuration| {
                //                         serde_json::Value::Object(configuration.clone().into())
                //                     })
                //                     .unwrap_or_default(),
                //             ),
                //         ));
                //     }
                // }
            }
        }

        match metadata {
            ArrayMetadata::V2(_metadata) => {}
            ArrayMetadata::V3(metadata) => {
                let additional_fields = &metadata.additional_fields;
                for (name, field) in additional_fields {
                    if field.must_understand() {
                        return Err(ArrayCreateError::AdditionalFieldUnsupportedError(
                            AdditionalFieldUnsupportedError::new(
                                name.clone(),
                                field.as_value().clone(),
                            ),
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Get the default name for a codec by creating an instance from metadata.
///
/// Returns the default name if the codec can be created, otherwise returns the input name.
#[must_use]
fn codec_default_name(metadata: &MetadataV3, version: impl Into<ZarrVersion>) -> Cow<'static, str> {
    let version: ZarrVersion = version.into();
    if let Ok(codec) = Codec::from_metadata(metadata)
        && let Some(name) = codec.name(version)
    {
        return name;
    }
    Cow::Owned(metadata.name().to_string())
}

fn extension_metadata(name: String, configuration: Configuration) -> MetadataV3 {
    if configuration.is_empty() {
        MetadataV3::new(name)
    } else {
        MetadataV3::new_with_configuration(name, configuration)
    }
}

/// Get the default name for a chunk grid by creating an instance from metadata.
///
/// Returns the default name if the chunk grid can be created, otherwise returns the input name.
#[must_use]
fn chunk_grid_default_name(
    metadata: &MetadataV3,
    array_shape: &ArrayShape,
    version: impl Into<ZarrVersion>,
) -> Cow<'static, str> {
    let version = version.into();
    if let Ok(chunk_grid) = ChunkGrid::from_metadata(metadata, array_shape)
        && let Some(name) = chunk_grid.name(version)
    {
        return name;
    }
    Cow::Owned(metadata.name().to_string())
}

/// Get the default name for a chunk key encoding by creating an instance from metadata.
///
/// Returns the default name if the chunk key encoding can be created, otherwise returns the input name.
#[must_use]
fn chunk_key_encoding_default_name(
    metadata: &MetadataV3,
    version: impl Into<ZarrVersion>,
) -> Cow<'static, str> {
    let version = version.into();
    if let Ok(chunk_key_encoding) = ChunkKeyEncoding::from_metadata(metadata)
        && let Some(name) = chunk_key_encoding.name(version)
    {
        return name;
    }
    Cow::Owned(metadata.name().to_string())
}

/// Get the default name for a storage transformer by creating an instance from metadata.
///
/// Returns the default name if the storage transformer can be created, otherwise returns the input name.
#[must_use]
fn storage_transformer_default_name(
    metadata: &MetadataV3,
    path: &crate::node::NodePath,
    version: impl Into<ZarrVersion>,
) -> Cow<'static, str> {
    let version = version.into();
    if let Ok(transformer) = storage_transformer::try_create_storage_transformer(metadata, path)
        && let Some(name) = transformer.name(version)
    {
        return name;
    }
    Cow::Owned(metadata.name().to_string())
}

mod array_sync_readable;

#[cfg(feature = "async")]
mod array_async_readable;

/// Transmute from `&[u8]` to `Vec<T>`.
#[must_use]
pub fn convert_from_bytes_slice<T: bytemuck::Pod>(from: &[u8]) -> Vec<T> {
    bytemuck::allocation::pod_collect_to_vec(from)
}

/// Transmute from `Vec<u8>` to `Vec<T>`.
#[must_use]
pub fn transmute_from_bytes_vec<T: bytemuck::Pod>(from: Vec<u8>) -> Vec<T> {
    bytemuck::allocation::try_cast_vec(from)
        .unwrap_or_else(|(_err, from)| convert_from_bytes_slice(&from))
}

/// Convert from `&[T]` to `Vec<u8>`.
#[must_use]
pub fn convert_to_bytes_vec<T: bytemuck::NoUninit>(from: &[T]) -> Vec<u8> {
    bytemuck::allocation::pod_collect_to_vec(from)
}

/// Transmute from `Vec<T>` to `Vec<u8>`.
#[must_use]
pub fn transmute_to_bytes_vec<T: bytemuck::NoUninit>(from: Vec<T>) -> Vec<u8> {
    bytemuck::allocation::try_cast_vec(from)
        .unwrap_or_else(|(_err, from)| convert_to_bytes_vec(&from))
}

/// Transmute from `&[T]` to `&[u8]`.
#[must_use]
pub fn transmute_to_bytes<T: bytemuck::NoUninit>(from: &[T]) -> &[u8] {
    bytemuck::must_cast_slice(from)
}

pub use zarrs_chunk_grid::{ravel_indices, unravel_index};

#[cfg(feature = "ndarray")]
fn iter_u64_to_usize<'a, I: Iterator<Item = &'a u64>>(iter: I) -> Vec<usize> {
    iter.map(|v| usize::try_from(*v).unwrap())
        .collect::<Vec<_>>()
}

#[cfg(feature = "ndarray")]
/// Convert a vector of elements to an [`ndarray::ArrayD`].
///
/// # Errors
/// Returns an error if the length of `elements` is not equal to the product of the components in `shape`.
pub fn elements_to_ndarray<T>(
    shape: &[u64],
    elements: Vec<T>,
) -> Result<ndarray::ArrayD<T>, ArrayError> {
    let length = elements.len();
    ndarray::ArrayD::<T>::from_shape_vec(iter_u64_to_usize(shape.iter()), elements).map_err(|_| {
        ArrayError::CodecError(
            zarrs_codec::InvalidArrayShapeError::new(shape.to_vec(), length).into(),
        )
    })
}

#[cfg(feature = "ndarray")]
/// Convert a vector of bytes to an [`ndarray::ArrayD`].
///
/// # Errors
/// Returns an error if the length of `bytes` is not equal to the product of the components in `shape` and the size of `T`.
pub fn bytes_to_ndarray<T: bytemuck::Pod>(
    shape: &[u64],
    bytes: Vec<u8>,
) -> Result<ndarray::ArrayD<T>, ArrayError> {
    let expected_len = shape.iter().product::<u64>() * size_of::<T>() as u64;
    if bytes.len() as u64 != expected_len {
        return Err(ArrayError::InvalidBytesInputSize(bytes.len(), expected_len));
    }
    let elements = transmute_from_bytes_vec::<T>(bytes);
    elements_to_ndarray(shape, elements)
}

/// Create a codec chain from V2 filters and compressor using the plugin system.
///
/// This builds codec instances directly instead of creating them from V3 metadata.
/// Handles various special cases.
#[allow(clippy::too_many_lines)]
fn create_codec_chain_from_v2(
    order: zarrs_metadata::v2::ArrayMetadataV2Order,
    #[cfg_attr(not(feature = "transpose"), allow(unused_variables))] dimensionality: usize,
    #[cfg_attr(not(feature = "blosc"), allow(unused_variables))] data_type: &DataType,
    endianness: Option<zarrs_metadata::Endianness>,
    filters: Option<&Vec<zarrs_metadata::v2::MetadataV2>>,
    compressor: Option<&zarrs_metadata::v2::MetadataV2>,
) -> Result<CodecChain, crate::convert::ArrayMetadataV2ToV3Error> {
    use crate::convert::ArrayMetadataV2ToV3Error;

    let mut array_to_array: Vec<UnboundArrayToArrayCodec> = vec![];
    let mut array_to_bytes: Option<UnboundArrayToBytesCodec> = None;
    let mut bytes_to_bytes: Vec<BytesToBytesCodec> = vec![];

    // Insert transpose for F-order arrays
    #[cfg(feature = "transpose")]
    if order == zarrs_metadata::v2::ArrayMetadataV2Order::F {
        use self::codec::TransposeCodec;
        use zarrs_metadata_ext::codec::transpose::TransposeOrder;
        let f_order: Vec<usize> = (0..dimensionality).rev().collect();
        let transpose_order = unsafe {
            // SAFETY: f_order is valid (sequential indices in reverse)
            TransposeOrder::new(&f_order).unwrap_unchecked()
        };
        let transpose = Arc::new(TransposeCodec::new(transpose_order));
        array_to_array.push(transpose);
    }
    #[cfg(not(feature = "transpose"))]
    if order == zarrs_metadata::v2::ArrayMetadataV2Order::F {
        return Err(ArrayMetadataV2ToV3Error::Other(
            "transpose feature is required for F-order arrays".to_string(),
        ));
    }

    // Process filters
    if let Some(filters) = filters {
        for filter in filters {
            let codec = Codec::from_metadata(filter)
                .map_err(|e| ArrayMetadataV2ToV3Error::Other(e.to_string()))?;

            match codec {
                Codec::ArrayToArray(c) => {
                    array_to_array.push(c);
                }
                Codec::ArrayToBytes(c) => {
                    if array_to_bytes.is_some() {
                        return Err(ArrayMetadataV2ToV3Error::MultipleArrayToBytesCodecs);
                    }
                    array_to_bytes = Some(c);
                }
                Codec::BytesToBytes(c) => {
                    bytes_to_bytes.push(c);
                }
            }
        }
    }

    // Process compressor
    if let Some(compressor) = compressor {
        // Special handling for blosc to pass data type size
        #[cfg(feature = "blosc")]
        if self::codec::BloscCodec::matches_name_v2(compressor.id()) {
            use self::codec::BloscCodec;
            use zarrs_metadata_ext::codec::blosc::{
                BloscCodecConfigurationNumcodecs, BloscShuffleModeNumcodecs,
                codec_blosc_v2_numcodecs_to_v3,
            };

            let blosc_config = serde_json::from_value::<BloscCodecConfigurationNumcodecs>(
                serde_json::to_value(compressor.configuration())?,
            )?;

            let data_type_size = if blosc_config.shuffle == BloscShuffleModeNumcodecs::NoShuffle {
                None
            } else {
                match data_type {
                    DataType::Fixed(fixed) => Some(DataTypeSize::Fixed(fixed.size())),
                    DataType::Variable(_) => Some(DataTypeSize::Variable),
                    DataType::Optional(_) => None,
                    _ => None,
                }
            };

            let v3_config = codec_blosc_v2_numcodecs_to_v3(&blosc_config, data_type_size);
            let blosc = BloscCodec::new_with_configuration(&v3_config)
                .map_err(|e| ArrayMetadataV2ToV3Error::Other(e.to_string()))?;
            bytes_to_bytes.push(Arc::new(blosc));
        } else {
            let codec = Codec::from_metadata(compressor)
                .map_err(|e| ArrayMetadataV2ToV3Error::Other(e.to_string()))?;

            match codec {
                Codec::ArrayToArray(c) => {
                    array_to_array.push(c);
                }
                Codec::ArrayToBytes(c) => {
                    if array_to_bytes.is_some() {
                        return Err(ArrayMetadataV2ToV3Error::MultipleArrayToBytesCodecs);
                    }
                    array_to_bytes = Some(c);
                }
                Codec::BytesToBytes(c) => {
                    bytes_to_bytes.push(c);
                }
            }
        }
        #[cfg(not(feature = "blosc"))]
        {
            let codec = Codec::from_metadata(compressor)
                .map_err(|e| ArrayMetadataV2ToV3Error::Other(e.to_string()))?;

            match codec {
                Codec::ArrayToArray(c) => {
                    array_to_array.push(c);
                }
                Codec::ArrayToBytes(c) => {
                    if array_to_bytes.is_some() {
                        return Err(ArrayMetadataV2ToV3Error::MultipleArrayToBytesCodecs);
                    }
                    array_to_bytes = Some(c);
                }
                Codec::BytesToBytes(c) => {
                    bytes_to_bytes.push(c);
                }
            }
        }
    }

    // If no array-to-bytes codec, insert the bytes codec with endianness
    if array_to_bytes.is_none() {
        use self::codec::BytesCodec;
        let bytes_codec = Arc::new(BytesCodec::new(endianness));
        array_to_bytes = Some(bytes_codec);
    }

    let array_to_bytes = array_to_bytes.ok_or_else(|| {
        ArrayMetadataV2ToV3Error::Other("No array-to-bytes codec found".to_string())
    })?;

    Ok(CodecChain::new(
        array_to_array,
        array_to_bytes,
        bytes_to_bytes,
    ))
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use zarrs_filesystem::SyncFilesystemStore;

    use super::*;
    use crate::config::MetadataConvertVersion;
    use zarrs_metadata::v3::{AdditionalFieldV3, AdditionalFieldsV3};
    use zarrs_storage::store::MemoryStore;

    #[test]
    fn test_array_metadata_write_read() {
        let store = Arc::new(MemoryStore::new());

        let array_path = "/array";
        let array = ArrayBuilder::new(vec![8, 8], vec![4, 4], data_type::uint8(), 0u8)
            .build(store.clone(), array_path)
            .unwrap();
        array.store_metadata().unwrap();
        let stored_metadata = array.metadata_opt();

        let array_other = Array::open(store, array_path).unwrap();
        assert_eq!(array_other.metadata(), &stored_metadata);
    }

    #[test]
    #[cfg(feature = "crc32c")]
    fn array_metadata_opt_codecs_as_objects() {
        let metadata: ArrayMetadata = r#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [8],
            "data_type": "uint8",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
            "chunk_key_encoding": {"name": "default"},
            "fill_value": 0,
            "codecs": [{"name": "bytes"}, "crc32c", {"name": "crc32c"}]
        }"#
        .parse()
        .unwrap();
        let array = Array::new_with_metadata(Arc::new(MemoryStore::new()), "/", metadata).unwrap();

        // The array metadata is unchanged
        let ArrayMetadata::V3(metadata) = array.metadata() else {
            unreachable!()
        };
        assert!(
            metadata
                .codecs
                .iter()
                .all(|codec| codec.configuration().is_none())
        );

        // The stored metadata has codecs as objects with a configuration
        let stored_metadata = serde_json::to_value(array.metadata_opt()).unwrap();
        assert_eq!(
            stored_metadata["codecs"],
            serde_json::json!([
                {"name": "bytes", "configuration": {}},
                {"name": "crc32c", "configuration": {}},
                {"name": "crc32c", "configuration": {}}
            ])
        );
        // Other metadata is not changed
        assert_eq!(stored_metadata["data_type"], "uint8");
    }

    #[test]
    fn array_clone_shares_metadata_copy_on_write() {
        let array = ArrayBuilder::new(vec![8, 8], vec![4, 4], data_type::uint8(), 0u8)
            .build(Arc::new(MemoryStore::new()), "/array")
            .unwrap();
        let mut clone = array.clone();

        assert!(Arc::ptr_eq(&array.metadata, &clone.metadata));

        clone.set_shape(vec![16, 16]).unwrap();
        clone
            .attributes_mut()
            .insert("test".to_string(), "apple".into());

        assert!(!Arc::ptr_eq(&array.metadata, &clone.metadata));
        assert_eq!(array.shape(), &[8, 8]);
        assert!(array.attributes().is_empty());
        assert_eq!(clone.shape(), &[16, 16]);
        assert_eq!(clone.attributes().get("test"), Some(&"apple".into()));
    }

    #[test]
    fn array_set_shape_and_attributes() {
        let store = MemoryStore::new();
        let array_path = "/group/array";
        let mut array = ArrayBuilder::new(
            vec![8, 8], // array shape
            vec![4, 4],
            data_type::float32(),
            ZARR_NAN_F32,
        )
        .bytes_to_bytes_codecs(vec![
            #[cfg(feature = "gzip")]
            Arc::new(codec::GzipCodec::new(5).unwrap()),
        ])
        .build(store.into(), array_path)
        .unwrap();

        array.set_shape(vec![16, 16]).unwrap();
        array
            .attributes_mut()
            .insert("test".to_string(), "apple".into());

        assert_eq!(array.shape(), &[16, 16]);
        assert_eq!(
            array.attributes().get_key_value("test"),
            Some((
                &"test".to_string(),
                &serde_json::Value::String("apple".to_string())
            ))
        );
    }

    /// Setting dimension names must reach the metadata document, otherwise `store_metadata`
    /// would silently drop them.
    #[test]
    fn array_set_dimension_names_reaches_metadata() {
        use zarrs_metadata::IntoDimensionName;

        let mut array = ArrayBuilder::new(vec![8, 8], vec![4, 4], data_type::uint8(), 0u8)
            .build(Arc::new(MemoryStore::new()), "/array")
            .unwrap();

        array
            .set_dimension_names(Some(vec![
                "y".into_dimension_name(),
                "x".into_dimension_name(),
            ]))
            .unwrap();
        assert_eq!(
            array.dimension_names(),
            &Some(vec!["y".into_dimension_name(), "x".into_dimension_name()])
        );
        match array.metadata() {
            ArrayMetadata::V3(metadata) => {
                assert_eq!(
                    metadata.dimension_names,
                    Some(vec!["y".into_dimension_name(), "x".into_dimension_name()])
                );
            }
            ArrayMetadata::V2(_) => panic!("expected V3 metadata"),
        }

        // Clearing them writes through too
        array.set_dimension_names(None).unwrap();
        match array.metadata() {
            ArrayMetadata::V3(metadata) => assert_eq!(metadata.dimension_names, None),
            ArrayMetadata::V2(_) => panic!("expected V3 metadata"),
        }
    }

    /// Dimension names that do not match the array dimensionality are rejected on creation, so
    /// they must not be reachable through the mutators either.
    #[test]
    fn array_set_dimension_names_rejects_invalid() {
        use zarrs_metadata::IntoDimensionName;

        let mut array = ArrayBuilder::new(vec![8, 8], vec![4, 4], data_type::uint8(), 0u8)
            .dimension_names(["y", "x"].into())
            .build(Arc::new(MemoryStore::new()), "/array")
            .unwrap();

        // Wrong number of names
        assert_eq!(
            array
                .set_dimension_names(Some(vec![
                    "z".into_dimension_name(),
                    "y".into_dimension_name(),
                    "x".into_dimension_name(),
                ]))
                .unwrap_err()
                .to_string(),
            "the number of dimension names 3 does not match array dimensionality 2"
        );
    }

    /// The dimensionality of an array is fixed once it has been created or opened.
    #[test]
    fn array_dimensionality_is_fixed() {
        let mut array = ArrayBuilder::new(vec![8, 8], vec![4, 4], data_type::uint8(), 0u8)
            .dimension_names(["y", "x"].into())
            .build(Arc::new(MemoryStore::new()), "/array")
            .unwrap();

        assert_eq!(
            array.set_shape(vec![4, 4, 4]).unwrap_err().to_string(),
            "cannot change the array dimensionality from 2 to 3"
        );
        assert_eq!(
            unsafe { array.set_shape_and_chunk_grid(vec![4, 4, 4], vec![2, 2, 2]) }
                .unwrap_err()
                .to_string(),
            "cannot change the array dimensionality from 2 to 3"
        );

        // Rejected before the array is modified
        assert_eq!(array.shape(), &[8, 8]);
        assert_eq!(array.dimensionality(), 2);
        assert_eq!(array.chunk_grid_shape(), &[2, 2]);

        // Resizing within the same dimensionality is still permitted
        array.set_shape(vec![16, 16]).unwrap();
        assert_eq!(array.shape(), &[16, 16]);
        unsafe { array.set_shape_and_chunk_grid(vec![4, 4], vec![2, 2]) }.unwrap();
        assert_eq!(array.shape(), &[4, 4]);
    }

    /// Zarr V2 metadata has no dimension names field, but a Zarr V2 array may still be written as
    /// Zarr V3, so setting them must be permitted and must survive the conversion.
    #[test]
    fn array_v2_set_dimension_names_survives_v3_conversion() {
        use zarrs_metadata::IntoDimensionName;
        use zarrs_metadata::v2::{ArrayMetadataV2, DataTypeMetadataV2};

        let metadata = ArrayMetadataV2::new(
            vec![10, 10],
            vec![std::num::NonZeroU64::new(5).unwrap(); 2],
            DataTypeMetadataV2::Simple("<i4".to_string()),
            FillValueMetadata::from(0),
            None, // compressor
            None, // filters
        );
        let mut array = Array::new_with_metadata(
            Arc::new(MemoryStore::new()),
            "/",
            ArrayMetadata::V2(metadata),
        )
        .unwrap();

        let names = vec!["y".into_dimension_name(), "x".into_dimension_name()];
        array.set_dimension_names(Some(names.clone())).unwrap();
        assert_eq!(array.dimension_names(), &Some(names.clone()));

        // Written as Zarr V3, the names are carried into the converted metadata
        let converted = array
            .with_metadata_options(
                ArrayMetadataOptions::default()
                    .with_metadata_convert_version(MetadataConvertVersion::V3),
            )
            .metadata_opt();
        match converted {
            ArrayMetadata::V3(metadata) => {
                assert_eq!(metadata.dimension_names, Some(names.clone()));
            }
            ArrayMetadata::V2(_) => panic!("expected V3 metadata"),
        }

        // As does `to_v3`
        let array_v3 = array.to_v3().unwrap();
        match array_v3.metadata() {
            ArrayMetadata::V3(metadata) => assert_eq!(metadata.dimension_names, Some(names)),
            ArrayMetadata::V2(_) => panic!("expected V3 metadata"),
        }
    }

    #[test]
    fn array_set_shape_and_chunk_grid() {
        use self::chunk_grid::RectangularChunkGridConfiguration;
        use zarrs_metadata::v3::MetadataV3;

        let store = MemoryStore::new();
        let array_path = "/group/array";
        let mut array = ArrayBuilder::new(
            vec![8, 8], // array shape
            vec![4, 4], // chunk shape
            data_type::uint8(),
            0u8,
        )
        .build(store.into(), array_path)
        .unwrap();

        // Create chunk grid metadata for a rectangular chunk that is an acceptable expansion of the array
        let chunk_grid_metadata = MetadataV3::new_with_configuration(
            "rectangular",
            RectangularChunkGridConfiguration {
                chunk_shape: vec![
                    vec![
                        NonZeroU64::new(4).unwrap(),
                        NonZeroU64::new(4).unwrap(),
                        NonZeroU64::new(6).unwrap(),
                    ]
                    .into(), // varying sizes for dimension 0
                    vec![
                        NonZeroU64::new(4).unwrap(),
                        NonZeroU64::new(4).unwrap(),
                        NonZeroU64::new(4).unwrap(),
                        NonZeroU64::new(3).unwrap(),
                        NonZeroU64::new(2).unwrap(),
                        NonZeroU64::new(1).unwrap(),
                    ]
                    .into(), // varying sizes for dimension 1
                ],
            },
        );

        // Set new array shape and chunk grid
        unsafe {
            // SAFETY: The new chunk grid does not change the shape of existing chunks, so existing data remains valid.
            array
                .set_shape_and_chunk_grid(vec![14, 18], chunk_grid_metadata)
                .unwrap();
        }

        // Verify new state
        assert_eq!(array.shape(), &[14, 18]);

        // Verify chunk shapes for different chunks
        assert_eq!(
            array.chunk_shape(&[0, 0]).unwrap().as_slice(),
            &[
                std::num::NonZeroU64::new(4).unwrap(),
                std::num::NonZeroU64::new(4).unwrap()
            ]
        );
        assert_eq!(
            array.chunk_shape(&[2, 3]).unwrap().as_slice(),
            &[
                std::num::NonZeroU64::new(6).unwrap(),
                std::num::NonZeroU64::new(3).unwrap()
            ]
        );
    }

    #[test]
    fn array_subset_round_trip() {
        let store = Arc::new(MemoryStore::default());
        let array_path = "/array";
        let array = ArrayBuilder::new(
            vec![8, 8], // array shape
            vec![4, 4], // regular chunk shape
            data_type::float32(),
            1f32,
        )
        .bytes_to_bytes_codecs(vec![
            #[cfg(feature = "gzip")]
            Arc::new(codec::GzipCodec::new(5).unwrap()),
        ])
        // .storage_transformers(vec![].into())
        .build(store, array_path)
        .unwrap();

        array
            .store_array_subset(
                &[3..6, 3..6],
                &[1.0f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                &Resources::default(),
            )
            .unwrap();

        let subset_all = array.subset_all();
        let data_all = array
            .retrieve_array_subset::<Vec<f32>>(&subset_all, &Resources::default())
            .unwrap();
        assert_eq!(
            data_all,
            vec![
                //     (0,0)       |     (0, 1)
                //0  1    2    3   |4    5    6    7
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, // 0
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, // 1
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, // 2
                1.0, 1.0, 1.0, 1.0, 0.2, 0.3, 1.0, 1.0, //_3____________
                1.0, 1.0, 1.0, 0.4, 0.5, 0.6, 1.0, 1.0, // 4
                1.0, 1.0, 1.0, 0.7, 0.8, 0.9, 1.0, 1.0, // 5 (1, 1)
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, // 6
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, // 7
            ]
        );
        assert!(
            array
                .retrieve_chunk_if_exists::<Vec<f32>>(&[0; 2], &Resources::default())
                .unwrap()
                .is_none()
        );
        #[cfg(feature = "ndarray")]
        assert!(
            array
                .retrieve_chunk_if_exists::<ndarray::ArrayD<f32>>(&[0; 2], &Resources::default())
                .unwrap()
                .is_none()
        );
    }

    #[allow(dead_code)]
    fn array_v2_to_v3(path_in: &str, path_out: &str) {
        let store = Arc::new(SyncFilesystemStore::new(path_in).unwrap());
        let array_in = Array::open(store, "/").unwrap();

        println!("{array_in:?}");

        let subset_all = ArraySubset::new_with_shape(array_in.shape());
        let elements = array_in
            .retrieve_array_subset::<Vec<f32>>(&subset_all, &Resources::default())
            .unwrap();

        assert_eq!(
            &elements,
            &[
                0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, //
                10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, //
                20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0, //
                30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0, 37.0, 38.0, 39.0, //
                40.0, 41.0, 42.0, 43.0, 44.0, 45.0, 46.0, 47.0, 48.0, 49.0, //
                50.0, 51.0, 52.0, 53.0, 54.0, 55.0, 56.0, 57.0, 58.0, 59.0, //
                60.0, 61.0, 62.0, 63.0, 64.0, 65.0, 66.0, 67.0, 68.0, 69.0, //
                70.0, 71.0, 72.0, 73.0, 74.0, 75.0, 76.0, 77.0, 78.0, 79.0, //
                80.0, 81.0, 82.0, 83.0, 84.0, 85.0, 86.0, 87.0, 88.0, 89.0, //
                90.0, 91.0, 92.0, 93.0, 94.0, 95.0, 96.0, 97.0, 98.0, 99.0, //
            ],
        );

        let store = Arc::new(SyncFilesystemStore::new(path_out).unwrap());
        let array_out = Array::new_with_metadata(store, "/", array_in.metadata().clone()).unwrap();
        array_out
            .store_array_subset(&subset_all, &elements, &Resources::default())
            .unwrap();

        // Store V2 and V3 metadata
        for version in [MetadataConvertVersion::Default, MetadataConvertVersion::V3] {
            array_out
                .with_metadata_options(
                    ArrayMetadataOptions::default()
                        .with_metadata_convert_version(version)
                        .with_include_zarrs_metadata(false)
                        .with_convert_aliased_extension_names(true),
                )
                .store_metadata()
                .unwrap();
        }
    }

    #[test]
    fn array_v2_none_c() {
        array_v2_to_v3(
            "tests/data/v2/array_none_C.zarr",
            "tests/data/v3/array_none.zarr",
        );
    }

    #[cfg(feature = "transpose")]
    #[test]
    fn array_v2_none_f() {
        array_v2_to_v3(
            "tests/data/v2/array_none_F.zarr",
            "tests/data/v3/array_none_transpose.zarr",
        );
    }

    #[cfg(feature = "blosc")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn array_v2_blosc_c() {
        array_v2_to_v3(
            "tests/data/v2/array_blosc_C.zarr",
            "tests/data/v3/array_blosc.zarr",
        );
    }

    #[cfg(feature = "blosc")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn array_v2_blosc_f() {
        array_v2_to_v3(
            "tests/data/v2/array_blosc_F.zarr",
            "tests/data/v3/array_blosc_transpose.zarr",
        );
    }

    #[cfg(feature = "gzip")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn array_v2_gzip_c() {
        array_v2_to_v3(
            "tests/data/v2/array_gzip_C.zarr",
            "tests/data/v3/array_gzip.zarr",
        );
    }

    #[cfg(feature = "bz2")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn array_v2_bz2_c() {
        array_v2_to_v3(
            "tests/data/v2/array_bz2_C.zarr",
            "tests/data/v3/array_bz2.zarr",
        );
    }

    #[cfg(feature = "zfp")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn array_v2_zfpy_c() {
        array_v2_to_v3(
            "tests/data/v2/array_zfpy_C.zarr",
            "tests/data/v3/array_zfpy.zarr",
        );
    }

    #[cfg(feature = "zstd")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn array_v2_zstd_c() {
        array_v2_to_v3(
            "tests/data/v2/array_zstd_C.zarr",
            "tests/data/v3/array_zstd.zarr",
        );
    }

    #[cfg(feature = "pcodec")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn array_v2_pcodec_c() {
        array_v2_to_v3(
            "tests/data/v2/array_pcodec_C.zarr",
            "tests/data/v3/array_pcodec.zarr",
        );
    }

    #[test]
    fn array_v2_invalid_fill_value() {
        use std::num::NonZeroU64;

        use zarrs_metadata::v2::{ArrayMetadataV2, DataTypeMetadataV2};

        let store = Arc::new(MemoryStore::new());

        // Create a V2 array with an incompatible fill value
        // (a string fill value for an int32 data type)
        let metadata = ArrayMetadataV2::new(
            vec![10, 10],
            vec![NonZeroU64::new(5).unwrap(); 2],
            DataTypeMetadataV2::Simple("<i4".to_string()),
            FillValueMetadata::from("invalid"),
            None, // compressor
            None, // filters
        );

        let err = Array::new_with_metadata(store, "/", ArrayMetadata::V2(metadata)).unwrap_err();
        assert_eq!(
            err.to_string(),
            "invalid fill value metadata for data type `<i4`: \"invalid\""
        );
    }

    #[allow(dead_code)]
    fn array_v3_numcodecs(path_in: &str) {
        let store = Arc::new(SyncFilesystemStore::new(path_in).unwrap());
        let array_in = Array::open(store, "/").unwrap();

        println!(
            "{:?}",
            array_in
                .with_metadata_options(
                    ArrayMetadataOptions::default()
                        .with_metadata_convert_version(MetadataConvertVersion::V3)
                )
                .metadata_opt()
        );

        println!("{array_in:?}");

        let subset_all = ArraySubset::new_with_shape(array_in.shape());
        let elements = array_in
            .retrieve_array_subset::<Vec<f32>>(&subset_all, &Resources::default())
            .unwrap();

        assert_eq!(
            &elements,
            &[
                0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, //
                10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, //
                20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0, //
                30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0, 37.0, 38.0, 39.0, //
                40.0, 41.0, 42.0, 43.0, 44.0, 45.0, 46.0, 47.0, 48.0, 49.0, //
                50.0, 51.0, 52.0, 53.0, 54.0, 55.0, 56.0, 57.0, 58.0, 59.0, //
                60.0, 61.0, 62.0, 63.0, 64.0, 65.0, 66.0, 67.0, 68.0, 69.0, //
                70.0, 71.0, 72.0, 73.0, 74.0, 75.0, 76.0, 77.0, 78.0, 79.0, //
                80.0, 81.0, 82.0, 83.0, 84.0, 85.0, 86.0, 87.0, 88.0, 89.0, //
                90.0, 91.0, 92.0, 93.0, 94.0, 95.0, 96.0, 97.0, 98.0, 99.0, //
            ],
        );
    }

    #[test]
    fn array_v3_none() {
        array_v3_numcodecs("tests/data/v3_zarr_python/array_none.zarr");
    }

    #[cfg(feature = "blosc")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn array_v3_blosc() {
        array_v3_numcodecs("tests/data/v3_zarr_python/array_blosc.zarr");
    }

    #[cfg(feature = "bz2")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn array_v3_bz2() {
        array_v3_numcodecs("tests/data/v3_zarr_python/array_bz2.zarr");
    }

    #[cfg(feature = "fletcher32")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn array_v3_fletcher32() {
        array_v3_numcodecs("tests/data/v3_zarr_python/array_fletcher32.zarr");
    }

    #[cfg(feature = "adler32")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn array_v3_adler32() {
        array_v3_numcodecs("tests/data/v3_zarr_python/array_adler32.zarr");
    }

    #[cfg(feature = "zlib")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn array_v3_zlib() {
        array_v3_numcodecs("tests/data/v3_zarr_python/array_zlib.zarr");
    }

    #[cfg(feature = "gzip")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn array_v3_gzip() {
        array_v3_numcodecs("tests/data/v3_zarr_python/array_gzip.zarr");
    }

    #[cfg(feature = "pcodec")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn array_v3_pcodec() {
        array_v3_numcodecs("tests/data/v3_zarr_python/array_pcodec.zarr");
    }

    #[cfg(feature = "zfp")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn array_v3_zfpy() {
        array_v3_numcodecs("tests/data/v3_zarr_python/array_zfpy.zarr");
    }

    #[cfg(feature = "zstd")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn array_v3_zstd() {
        array_v3_numcodecs("tests/data/v3_zarr_python/array_zstd.zarr");
    }

    // fn array_subset_locking(locks: StoreLocks, expect_equal: bool) {
    //     let store = Arc::new(MemoryStore::new_with_locks(locks));

    //     let array_path = "/array";
    //     let array = ArrayBuilder::new(
    //         vec![100, 4],
    //         DataType::UInt8,
    //         vec![10, 2].try_into().unwrap(),
    //         0u8,
    //     )
    //     .build(store, array_path)
    //     .unwrap();

    //     let mut any_not_equal = false;
    //     for j in 1..10 {
    //         (0..100).into_par_iter().for_each(|i| {
    //             let subset = ArraySubset::new_with_ranges(&[i..i + 1, 0..4]);
    //             array.store_array_subset(&subset, vec![j; 4]).unwrap();
    //         });
    //         let subset_all = array.subset_all();
    //         let data_all = array.retrieve_array_subset(&subset_all).unwrap();
    //         let all_equal = data_all.iter().all_equal_value() == Ok(&j);
    //         if expect_equal {
    //             assert!(all_equal);
    //         } else {
    //             any_not_equal |= !all_equal;
    //         }
    //     }
    //     if !expect_equal {
    //         assert!(any_not_equal);
    //     }
    // }

    // #[test]
    // #[cfg_attr(miri, ignore)]
    // fn array_subset_locking_default() {
    //     array_subset_locking(Arc::new(DefaultStoreLocks::default()), true);
    // }

    // // Due to the nature of this test, it can fail sometimes. It was used for development but is now disabled.
    // #[test]
    // fn array_subset_locking_disabled() {
    //     array_subset_locking(
    //         Arc::new(crate::storage::store_lock::DisabledStoreLocks::default()),
    //         false,
    //     );
    // }

    #[test]
    fn array_additional_fields() {
        let store = Arc::new(MemoryStore::new());
        let array_path = "/group/array";

        for must_understand in [true, false] {
            let additional_field = serde_json::Map::new();
            let additional_field = AdditionalFieldV3::new(additional_field, must_understand);
            let mut additional_fields = AdditionalFieldsV3::new();
            additional_fields.insert("key".to_string(), additional_field);

            // Permit array creation with manually added additional fields
            let array = ArrayBuilder::new(
                vec![8, 8], // array shape
                vec![4, 4],
                data_type::float32(),
                ZARR_NAN_F32,
            )
            .bytes_to_bytes_codecs(vec![
                #[cfg(feature = "gzip")]
                Arc::new(codec::GzipCodec::new(5).unwrap()),
            ])
            .additional_fields(additional_fields)
            .build(store.clone(), array_path)
            .unwrap();
            array.store_metadata().unwrap();

            let array = Array::open(store.clone(), array_path);
            if must_understand {
                // Disallow array opening with unknown `"must_understand": true` additional fields
                assert!(array.is_err());
            } else {
                assert!(array.is_ok());
            }
        }
    }
}
