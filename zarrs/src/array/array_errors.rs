use serde_json::Value;
use thiserror::Error;
use zarrs_chunk_grid::ChunkGridCreateError;
use zarrs_codec::{CodecCreateError, CodecError};
use zarrs_data_type::{DataTypeCreateError, FillValue};
use zarrs_metadata::FillValueMetadata;

use super::{ArrayBytesFixedDisjointViewCreateError, ArrayIndices, ArrayShape};
use crate::array::{ArraySubset, ArraySubsetError, IncompatibleDimensionalityError};
use crate::node::NodePathError;
use zarrs_chunk_key_encoding::{ChunkKeyEncodingCreateError, ChunkKeyEncodingError};
use zarrs_storage::{StorageError, StoreKeyError};

/// An array creation error.
#[derive(Clone, Debug, Error)]
pub enum ArrayCreateError {
    /// An invalid node path
    #[error(transparent)]
    NodePathError(#[from] NodePathError),
    /// Unsupported additional field.
    #[error(transparent)]
    AdditionalFieldUnsupportedError(#[from] AdditionalFieldUnsupportedError),
    /// Unsupported data type.
    #[error(transparent)]
    DataTypeCreateError(DataTypeCreateError),
    /// Invalid fill value.
    #[error("invalid fill value for data type `{data_type_name}`: {fill_value}")]
    InvalidFillValue {
        /// The data type name.
        data_type_name: String,
        /// The fill value.
        fill_value: FillValue,
    },
    // /// Unparseable metadata.
    // #[error("unparseable metadata: {_0:?}")]
    // UnparseableMetadata(String),
    // /// Invalid data type metadata.
    // #[error("unsupported data type metadata: {_0:?}")]
    // UnsupportedDataTypeMetadata(MetadataV3),
    // /// Invalid chunk grid metadata.
    // #[error("unsupported chunk grid metadata: {_0:?}")]
    // UnsupportedChunkGridMetadata(MetadataV3),
    /// Invalid fill value metadata.
    #[error("invalid fill value metadata for data type `{data_type_name}`: {fill_value_metadata}")]
    InvalidFillValueMetadata {
        /// The data type name.
        data_type_name: String,
        /// The fill value metadata.
        fill_value_metadata: FillValueMetadata,
    },
    /// Error creating, reconfiguring, or binding codecs.
    #[error(transparent)]
    CodecsCreateError(#[from] CodecCreateError),
    /// Storage transformer creation error.
    #[error(transparent)]
    StorageTransformersCreateError(crate::array::StorageTransformerCreateError),
    /// Chunk grid create error.
    #[error(transparent)]
    ChunkGridCreateError(#[from] ChunkGridCreateError),
    /// Chunk key encoding create error.
    #[error(transparent)]
    ChunkKeyEncodingCreateError(ChunkKeyEncodingCreateError),
    /// The dimensionality of the chunk grid does not match the array shape.
    #[error("chunk grid dimensionality {0} does not match array dimensionality {1}")]
    InvalidChunkGridDimensionality(usize, usize),
    /// The number of dimension names does not match the array dimensionality.
    #[error("the number of dimension names {0} does not match array dimensionality {1}")]
    InvalidDimensionNames(usize, usize),
    /// The dimensionality of an array cannot be changed after it is created or opened.
    #[error("cannot change the array dimensionality from {1} to {0}")]
    ChangedDimensionality(usize, usize),
    /// Storage error.
    #[error(transparent)]
    StorageError(#[from] StorageError),
    /// Missing metadata.
    #[error("array metadata is missing")]
    MissingMetadata,
    /// The Zarr V2 array is unsupported.
    #[error("unsupported Zarr V2 array: {_0}")]
    UnsupportedZarrV2Array(String),
}

/// Array errors.
#[derive(Clone, Debug, Error)]
#[non_exhaustive]
pub enum ArrayError {
    /// Error when a disjoint view creation cannot be done
    #[error(transparent)]
    ArrayBytesFixedDisjointViewCreateError(#[from] ArrayBytesFixedDisjointViewCreateError),
    /// A store error.
    #[error(transparent)]
    StorageError(#[from] StorageError),
    /// An invalid store key, e.g. produced by a custom chunk key encoding.
    #[error(transparent)]
    InvalidStoreKey(#[from] StoreKeyError),
    /// A chunk key encoding failed to encode chunk grid indices.
    #[error(transparent)]
    ChunkKeyEncodingError(#[from] ChunkKeyEncodingError),
    /// A codec error.
    #[error(transparent)]
    CodecError(#[from] CodecError),
    /// A codec or the store failed while retrieving a chunk of a subset spanning multiple chunks.
    #[error(transparent)]
    ChunkRetrieveError(Box<ChunkRetrieveError>),
    // /// Invalid array indices.
    // #[error(transparent)]
    // InvalidArrayIndicesError(#[from] InvalidArrayIndicesError),
    /// Invalid chunk grid indices.
    #[error("invalid chunk grid indices: {_0:?}")]
    InvalidChunkGridIndicesError(Vec<u64>),
    /// The array does not have a subchunk grid.
    #[error(
        "array does not have a subchunk grid, or the chunk grid/codec configuration makes the subchunk grid unresolvable"
    )]
    MissingSubchunkGrid,
    /// Incompatible dimensionality.
    #[error(transparent)]
    IncompatibleDimensionalityError(#[from] IncompatibleDimensionalityError),
    /// An [`ArraySubsetError`].
    #[error(transparent)]
    ArraySubsetError(#[from] ArraySubsetError),
    /// Incompatible array subset.
    #[error("array subset {_0} is not compatible with array shape {_1:?}")]
    InvalidArraySubset(Box<ArraySubset>, ArrayShape),
    /// Incompatible chunk subset.
    #[error("chunk subset {_0} is not compatible with chunk {_1:?} with shape {_2:?}")]
    InvalidChunkSubset(Box<ArraySubset>, Vec<u64>, ArrayShape),
    /// An unexpected chunk decoded size.
    #[error("got chunk decoded size {_0:?}, expected {_1:?}")]
    UnexpectedChunkDecodedSize(usize, usize),
    /// An unexpected bytes input size.
    #[error("got bytes with size {_0:?}, expected {_1:?}")]
    InvalidBytesInputSize(usize, u64),
    /// An unexpected chunk decoded shape.
    #[error("got chunk decoded shape {_0:?}, expected {_1:?}")]
    UnexpectedChunkDecodedShape(ArrayShape, ArrayShape),
    /// An element error.
    #[error(transparent)]
    ElementError(#[from] super::ElementError),
    /// Invalid data shape.
    #[error("data has shape {_0:?}, expected {_1:?}")]
    InvalidDataShape(Vec<usize>, Vec<usize>),
    /// Unsupported method.
    #[error("unsupported array method: {_0}")]
    UnsupportedMethod(String),
    #[cfg(feature = "dlpack")]
    /// A [`TensorError`](super::TensorError).
    #[error(transparent)]
    TensorError(#[from] super::TensorError),
    /// Any other error.
    #[error("{_0}")]
    Other(String),
}

/// An error retrieving a chunk, with the grid indices of the chunk.
#[derive(Clone, Debug, Error)]
#[error("failed to retrieve chunk {chunk_indices:?}: {source}")]
pub struct ChunkRetrieveError {
    /// Grid indices of the chunk that failed.
    pub chunk_indices: ArrayIndices,
    /// The original error.
    ///
    /// A store error is always a [`CodecError::StorageError`].
    #[source]
    pub source: CodecError,
}

impl ArrayError {
    /// Add `chunk_indices` to a codec or store error, and return any other error unchanged.
    #[allow(clippy::wildcard_enum_match_arm)]
    pub(super) fn with_chunk_indices(self, chunk_indices: ArrayIndices) -> Self {
        let source = match self {
            Self::CodecError(source) => source,
            // Partial decoders return store errors as codec errors, so use that form for both.
            Self::StorageError(source) => CodecError::StorageError(source),
            error => return error,
        };
        Self::ChunkRetrieveError(Box::new(ChunkRetrieveError {
            chunk_indices,
            source,
        }))
    }
}

impl From<zarrs_codec::ExpectedFixedLengthBytesError> for ArrayError {
    fn from(err: zarrs_codec::ExpectedFixedLengthBytesError) -> Self {
        Self::CodecError(err.into())
    }
}

impl From<zarrs_codec::ExpectedVariableLengthBytesError> for ArrayError {
    fn from(err: zarrs_codec::ExpectedVariableLengthBytesError) -> Self {
        Self::CodecError(err.into())
    }
}

impl From<zarrs_codec::ExpectedOptionalBytesError> for ArrayError {
    fn from(err: zarrs_codec::ExpectedOptionalBytesError) -> Self {
        Self::CodecError(err.into())
    }
}

/// An unsupported additional field error.
///
/// An unsupported field in array or group metadata is an unrecognised field without `"must_understand": false`.
#[derive(Clone, Debug, Error)]
#[error("unsupported additional field {name} with value {value}")]
pub struct AdditionalFieldUnsupportedError {
    name: String,
    value: Value,
}

impl AdditionalFieldUnsupportedError {
    /// Create a new [`AdditionalFieldUnsupportedError`].
    #[must_use]
    pub fn new(name: String, value: Value) -> AdditionalFieldUnsupportedError {
        Self { name, value }
    }

    /// Return the name of the unsupported additional field.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Return the value of the unsupported additional field.
    #[must_use]
    pub const fn value(&self) -> &Value {
        &self.value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_indices_leave_other_errors_alone() {
        assert!(matches!(
            ArrayError::MissingSubchunkGrid
                .with_chunk_indices(ArrayIndices::from([1, 2].as_slice())),
            ArrayError::MissingSubchunkGrid
        ));
    }

    /// Errors are returned on every array operation, so keep them small.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn error_sizes() {
        assert!(size_of::<CodecError>() <= 56);
        assert!(size_of::<ArrayError>() <= 64);
    }
}
