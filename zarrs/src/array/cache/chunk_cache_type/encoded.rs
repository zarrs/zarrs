use std::sync::Arc;
use zarrs_codec::CowBytes;
use zarrs_codec::plan::ByteSource;

use super::{
    cache_error, copy_array_fill_value_into, validate_chunk_indices,
    validate_partial_chunk_indexer, validate_target_num_elements,
};
#[cfg(feature = "async")]
use crate::array::cache::SealedAsync;
#[ambisync::ambisync]
use crate::array::cache::{AsyncCachedArray, AsyncChunkCacheTraits};
use crate::array::cache::{CachedArrayMeta, ChunkCacheType, ChunkCacheTypeEncoded, SealedSync};
#[ambisync::ambisync]
use crate::array::codec::AsyncArrayPartialDecoderTraits;
use crate::array::codec::planned_partial_decoder::{
    NoExternalHandle, PlannedArrayPartialDecoder, plan_and_drive_decode_into_sync,
    plan_and_drive_decode_sync,
};
use crate::array::{
    ArrayBytes, ArrayError, ChunkShape, ChunkShapeTraits, CodecOptions, Indexer, Resources,
};
use zarrs_codec::{
    ArrayBytesTarget, ArrayToBytesCodecDecodeIntoExt as _, ArrayToBytesCodecTraits, CodecError,
};

impl ChunkCacheType for ChunkCacheTypeEncoded {
    fn size(&self) -> usize {
        self.as_ref().map_or(0, bytes::Bytes::len)
    }
}

/// Create a planned partial decoder over an in-memory encoded chunk, or over the fill value if absent.
///
/// `chunk_shape` must come from [`validate_chunk_indices`].
fn partial_decoder_over_encoded(
    array: &(impl CachedArrayMeta + ?Sized),
    encoded: ChunkCacheTypeEncoded,
    chunk_shape: &ChunkShape,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<PlannedArrayPartialDecoder<NoExternalHandle>, ArrayError> {
    Ok(PlannedArrayPartialDecoder::prepare_in_memory(
        array.codecs_bound().clone(),
        encoded,
        chunk_shape,
        options,
        resources,
    )?)
}

/// Decode an in-memory encoded chunk, or return [`None`] if it is absent.
///
/// `chunk_shape` must come from [`validate_chunk_indices`], which callers run *before* populating
/// the cache so that an out-of-bounds chunk is never inserted.
fn decode_encoded(
    array: &(impl CachedArrayMeta + ?Sized),
    encoded: &ChunkCacheTypeEncoded,
    chunk_shape: &ChunkShape,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<Option<Arc<ArrayBytes<'static>>>, ArrayError> {
    encoded
        .as_ref()
        .map(|encoded| {
            let bytes = array
                .codecs_bound()
                .decode(
                    CowBytes::Shared(encoded.clone()),
                    chunk_shape,
                    options,
                    resources.compute(),
                )
                .map_err(ArrayError::CodecError)?;
            bytes.validate(chunk_shape.num_elements_u64(), array.data_type())?;
            Ok(Arc::new(bytes.into_owned()))
        })
        .transpose()
}

/// Retrieve the encoded chunk from the cache, or fetch it synchronously on a miss.
///
/// The chunk indices must be validated with [`validate_chunk_indices`] first, so that an out-of-bounds chunk is never inserted.
fn retrieve_encoded<C>(
    cache: &C,
    array: &dyn SyncCachedArray,
    chunk_indices: &[u64],
) -> Result<ChunkCacheTypeEncoded, ArrayError>
where
    C: SyncChunkCacheTraits<Value = ChunkCacheTypeEncoded> + ?Sized,
{
    cache
        .try_get_or_insert_with(chunk_indices.into(), &mut || {
            array.retrieve_encoded_chunk(chunk_indices)
        })
        .map_err(cache_error)
}

/// Decode an in-memory encoded chunk directly into `output_target`, or copy the fill value if absent.
fn decode_encoded_into(
    array: &(impl CachedArrayMeta + ?Sized),
    encoded: &ChunkCacheTypeEncoded,
    chunk_shape: &ChunkShape,
    output_target: &mut ArrayBytesTarget<'_>,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<(), ArrayError> {
    if let Some(encoded) = encoded {
        array
            .codecs_bound()
            .decode_into(
                CowBytes::Shared(encoded.clone()).into(),
                chunk_shape,
                output_target,
                options,
                resources.compute(),
            )
            .map_err(ArrayError::CodecError)
    } else {
        copy_array_fill_value_into(array, output_target)
    }
}

/// Partially decode an in-memory encoded chunk, or return fill value bytes if absent.
fn partial_decode_encoded(
    array: &(impl CachedArrayMeta + ?Sized),
    encoded: ChunkCacheTypeEncoded,
    chunk_shape: &ChunkShape,
    indexer: &dyn Indexer,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<Arc<ArrayBytes<'static>>, ArrayError> {
    let chunk_shape_u64 = bytemuck::must_cast_slice(chunk_shape);
    indexer
        .validate(chunk_shape_u64)
        .map_err(CodecError::from)?;
    if indexer.covers_array(chunk_shape_u64) {
        return match decode_encoded(array, &encoded, chunk_shape, options, resources)? {
            Some(bytes) => Ok(bytes),
            None => crate::array::array_ops::fill_value_bytes(
                array.data_type(),
                array.fill_value(),
                indexer.len(),
            )
            .map(Arc::new),
        };
    }
    let Some(encoded) = encoded else {
        return crate::array::array_ops::fill_value_bytes(
            array.data_type(),
            array.fill_value(),
            indexer.len(),
        )
        .map(Arc::new);
    };
    let bytes = plan_and_drive_decode_sync(
        array.codecs_bound().clone(),
        ByteSource::memory(CowBytes::Shared(encoded)),
        &NoExternalHandle,
        chunk_shape,
        indexer,
        options,
        resources,
    )?;
    bytes.validate(indexer.len(), array.data_type())?;
    Ok(Arc::new(bytes))
}

/// Partially decode an in-memory encoded chunk directly into `output_target`, or copy the fill value if absent.
fn partial_decode_encoded_into(
    array: &(impl CachedArrayMeta + ?Sized),
    encoded: ChunkCacheTypeEncoded,
    chunk_shape: &ChunkShape,
    indexer: &dyn Indexer,
    output_target: &mut ArrayBytesTarget<'_>,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<(), ArrayError> {
    if indexer.covers_array(bytemuck::must_cast_slice(chunk_shape)) {
        return decode_encoded_into(
            array,
            &encoded,
            chunk_shape,
            output_target,
            options,
            resources,
        );
    }
    let Some(encoded) = encoded else {
        return copy_array_fill_value_into(array, output_target);
    };
    plan_and_drive_decode_into_sync(
        array.codecs_bound().clone(),
        ByteSource::memory(CowBytes::Shared(encoded)),
        &NoExternalHandle,
        chunk_shape,
        indexer,
        output_target,
        options,
        resources,
    )
    .map_err(ArrayError::from)
}

impl SealedSync for ChunkCacheTypeEncoded {
    fn partial_decoder<C>(
        cache: &C,
        array: &dyn SyncCachedArray,
        chunk_indices: &[u64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<dyn SyncArrayPartialDecoderTraits>, ArrayError>
    where
        C: SyncChunkCacheTraits<Value = Self> + ?Sized,
    {
        let chunk_shape = validate_chunk_indices(array, chunk_indices)?;
        let encoded = retrieve_encoded(cache, array, chunk_indices)?;
        Ok(Arc::new(partial_decoder_over_encoded(
            array,
            encoded,
            &chunk_shape,
            options,
            resources,
        )?))
    }

    fn retrieve_chunk_bytes_if_exists<C>(
        cache: &C,
        array: &dyn SyncCachedArray,
        chunk_indices: &[u64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<Arc<ArrayBytes<'static>>>, ArrayError>
    where
        C: SyncChunkCacheTraits<Value = Self> + ?Sized,
    {
        let chunk_shape = validate_chunk_indices(array, chunk_indices)?;
        let encoded = retrieve_encoded(cache, array, chunk_indices)?;
        decode_encoded(array, &encoded, &chunk_shape, options, resources)
    }

    fn retrieve_partial_chunk_bytes<C>(
        cache: &C,
        array: &dyn SyncCachedArray,
        chunk_indices: &[u64],
        indexer: &dyn Indexer,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<ArrayBytes<'static>>, ArrayError>
    where
        C: SyncChunkCacheTraits<Value = Self> + ?Sized,
    {
        let chunk_shape = validate_chunk_indices(array, chunk_indices)?;
        let encoded = retrieve_encoded(cache, array, chunk_indices)?;
        partial_decode_encoded(array, encoded, &chunk_shape, indexer, options, resources)
    }

    fn retrieve_chunk_into<C>(
        cache: &C,
        array: &dyn SyncCachedArray,
        chunk_indices: &[u64],
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), ArrayError>
    where
        C: SyncChunkCacheTraits<Value = Self> + ?Sized,
    {
        let chunk_shape = validate_chunk_indices(array, chunk_indices)?;
        validate_target_num_elements(output_target, chunk_shape.num_elements_u64())?;
        let encoded = retrieve_encoded(cache, array, chunk_indices)?;
        decode_encoded_into(
            array,
            &encoded,
            &chunk_shape,
            output_target,
            options,
            resources,
        )
    }

    fn retrieve_partial_chunk_into<C>(
        cache: &C,
        array: &dyn SyncCachedArray,
        chunk_indices: &[u64],
        indexer: &dyn Indexer,
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), ArrayError>
    where
        C: SyncChunkCacheTraits<Value = Self> + ?Sized,
    {
        let chunk_shape =
            validate_partial_chunk_indexer(array, chunk_indices, indexer, output_target)?;
        let encoded = retrieve_encoded(cache, array, chunk_indices)?;
        partial_decode_encoded_into(
            array,
            encoded,
            &chunk_shape,
            indexer,
            output_target,
            options,
            resources,
        )
    }
}

/// Retrieve the encoded chunk from the cache, or fetch it asynchronously on a miss.
///
/// The chunk indices must be validated with [`validate_chunk_indices`] first, so that an out-of-bounds chunk is never inserted.
#[cfg(feature = "async")]
async fn async_retrieve_encoded<C>(
    cache: &C,
    array: &dyn AsyncCachedArray,
    chunk_indices: &[u64],
) -> Result<ChunkCacheTypeEncoded, ArrayError>
where
    C: AsyncChunkCacheTraits<Value = ChunkCacheTypeEncoded> + ?Sized,
{
    cache
        .try_get_or_insert_with(
            chunk_indices.into(),
            std::pin::pin!(async move { array.async_retrieve_encoded_chunk(chunk_indices).await }),
        )
        .await
        .map_err(cache_error)
}

#[cfg(feature = "async")]
impl SealedAsync for ChunkCacheTypeEncoded {
    async fn async_partial_decoder<C>(
        cache: &C,
        array: &dyn AsyncCachedArray,
        chunk_indices: &[u64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<dyn AsyncArrayPartialDecoderTraits>, ArrayError>
    where
        C: AsyncChunkCacheTraits<Value = Self> + ?Sized,
    {
        let chunk_shape = validate_chunk_indices(array, chunk_indices)?;
        let encoded = async_retrieve_encoded(cache, array, chunk_indices).await?;
        Ok(Arc::new(partial_decoder_over_encoded(
            array,
            encoded,
            &chunk_shape,
            options,
            resources,
        )?))
    }

    async fn async_retrieve_chunk_bytes_if_exists<C>(
        cache: &C,
        array: &dyn AsyncCachedArray,
        chunk_indices: &[u64],
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<Arc<ArrayBytes<'static>>>, ArrayError>
    where
        C: AsyncChunkCacheTraits<Value = Self> + ?Sized,
    {
        let chunk_shape = validate_chunk_indices(array, chunk_indices)?;
        let encoded = async_retrieve_encoded(cache, array, chunk_indices).await?;
        decode_encoded(array, &encoded, &chunk_shape, options, resources)
    }

    async fn async_retrieve_partial_chunk_bytes<C>(
        cache: &C,
        array: &dyn AsyncCachedArray,
        chunk_indices: &[u64],
        indexer: &dyn Indexer,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Arc<ArrayBytes<'static>>, ArrayError>
    where
        C: AsyncChunkCacheTraits<Value = Self> + ?Sized,
    {
        let chunk_shape = validate_chunk_indices(array, chunk_indices)?;
        let encoded = async_retrieve_encoded(cache, array, chunk_indices).await?;
        partial_decode_encoded(array, encoded, &chunk_shape, indexer, options, resources)
    }

    async fn async_retrieve_chunk_into<C>(
        cache: &C,
        array: &dyn AsyncCachedArray,
        chunk_indices: &[u64],
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), ArrayError>
    where
        C: AsyncChunkCacheTraits<Value = Self> + ?Sized,
    {
        let chunk_shape = validate_chunk_indices(array, chunk_indices)?;
        validate_target_num_elements(output_target, chunk_shape.num_elements_u64())?;
        let encoded = async_retrieve_encoded(cache, array, chunk_indices).await?;
        decode_encoded_into(
            array,
            &encoded,
            &chunk_shape,
            output_target,
            options,
            resources,
        )
    }

    async fn async_retrieve_partial_chunk_into<C>(
        cache: &C,
        array: &dyn AsyncCachedArray,
        chunk_indices: &[u64],
        indexer: &dyn Indexer,
        output_target: &mut ArrayBytesTarget<'_>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<(), ArrayError>
    where
        C: AsyncChunkCacheTraits<Value = Self> + ?Sized,
    {
        let chunk_shape =
            validate_partial_chunk_indexer(array, chunk_indices, indexer, output_target)?;
        let encoded = async_retrieve_encoded(cache, array, chunk_indices).await?;
        partial_decode_encoded_into(
            array,
            encoded,
            &chunk_shape,
            indexer,
            output_target,
            options,
            resources,
        )
    }
}
