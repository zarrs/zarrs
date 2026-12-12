//! Regression tests for lossy array-to-array codecs during partial decode and partial encode.
#![allow(missing_docs)]

use std::sync::Arc;

use zarrs::array::codec::FixedScaleOffsetCodec;
use zarrs::array::{ArrayBuilder, ArrayBytes, ArraySubset, Resources, data_type};
use zarrs::metadata_ext::codec::fixedscaleoffset::FixedScaleOffsetCodecConfiguration;
use zarrs::storage::store::MemoryStore;
use zarrs_codec::CodecOptions;

fn fixed_scale_offset_f32_to_i32() -> Arc<FixedScaleOffsetCodec> {
    let config: FixedScaleOffsetCodecConfiguration =
        serde_json::from_str(r#"{"offset": 0.0, "scale": 1.0, "dtype": "f4", "astype": "i4"}"#)
            .unwrap();
    Arc::new(FixedScaleOffsetCodec::new_with_configuration(&config).unwrap())
}

#[test]
fn same_type_fixedscaleoffset_distinguishes_missing_and_stored_zeros() {
    let resources = Resources::default();
    let config = serde_json::from_str(r#"{"offset":-0.25,"scale":1,"dtype":"f4"}"#).unwrap();
    let codec = FixedScaleOffsetCodec::new_with_configuration(&config).unwrap();
    let array = ArrayBuilder::new(vec![8], vec![4], data_type::float32(), 0.0f32)
        .array_to_array_codecs(vec![Arc::new(codec)])
        .bytes_to_bytes_codecs(vec![])
        .build(Arc::new(MemoryStore::new()), "/array")
        .unwrap();
    // SAFETY: sixteen zero bytes encode four f32 elements with this codec chain.
    unsafe { array.store_encoded_chunk(&[1], vec![0; 16].into()).unwrap() };
    let subset = ArraySubset::new_with_ranges(&[1..3]);
    for (index, fill) in [(0, 0.0f32), (1, -0.25)] {
        use zarrs_codec::ArrayToBytesCodecTraits;
        use zarrs_codec::plan::{ByteSource, DecodeRequest, PlanIndexer, TaskTarget, TaskValue};
        let task = array
            .codecs_bound()
            .plan_decode(
                ByteSource::external(),
                &[std::num::NonZeroU64::new(4).unwrap()],
                DecodeRequest {
                    indexer: PlanIndexer::Subset(subset.clone()),
                    target: TaskTarget::Value,
                },
                array.codec_options(),
            )
            .unwrap();
        let bytes = std::sync::Mutex::new(
            array
                .retrieve_encoded_chunk(&[index])
                .unwrap()
                .map(|b| b.to_vec()),
        );
        let TaskValue::Array(values) =
            zarrs::array::codec::driver::drive(task, &bytes, array.codec_options(), &resources)
                .unwrap()
        else {
            panic!("expected decoded values")
        };
        assert_eq!(
            values.into_fixed().unwrap().as_ref(),
            fill.to_ne_bytes().repeat(2)
        );
    }
}

#[test]
fn fixedscaleoffset_missing_chunk_partial_decode_returns_outer_fill_value() {
    let resources = Resources::default();
    let store = Arc::new(MemoryStore::new());
    let array = ArrayBuilder::new(vec![4], vec![4], data_type::float32(), 0.5f32)
        .array_to_array_codecs(vec![fixed_scale_offset_f32_to_i32()])
        .bytes_to_bytes_codecs(vec![])
        .build(store, "/array")
        .unwrap();

    let whole: Vec<f32> = array.retrieve_chunk(&[0], &resources).unwrap();
    assert_eq!(whole, vec![0.5; 4]);

    let partial: Vec<f32> = array
        .retrieve_partial_chunk(&[0], &ArraySubset::new_with_ranges(&[0..2]), &resources)
        .unwrap();
    assert_eq!(partial, vec![0.5; 2]);
}

#[test]
fn fixedscaleoffset_partial_encode_non_fill_encoding_to_encoded_fill_not_erased() {
    let resources = Resources::default();
    let options = CodecOptions::default().with_experimental_partial_encoding(true);
    let store = Arc::new(MemoryStore::new());
    let array = ArrayBuilder::new(vec![4], vec![4], data_type::float32(), 0.5f32)
        .array_to_array_codecs(vec![fixed_scale_offset_f32_to_i32()])
        .bytes_to_bytes_codecs(vec![])
        .build(store, "/array")
        .unwrap()
        .with_codec_options(options);

    // 0.1f32 encodes to 0i32 (same as encoded fill value of 0.5f32), but is not the fill value.
    let encoder = array.partial_encoder(&[0], &resources).unwrap();
    let whole = ArraySubset::new_with_ranges(&[0..4]);
    let bytes = ArrayBytes::from(
        [0.1f32; 4]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect::<Vec<u8>>(),
    );
    encoder
        .partial_encode(&whole, &bytes, &options, &resources)
        .unwrap();

    assert!(array.retrieve_encoded_chunk(&[0]).unwrap().is_some());
    assert_eq!(
        array.retrieve_chunk::<Vec<f32>>(&[0], &resources).unwrap(),
        vec![0.0; 4]
    );
}

#[cfg(feature = "bitround")]
#[test]
fn bitround_missing_chunk_partial_decode_and_partial_encode() {
    use zarrs::array::codec::BitroundCodec;

    let resources = Resources::default();
    let options = CodecOptions::default().with_experimental_partial_encoding(true);
    let store = Arc::new(MemoryStore::new());
    let array = ArrayBuilder::new(vec![2], vec![2], data_type::float32(), 1.1f32)
        .array_to_array_codecs(vec![Arc::new(BitroundCodec::new(0))])
        .bytes_to_bytes_codecs(vec![])
        .build(store, "/array")
        .unwrap()
        .with_codec_options(options);

    {
        use zarrs_codec::ArrayToBytesCodecTraits;
        use zarrs_codec::plan::{ByteSource, DecodeRequest, PlanIndexer, TaskTarget, TaskValue};
        let task = array
            .codecs_bound()
            .plan_decode(
                ByteSource::missing(),
                &[std::num::NonZeroU64::new(2).unwrap()],
                DecodeRequest {
                    indexer: PlanIndexer::Subset(ArraySubset::new_with_ranges(&[0..1])),
                    target: TaskTarget::Value,
                },
                &options,
            )
            .unwrap();
        let TaskValue::Array(bytes) =
            zarrs::array::codec::driver::drive(task, &Vec::<u8>::new(), &options, &resources)
                .unwrap()
        else {
            panic!("expected decoded values")
        };
        assert_eq!(bytes.into_fixed().unwrap().as_ref(), 1.1f32.to_ne_bytes());
    }
    // Missing chunk partial decode must return outer fill value (1.1), not encoded fill value (1.0).
    let partial: Vec<f32> = array
        .retrieve_partial_chunk(&[0], &ArraySubset::new_with_ranges(&[0..1]), &resources)
        .unwrap();
    assert_eq!(partial, vec![1.1]);

    // Writing exact fill value to a subset of a missing chunk leaves it absent.
    let encoder = array.partial_encoder(&[0], &resources).unwrap();
    let fill_one = ArrayBytes::from(1.1f32.to_ne_bytes().to_vec());
    encoder
        .partial_encode(
            &ArraySubset::new_with_ranges(&[0..1]),
            &fill_one,
            &options,
            &resources,
        )
        .unwrap();
    assert!(array.retrieve_encoded_chunk(&[0]).unwrap().is_none());

    // Whole-chunk partial encode of non-fill [1.2, 1.2] (rounds to [1.0, 1.0]) must store the chunk.
    let non_fill_whole = ArrayBytes::from(
        [1.2f32; 2]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect::<Vec<u8>>(),
    );
    encoder
        .partial_encode(
            &ArraySubset::new_with_ranges(&[0..2]),
            &non_fill_whole,
            &options,
            &resources,
        )
        .unwrap();
    assert!(array.retrieve_encoded_chunk(&[0]).unwrap().is_some());
    assert_eq!(
        array.retrieve_chunk::<Vec<f32>>(&[0], &resources).unwrap(),
        vec![1.0, 1.0]
    );

    // Whole-chunk partial encode of exact fill value [1.1, 1.1] erases the chunk.
    let fill_whole = ArrayBytes::from(
        [1.1f32; 2]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect::<Vec<u8>>(),
    );
    encoder
        .partial_encode(
            &ArraySubset::new_with_ranges(&[0..2]),
            &fill_whole,
            &options,
            &resources,
        )
        .unwrap();
    assert!(array.retrieve_encoded_chunk(&[0]).unwrap().is_none());
}

#[cfg(feature = "async")]
mod r#async {
    use super::*;
    use zarrs::storage::storage_adapter::sync_to_async::{
        SyncToAsyncSpawnBlocking, SyncToAsyncStorageAdapter,
    };

    struct TokioSpawnBlocking;

    impl SyncToAsyncSpawnBlocking for TokioSpawnBlocking {
        async fn spawn_blocking<F, R>(&self, f: F) -> R
        where
            F: FnOnce() -> R + Send + 'static,
            R: Send + 'static,
        {
            tokio::task::spawn_blocking(f).await.unwrap()
        }
    }

    fn async_memory_store() -> Arc<SyncToAsyncStorageAdapter<MemoryStore, TokioSpawnBlocking>> {
        Arc::new(SyncToAsyncStorageAdapter::new(
            Arc::new(MemoryStore::new()),
            TokioSpawnBlocking,
        ))
    }

    #[tokio::test]
    async fn async_fixedscaleoffset_missing_decode_and_partial_encode() {
        let resources = Resources::default();
        let options = CodecOptions::default().with_experimental_partial_encoding(true);
        let array = ArrayBuilder::new(vec![4], vec![4], data_type::float32(), 0.5f32)
            .array_to_array_codecs(vec![fixed_scale_offset_f32_to_i32()])
            .bytes_to_bytes_codecs(vec![])
            .build(async_memory_store(), "/array")
            .unwrap()
            .with_codec_options(options);

        let partial: Vec<f32> = array
            .async_retrieve_partial_chunk(&[0], &ArraySubset::new_with_ranges(&[0..2]), &resources)
            .await
            .unwrap();
        assert_eq!(partial, vec![0.5; 2]);

        let encoder = array.async_partial_encoder(&[0], &resources).await.unwrap();
        let bytes = ArrayBytes::from(
            [0.1f32; 4]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<u8>>(),
        );
        encoder
            .partial_encode(
                &ArraySubset::new_with_ranges(&[0..4]),
                &bytes,
                &options,
                &resources,
            )
            .await
            .unwrap();
        assert!(
            array
                .async_retrieve_encoded_chunk(&[0])
                .await
                .unwrap()
                .is_some()
        );
        assert_eq!(
            array
                .async_retrieve_chunk::<Vec<f32>>(&[0], &resources)
                .await
                .unwrap(),
            vec![0.0; 4]
        );
    }

    #[cfg(feature = "bitround")]
    #[tokio::test]
    async fn async_bitround_missing_decode_and_partial_encode() {
        use zarrs::array::codec::BitroundCodec;

        let resources = Resources::default();
        let options = CodecOptions::default().with_experimental_partial_encoding(true);
        let array = ArrayBuilder::new(vec![2], vec![2], data_type::float32(), 1.1f32)
            .array_to_array_codecs(vec![Arc::new(BitroundCodec::new(0))])
            .bytes_to_bytes_codecs(vec![])
            .build(async_memory_store(), "/array")
            .unwrap()
            .with_codec_options(options);

        let partial: Vec<f32> = array
            .async_retrieve_partial_chunk(&[0], &ArraySubset::new_with_ranges(&[0..1]), &resources)
            .await
            .unwrap();
        assert_eq!(partial, vec![1.1]);

        let encoder = array.async_partial_encoder(&[0], &resources).await.unwrap();
        let non_fill_whole = ArrayBytes::from(
            [1.2f32; 2]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<u8>>(),
        );
        encoder
            .partial_encode(
                &ArraySubset::new_with_ranges(&[0..2]),
                &non_fill_whole,
                &options,
                &resources,
            )
            .await
            .unwrap();
        assert!(
            array
                .async_retrieve_encoded_chunk(&[0])
                .await
                .unwrap()
                .is_some()
        );
        assert_eq!(
            array
                .async_retrieve_chunk::<Vec<f32>>(&[0], &resources)
                .await
                .unwrap(),
            vec![1.0, 1.0]
        );
    }
}
