#![allow(missing_docs, clippy::cast_possible_truncation)]
#![cfg(all(feature = "async", feature = "ndarray"))]

use std::num::NonZeroU64;
use std::sync::Arc;
use zarrs::array::Resources;

use zarrs::array::codec::TransposeCodec;
use zarrs::array::codec::array_to_bytes::vlen::VlenCodec;
use zarrs::array::{
    Array, ArrayBuilder, ArrayBytes, ArrayError, ArraySubset, ChunkGridDecodedRef, data_type,
};
use zarrs::metadata_ext::codec::transpose::TransposeOrder;
use zarrs::metadata_ext::codec::vlen::VlenIndexLocation;
use zarrs_codec::{ArrayBytesFixedDisjointView, ArrayBytesTarget, CodecOptions};

#[allow(clippy::single_range_in_vec_init)]
#[rustfmt::skip]
async fn array_async_read(shard: bool) -> Result<(), Box<dyn std::error::Error>> {
    let store = Arc::new(zarrs_storage::store::MemoryStore::new());
    let array_path = "/array";
    let mut builder = ArrayBuilder::new(
        vec![4, 4], // array shape
        vec![2, 2], // regular chunk shape
        data_type::uint8(),
        0u8,
    );
    // builder.storage_transformers(vec![].into());
    if shard {
        builder
            .subchunk_shape(vec![1, 1])
            .bytes_to_bytes_codecs(vec![
                #[cfg(feature = "gzip")]
                Arc::new(zarrs::array::codec::GzipCodec::new(5)?),
            ]);
    }
    let array = builder.build(store, array_path).unwrap();

    assert_eq!(*array.data_type(), data_type::uint8());
    assert_eq!(array.fill_value().as_ne_bytes(), &[0u8]);
    assert_eq!(array.shape(), &[4, 4]);
    assert_eq!(array.chunk_shape(&[0, 0]).unwrap(), [NonZeroU64::new(2).unwrap(); 2]);
    assert_eq!(array.chunk_grid_shape(), &[2, 2]);

    let options = CodecOptions::default();

    // 1  2 | 3  4
    // 5  6 | 7  8
    // -----|-----
    // 9 10 | 0  0
    // 0  0 | 0  0
    array.async_store_chunk(&[0, 0], &[1u8, 2, 0, 0], &Resources::default()).await?;
    array.async_store_chunk(&[0, 1], &[3u8, 4, 7, 8], &Resources::default()).await?;
    array.async_store_array_subset(&[1..3, 0..2], &[5u8, 6, 9, 10], &Resources::default()).await?;

    assert!(array.async_retrieve_chunk::<ArrayBytes>(&[0, 0, 0], &Resources::default()).await.is_err());
    assert_eq!(array.async_retrieve_chunk::<ArrayBytes>(&[0, 0], &Resources::default()).await?, vec![1, 2, 5, 6].into());
    assert_eq!(array.async_retrieve_chunk::<ArrayBytes>(&[0, 1], &Resources::default()).await?, vec![3, 4, 7, 8].into());
    assert_eq!(array.async_retrieve_chunk::<ArrayBytes>(&[1, 0], &Resources::default()).await?, vec![9, 10, 0, 0].into());
    assert_eq!(array.async_retrieve_chunk::<ArrayBytes>(&[1, 1], &Resources::default()).await?, vec![0, 0, 0, 0].into());

    assert!(array.async_retrieve_chunk_if_exists::<ArrayBytes>(&[0, 0, 0], &Resources::default()).await.is_err());
    assert_eq!(array.async_retrieve_chunk_if_exists::<ArrayBytes>(&[0, 0], &Resources::default()).await?, Some(vec![1, 2, 5, 6].into()));
    assert_eq!(array.async_retrieve_chunk_if_exists::<ArrayBytes>(&[0, 1], &Resources::default()).await?, Some(vec![3, 4, 7, 8].into()));
    assert_eq!(array.async_retrieve_chunk_if_exists::<ArrayBytes>(&[1, 0], &Resources::default()).await?, Some(vec![9, 10, 0, 0].into()));
    assert_eq!(array.async_retrieve_chunk_if_exists::<ArrayBytes>(&[1, 1], &Resources::default()).await?, None);

    assert!(array.async_retrieve_chunk::<ndarray::ArrayD<u16>>(&[0, 0], &Resources::default()).await.is_err());
    assert_eq!(array.async_retrieve_chunk::<ndarray::ArrayD<u8>>(&[0, 0], &Resources::default()).await?, ndarray::array![[1, 2], [5, 6]].into_dyn());
    assert_eq!(array.async_retrieve_chunk::<ndarray::ArrayD<u8>>(&[0, 1], &Resources::default()).await?, ndarray::array![[3, 4], [7, 8]].into_dyn());
    assert_eq!(array.async_retrieve_chunk::<ndarray::ArrayD<u8>>(&[1, 0], &Resources::default()).await?, ndarray::array![[9, 10], [0, 0]].into_dyn());
    assert_eq!(array.async_retrieve_chunk::<ndarray::ArrayD<u8>>(&[1, 1], &Resources::default()).await?, ndarray::array![[0, 0], [0, 0]].into_dyn());

    assert_eq!(array.async_retrieve_chunk_if_exists::<ndarray::ArrayD<u8>>(&[0, 0], &Resources::default()).await?, Some(ndarray::array![[1, 2], [5, 6]].into_dyn()));
    assert_eq!(array.async_retrieve_chunk_if_exists::<ndarray::ArrayD<u8>>(&[0, 1], &Resources::default()).await?, Some(ndarray::array![[3, 4], [7, 8]].into_dyn()));
    assert_eq!(array.async_retrieve_chunk_if_exists::<ndarray::ArrayD<u8>>(&[1, 0], &Resources::default()).await?, Some(ndarray::array![[9, 10], [0, 0]].into_dyn()));
    assert_eq!(array.async_retrieve_chunk_if_exists::<ndarray::ArrayD<u8>>(&[1, 1], &Resources::default()).await?, None);

    assert!(array.async_retrieve_partial_chunk::<ArrayBytes>(&[0, 0], &[0..2], &Resources::default()).await.is_err());
    assert!(array.async_retrieve_partial_chunk::<ArrayBytes>(&[0, 0], &[0..3, 0..3], &Resources::default()).await.is_err());
    assert_eq!(array.async_retrieve_partial_chunk::<ArrayBytes>(&[0, 0], &[0..2, 0..2], &Resources::default()).await?, vec![1, 2, 5, 6].into());
    assert_eq!(array.async_retrieve_partial_chunk::<ArrayBytes>(&[0, 0], &[0..1, 0..2], &Resources::default()).await?, vec![1, 2].into());
    assert_eq!(array.async_retrieve_partial_chunk::<ArrayBytes>(&[0, 0], &[0..2, 1..2], &Resources::default()).await?, vec![2, 6].into());

    assert!(array.async_retrieve_partial_chunk::<ndarray::ArrayD<u8>>(&[0, 0], &[0..3, 0..3], &Resources::default()).await.is_err());
    assert!(array.async_retrieve_partial_chunk::<ndarray::ArrayD<u16>>(&[0, 0], &[0..2, 0..2], &Resources::default()).await.is_err());
    assert_eq!(array.async_retrieve_partial_chunk::<ndarray::ArrayD<u8>>(&[0, 0], &[0..2, 0..2], &Resources::default()).await?, ndarray::array![[1, 2], [5, 6]].into_dyn());
    assert_eq!(array.async_retrieve_partial_chunk::<ndarray::ArrayD<u8>>(&[0, 0], &[0..1, 0..2], &Resources::default()).await?, ndarray::array![[1, 2]].into_dyn());
    assert_eq!(array.async_retrieve_partial_chunk::<ndarray::ArrayD<u8>>(&[0, 0], &[0..2, 1..2], &Resources::default()).await?, ndarray::array![[2], [6]].into_dyn());

    assert!(array.async_retrieve_chunks::<ArrayBytes>(&[0..2], &Resources::default()).await.is_err());
    assert_eq!(array.async_retrieve_chunks::<ArrayBytes>(&[0..0, 0..0], &Resources::default()).await?, vec![].into());
    assert_eq!(array.async_retrieve_chunks::<ArrayBytes>(&[0..1, 0..1], &Resources::default()).await?, vec![1, 2, 5, 6].into());
    assert_eq!(array.async_retrieve_chunks::<ArrayBytes>(&[0..2, 0..2], &Resources::default()).await?, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 0, 0, 0, 0, 0].into());
    assert_eq!(array.async_retrieve_chunks::<ArrayBytes>(&[0..2, 1..2], &Resources::default()).await?, vec![3, 4, 7, 8, 0, 0, 0, 0].into());
    assert_eq!(array.async_retrieve_chunks::<ArrayBytes>(&[0..1, 1..3], &Resources::default()).await?, vec![3, 4, 0, 0, 7, 8, 0, 0].into());

    assert!(array.async_retrieve_chunks::<ndarray::ArrayD<u8>>(&[0..2], &Resources::default()).await.is_err());
    assert!(array.async_retrieve_chunks::<ndarray::ArrayD<u16>>(&[0..2, 0..2], &Resources::default()).await.is_err());
    assert_eq!(array.async_retrieve_chunks::<ndarray::ArrayD<u8>>(&[0..2, 0..2], &Resources::default()).await?, ndarray::array![[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 0, 0], [0, 0, 0, 0]].into_dyn());
    assert_eq!(array.async_retrieve_chunks::<ndarray::ArrayD<u8>>(&[0..2, 1..2], &Resources::default()).await?, ndarray::array![[3, 4], [7, 8], [0, 0], [0, 0]].into_dyn());
    assert_eq!(array.async_retrieve_chunks::<ndarray::ArrayD<u8>>(&[0..1, 1..3], &Resources::default()).await?, ndarray::array![[3, 4, 0, 0], [7, 8, 0, 0]].into_dyn());

    assert!(array.async_retrieve_array_subset::<ArrayBytes>(&[0..4], &Resources::default()).await.is_err());
    assert_eq!(array.async_retrieve_array_subset::<ArrayBytes>(&[0..0, 0..0], &Resources::default()).await?, vec![].into());
    assert_eq!(array.async_retrieve_array_subset::<ArrayBytes>(&[0..2, 0..2], &Resources::default()).await?, vec![1, 2, 5, 6].into());
    assert_eq!(array.async_retrieve_array_subset::<ArrayBytes>(&[0..4, 0..4], &Resources::default()).await?, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 0, 0, 0, 0, 0].into());
    assert_eq!(array.async_retrieve_array_subset::<ArrayBytes>(&[1..3, 1..3], &Resources::default()).await?, vec![6, 7, 10 ,0].into());
    assert_eq!(array.async_retrieve_array_subset::<ArrayBytes>(&[5..7, 5..6], &Resources::default()).await?, vec![0, 0].into()); // OOB -> fill value
    assert_eq!(array.async_retrieve_array_subset::<ArrayBytes>(&[0..5, 0..5], &Resources::default()).await?, vec![1, 2, 3, 4, 0, 5, 6, 7, 8, 0, 9, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0].into()); // OOB -> fill value

    assert!(array.async_retrieve_array_subset::<ndarray::ArrayD<u8>>(&[0..4], &Resources::default()).await.is_err());
    assert!(array.async_retrieve_array_subset::<ndarray::ArrayD<u16>>(&[0..4, 0..4], &Resources::default()).await.is_err());
    assert_eq!(array.async_retrieve_array_subset::<ndarray::ArrayD<u8>>(&[0..0, 0..0], &Resources::default()).await?, ndarray::Array2::<u8>::zeros((0, 0)).into_dyn());
    assert_eq!(array.async_retrieve_array_subset::<ndarray::ArrayD<u8>>(&[0..4, 0..4], &Resources::default()).await?, ndarray::array![[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 0, 0], [0, 0, 0, 0]].into_dyn());
    assert_eq!(array.async_retrieve_array_subset::<ndarray::ArrayD<u8>>(&[1..3, 1..3], &Resources::default()).await?, ndarray::array![[6, 7], [10 ,0]].into_dyn());
    assert_eq!(array.async_retrieve_array_subset::<ndarray::ArrayD<u8>>(&[5..7, 5..6], &Resources::default()).await?, ndarray::array![[0], [0]].into_dyn()); // OOB -> fill value
    assert_eq!(array.async_retrieve_array_subset::<ndarray::ArrayD<u8>>(&[0..5, 0..5], &Resources::default()).await?, ndarray::array![[1, 2, 3, 4, 0], [5, 6, 7, 8, 0], [9, 10, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]].into_dyn()); // OOB -> fill value

    assert!(array.async_partial_decoder(&[0], &Resources::default()).await.is_err());
    assert!(array.async_partial_decoder(&[0, 0], &Resources::default()).await?.partial_decode(&[0..1], &options, &Resources::default()).await.is_err());
    assert_eq!(array.async_partial_decoder(&[5, 0], &Resources::default()).await?.partial_decode(&[0..1, 0..2], &options, &Resources::default()).await?, vec![0, 0].into()); // OOB -> fill value
    assert_eq!(array.async_partial_decoder(&[0, 0], &Resources::default()).await?.partial_decode(&[0..1, 0..2], &options, &Resources::default()).await?, vec![1, 2].into());
    assert_eq!(array.async_partial_decoder(&[0, 0], &Resources::default()).await?.partial_decode(&[0..2, 1..2], &options, &Resources::default()).await?, vec![2, 6].into());

    Ok(())
}

#[tokio::test]
#[cfg_attr(miri, ignore)] // FIXME: Check if this failure is real
async fn array_async_read_uncompressed() -> Result<(), Box<dyn std::error::Error>> {
    array_async_read(false).await
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn array_async_read_shard_compress() -> Result<(), Box<dyn std::error::Error>> {
    array_async_read(true).await
}

async fn array_str_impl(
    array: Array<zarrs_storage::store::MemoryStore>,
) -> Result<(), Box<dyn std::error::Error>> {
    // Store a single chunk
    array
        .async_store_chunk(&[0, 0], &["a", "bb", "ccc", "dddd"], &Resources::default())
        .await?;
    assert_eq!(
        array
            .async_retrieve_chunk::<Vec<String>>(&[0, 0], &Resources::default())
            .await?,
        &["a", "bb", "ccc", "dddd"]
    );

    // Write array subset with full chunks
    array
        .async_store_array_subset(
            &[2..4, 0..4],
            &[
                "1", "22", "333", "4444", "55555", "666666", "7777777", "88888888",
            ],
            &Resources::default(),
        )
        .await?;
    assert_eq!(
        array
            .async_retrieve_chunk::<Vec<String>>(&[1, 0], &Resources::default())
            .await?,
        &["1", "22", "55555", "666666"]
    );
    assert_eq!(
        array
            .async_retrieve_chunk::<Vec<String>>(&[1, 1], &Resources::default())
            .await?,
        &["333", "4444", "7777777", "88888888"]
    );

    // Write array subset with partial chunks
    array
        .async_store_array_subset(
            &[1..3, 1..3],
            &["S1", "S22", "S333", "S4444"],
            &Resources::default(),
        )
        .await?;
    assert_eq!(
        array
            .async_retrieve_chunk::<Vec<String>>(&[0, 0], &Resources::default())
            .await?,
        &["a", "bb", "ccc", "S1"]
    );
    assert_eq!(
        array
            .async_retrieve_chunk::<Vec<String>>(&[0, 1], &Resources::default())
            .await?,
        &["", "", "S22", ""]
    );
    assert_eq!(
        array
            .async_retrieve_chunk::<Vec<String>>(&[1, 0], &Resources::default())
            .await?,
        &["1", "S333", "55555", "666666"]
    );
    assert_eq!(
        array
            .async_retrieve_chunk::<Vec<String>>(&[1, 1], &Resources::default())
            .await?,
        &["S4444", "4444", "7777777", "88888888"]
    );

    // Write multiple chunks
    array
        .async_store_chunks(
            &[0..1, 0..2],
            &["a", "bb", "ccc", "dddd", "C0", "C11", "C222", "C3333"],
            &Resources::default(),
        )
        .await?;
    assert_eq!(
        array
            .async_retrieve_chunk::<Vec<String>>(&[0, 0], &Resources::default())
            .await?,
        &["a", "bb", "C0", "C11"]
    );
    assert_eq!(
        array
            .async_retrieve_chunk::<Vec<String>>(&[0, 1], &Resources::default())
            .await?,
        &["ccc", "dddd", "C222", "C3333"]
    );
    assert_eq!(
        array
            .async_retrieve_chunks::<Vec<String>>(&[0..1, 0..2], &Resources::default())
            .await?,
        &["a", "bb", "ccc", "dddd", "C0", "C11", "C222", "C3333"]
    );

    // Full chunk requests
    assert_eq!(
        array
            .async_retrieve_array_subset::<Vec<String>>(&[0..4, 0..4], &Resources::default())
            .await?,
        &[
            "a", "bb", "ccc", "dddd", "C0", "C11", "C222", "C3333", //
            "1", "S333", "S4444", "4444", "55555", "666666", "7777777", "88888888" //
        ]
    );

    // Partial chunk requests
    assert_eq!(
        array
            .async_retrieve_array_subset::<Vec<String>>(&[1..3, 1..3], &Resources::default())
            .await?,
        &["C11", "C222", "S333", "S4444"]
    );

    // Incompatible chunks / bytes
    assert!(
        array
            .async_store_chunks(&[0..0, 0..2], &["a", "bb"], &Resources::default())
            .await
            .is_err()
    );
    assert!(
        array
            .async_store_chunks(&[0..1, 0..2], &["a", "bb"], &Resources::default())
            .await
            .is_err()
    );

    Ok(())
}

#[tokio::test]
async fn array_str_async_simple() -> Result<(), Box<dyn std::error::Error>> {
    let store = std::sync::Arc::new(zarrs_storage::store::MemoryStore::new());
    let array_path = "/array";
    let mut builder = ArrayBuilder::new(
        vec![4, 4], // array shape
        vec![2, 2], // regular chunk shape
        data_type::string(),
        "",
    );
    builder.bytes_to_bytes_codecs(vec![
        #[cfg(feature = "gzip")]
        Arc::new(zarrs::array::codec::GzipCodec::new(5)?),
    ]);

    let array = builder.build(store, array_path).unwrap();
    array_str_impl(array).await
}

#[tokio::test]
async fn array_str_async_sharded_transpose() -> Result<(), Box<dyn std::error::Error>> {
    for index_location in [VlenIndexLocation::Start, VlenIndexLocation::End] {
        let store = std::sync::Arc::new(zarrs_storage::store::MemoryStore::new());
        let array_path = "/array";
        let mut builder = ArrayBuilder::new(
            vec![4, 4], // array shape
            vec![2, 2], // regular chunk shape
            data_type::string(),
            "",
        );
        builder.array_to_array_codecs(vec![Arc::new(TransposeCodec::new(
            TransposeOrder::new(&[1, 0]).unwrap(),
        ))]);
        builder.array_to_bytes_codec(Arc::new(
            zarrs::array::codec::array_to_bytes::sharding::ShardingCodecBuilder::new(
                vec![NonZeroU64::new(2).unwrap(), NonZeroU64::new(1).unwrap()],
                &data_type::string(),
            )
            .array_to_bytes_codec(Arc::new(
                VlenCodec::default().with_index_location(index_location),
            ))
            .bytes_to_bytes_codecs(vec![
                #[cfg(feature = "gzip")]
                Arc::new(zarrs::array::codec::GzipCodec::new(5)?),
            ])
            .build(),
        ));

        let array = builder.build(store, array_path).unwrap();
        array_str_impl(array).await?;
    }
    Ok(())
}

type AsyncStore = zarrs_storage::store::MemoryStore;

/// Helper to call `async_retrieve_array_subset_into` and return the output bytes.
async fn async_retrieve_into_vec(
    array: &Array<AsyncStore>,
    subset: &[std::ops::Range<u64>],
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let subset = ArraySubset::from(subset.to_vec());
    let num_elements = subset.num_elements_usize();
    let data_type_size = array
        .data_type()
        .as_fixed()
        .expect("expected fixed data type")
        .size();
    let shape: Vec<u64> = subset.shape().to_vec();
    let total_bytes = num_elements * data_type_size;
    let mut output = vec![0u8; total_bytes];

    {
        let output_slice = unsafe_cell_slice::UnsafeCellSlice::new(&mut output);
        let full_subset = ArraySubset::new_with_shape(shape.clone());
        let view = unsafe {
            // SAFETY: single view, no overlap
            ArrayBytesFixedDisjointView::new(output_slice, data_type_size, &shape, full_subset)?
        };
        let mut target = ArrayBytesTarget::Fixed(view);
        array
            .async_retrieve_array_subset_into(&subset, &mut target, &Resources::default())
            .await?;
    }

    Ok(output)
}

#[allow(clippy::single_range_in_vec_init)]
#[rustfmt::skip]
async fn array_async_read_into(array: &Array<AsyncStore>) -> Result<(), Box<dyn std::error::Error>> {
    // 1  2 | 3  4
    // 5  6 | 7  8
    // -----|-----
    // 9 10 | 0  0
    // 0  0 | 0  0
    array.async_store_chunk(&[0, 0], &[1u8, 2, 0, 0], &Resources::default()).await?;
    array.async_store_chunk(&[0, 1], &[3u8, 4, 7, 8], &Resources::default()).await?;
    array.async_store_array_subset(&[1..3, 0..2], &[5u8, 6, 9, 10], &Resources::default()).await?;

    // Full array retrieval (multi-chunk)
    assert_eq!(
        async_retrieve_into_vec(array, &[0..4, 0..4]).await?,
        vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 0, 0, 0, 0, 0]
    );

    // Cross-chunk subset
    assert_eq!(async_retrieve_into_vec(array, &[1..3, 1..3]).await?, vec![6, 7, 10, 0]);

    // Single chunk (aligned)
    assert_eq!(async_retrieve_into_vec(array, &[0..2, 0..2]).await?, vec![1, 2, 5, 6]);

    // OOB -> fill value
    assert_eq!(async_retrieve_into_vec(array, &[5..7, 5..6]).await?, vec![0, 0]);

    // Empty subset (test via retrieve_array_subset for comparison; _into doesn't support empty views)
    assert_eq!(array.async_retrieve_array_subset::<ArrayBytes>(&[0..0, 0..0], &Resources::default()).await?, Vec::<u8>::new().into());

    // Dimensionality mismatch should error
    let subset_1d = ArraySubset::from(vec![0..4u64]);
    let shape_1d: Vec<u64> = vec![4];
    let mut buf = vec![0u8; 4];
    let slice = unsafe_cell_slice::UnsafeCellSlice::new(&mut buf);
    let full = ArraySubset::new_with_shape(shape_1d.clone());
    let view = unsafe {
        ArrayBytesFixedDisjointView::new(slice, 1, &shape_1d, full).unwrap()
    };
    let mut target = ArrayBytesTarget::Fixed(view);
    assert!(array.async_retrieve_array_subset_into(&subset_1d, &mut target, &Resources::default()).await.is_err());

    Ok(())
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn array_async_read_into_uncompressed() -> Result<(), Box<dyn std::error::Error>> {
    let store = Arc::new(zarrs_storage::store::MemoryStore::new());
    let array = ArrayBuilder::new(vec![4, 4], vec![2, 2], data_type::uint8(), 0u8)
        .bytes_to_bytes_codecs(vec![])
        .build(store, "/array")?;

    array_async_read_into(&array).await
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn array_async_read_into_sharded() -> Result<(), Box<dyn std::error::Error>> {
    let store = Arc::new(zarrs_storage::store::MemoryStore::new());
    let mut builder = ArrayBuilder::new(vec![4, 4], vec![2, 2], data_type::uint8(), 0u8);
    builder
        .subchunk_shape(vec![1, 1])
        .bytes_to_bytes_codecs(vec![
            #[cfg(feature = "gzip")]
            Arc::new(zarrs::array::codec::GzipCodec::new(5)?),
        ]);
    let array = builder.build(store, "/array")?;

    array_async_read_into(&array).await
}

#[expect(clippy::single_range_in_vec_init)]
async fn array_async_read_subchunks(sharded: bool) -> Result<(), Box<dyn std::error::Error>> {
    let store = Arc::new(zarrs_storage::store::MemoryStore::new());
    let mut builder = ArrayBuilder::new(vec![8, 8], vec![4, 4], data_type::uint16(), 0u16);
    if sharded {
        builder.subchunk_shape(vec![2, 2]);
    }
    let array = builder.build(store, "/array")?;

    let data: Vec<u16> = (0..array.shape().iter().product())
        .map(|i| i as u16)
        .collect();
    array
        .async_store_array_subset(&array.subset_all(), &data, &Resources::default())
        .await?;

    if sharded {
        assert_eq!(
            array.subchunk_grid().as_chunk_grid().unwrap().grid_shape(),
            &[4, 4]
        );

        let compare = array
            .async_retrieve_array_subset::<Vec<u16>>(&[4..6, 6..8], &Resources::default())
            .await?;
        let test = array
            .async_retrieve_subchunk::<Vec<u16>>(&[2, 3], &Resources::default())
            .await?;
        assert_eq!(compare, test);

        let subset = ArraySubset::new_with_ranges(&[2..6, 2..6]);
        let subchunks = ArraySubset::new_with_ranges(&[1..3, 1..3]);
        let compare = array
            .async_retrieve_array_subset::<Vec<u16>>(&subset, &Resources::default())
            .await?;
        let test = array
            .async_retrieve_subchunks::<Vec<u16>>(&subchunks, &Resources::default())
            .await?;
        assert_eq!(compare, test);
    } else {
        assert!(matches!(array.subchunk_grid(), ChunkGridDecodedRef::None));
        let chunks = ArraySubset::new_with_ranges(&[0..2, 0..2]);
        assert!(matches!(
            array
                .async_retrieve_subchunk::<Vec<u16>>(&[1, 1], &Resources::default())
                .await,
            Err(ArrayError::MissingSubchunkGrid)
        ));
        assert!(matches!(
            array
                .async_retrieve_subchunks::<Vec<u16>>(&chunks, &Resources::default())
                .await,
            Err(ArrayError::MissingSubchunkGrid)
        ));
    }

    assert!(
        array
            .async_retrieve_subchunk::<Vec<u16>>(&[0], &Resources::default())
            .await
            .is_err()
    );
    assert!(
        array
            .async_retrieve_subchunks::<Vec<u16>>(&[0..1], &Resources::default())
            .await
            .is_err()
    );

    Ok(())
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn array_async_read_subchunks_sharded() -> Result<(), Box<dyn std::error::Error>> {
    array_async_read_subchunks(true).await
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn array_async_read_subchunks_unsharded() -> Result<(), Box<dyn std::error::Error>> {
    array_async_read_subchunks(false).await
}

#[tokio::test]
async fn array_async_partial_decode_sharded_fixed_reads_partial_subchunk()
-> Result<(), Box<dyn std::error::Error>> {
    use zarrs::array::codec::array_to_bytes::sharding::ShardingCodecBuilder;
    use zarrs_storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
    use zarrs_storage::store::MemoryStore;

    let store = Arc::new(PerformanceMetricsStorageAdapter::new(Arc::new(
        MemoryStore::default(),
    )));
    let data_type = data_type::uint8();
    let sharding = ShardingCodecBuilder::new(vec![NonZeroU64::new(8).unwrap()], &data_type);
    let mut builder = ArrayBuilder::new(vec![32], vec![32], data_type, 0u8);
    builder.array_to_bytes_codec(sharding.build_arc());
    let array = builder.build(store.clone(), "/array")?;
    let data: Vec<u8> = (0..32).collect();
    array
        .async_store_array_subset(&array.subset_all(), &data, &Resources::default())
        .await?;

    let decoder = array
        .async_partial_decoder(&[0], &Resources::default())
        .await?;
    store.reset();
    let bytes = decoder
        .partial_decode(
            &ArraySubset::new_with_ranges(&[8..10]),
            &CodecOptions::default(),
            &Resources::default(),
        )
        .await?;
    assert_eq!(bytes.into_fixed()?.as_ref(), &[8, 9]);
    assert_eq!(store.bytes_read(), 2);

    Ok(())
}
