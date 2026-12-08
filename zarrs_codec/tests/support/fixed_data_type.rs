//! A fixed-size data type for tests.

use zarrs_data_type::{DataType, DataTypeFillValueError, FillValue};

/// A fixed-size data type of `self.0` bytes, without fill value metadata.
#[derive(Debug)]
struct FixedBytes(usize);

zarrs_plugin::impl_extension_aliases!(FixedBytes, v3: "test.fixed_bytes");

impl zarrs_data_type::DataTypeTraits for FixedBytes {
    fn into_data_type(self: std::sync::Arc<Self>) -> DataType {
        DataType::Fixed(self)
    }

    fn configuration(&self, _: zarrs_plugin::ZarrVersion) -> zarrs_metadata::Configuration {
        serde_json::Map::from_iter([("size".to_string(), self.0.into())]).into()
    }

    fn fill_value(
        &self,
        _: &zarrs_metadata::FillValueMetadata,
        _: zarrs_plugin::ZarrVersion,
    ) -> Result<FillValue, zarrs_data_type::DataTypeFillValueMetadataError> {
        Err(zarrs_data_type::DataTypeFillValueMetadataError)
    }

    fn metadata_fill_value(
        &self,
        _: &FillValue,
    ) -> Result<zarrs_metadata::FillValueMetadata, DataTypeFillValueError> {
        Err(DataTypeFillValueError)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl zarrs_data_type::FixedDataTypeTraits for FixedBytes {
    fn size(&self) -> usize {
        self.0
    }
}

/// A data type of `size` bytes nested in `depth` optional layers.
pub(crate) fn fixed_data_type(size: usize, depth: usize) -> DataType {
    (0..depth).fold(DataType::new(FixedBytes(size)), |data_type, _| {
        data_type.to_optional()
    })
}
