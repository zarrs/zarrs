//! The `uint2` data type.

use super::macros::register_data_type_plugin;
use zarrs_data_type::prelude::*;

/// The `uint2` data type.
#[derive(Debug, Clone, Copy)]
pub struct UInt2DataType;
register_data_type_plugin!(UInt2DataType);
zarrs_plugin::impl_extension_aliases!(UInt2DataType, v3: "uint2");

impl FixedDataTypeTraits for UInt2DataType {
    fn size(&self) -> usize {
        1
    }
}

impl DataTypeTraits for UInt2DataType {
    fn into_data_type(self: std::sync::Arc<Self>) -> DataType {
        DataType::Fixed(self)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn configuration(&self, _version: zarrs_plugin::ZarrVersion) -> zarrs_metadata::Configuration {
        zarrs_metadata::Configuration::default()
    }

    fn fill_value(
        &self,
        fill_value_metadata: &zarrs_metadata::FillValueMetadata,
        _version: zarrs_plugin::ZarrVersion,
    ) -> Result<FillValue, DataTypeFillValueMetadataError> {
        let int = fill_value_metadata
            .as_u64()
            .ok_or(DataTypeFillValueMetadataError)?;
        // uint2 range: 0 to 3
        if int > 3 {
            return Err(DataTypeFillValueMetadataError);
        }
        #[expect(clippy::cast_possible_truncation)]
        Ok(FillValue::from(int as u8))
    }

    fn metadata_fill_value(
        &self,
        fill_value: &FillValue,
    ) -> Result<zarrs_metadata::FillValueMetadata, DataTypeFillValueError> {
        let bytes: [u8; 1] = fill_value
            .as_ne_bytes()
            .try_into()
            .map_err(|_| DataTypeFillValueError)?;
        let number = u8::from_ne_bytes(bytes);
        Ok(zarrs_metadata::FillValueMetadata::from(number))
    }

    fn compatible_element_types(&self) -> &'static [std::any::TypeId] {
        const TYPES: [std::any::TypeId; 1] = [std::any::TypeId::of::<u8>()];
        &TYPES
    }
}

zarrs_data_type::codec_traits::impl_pack_bits_data_type_traits!(UInt2DataType, 2, unsigned, 1);
zarrs_data_type::codec_traits::impl_bytes_data_type_traits!(UInt2DataType, 1);
zarrs_data_type::codec_traits::impl_cast_value_data_type_traits_unsigned_integer!(
    UInt2DataType,
    u8,
    2
);
