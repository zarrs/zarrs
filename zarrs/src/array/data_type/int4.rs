//! The `int4` data type.

use super::macros::register_data_type_plugin;
use zarrs_data_type::prelude::*;

/// The `int4` data type.
#[derive(Debug, Clone, Copy)]
pub struct Int4DataType;
register_data_type_plugin!(Int4DataType);
zarrs_plugin::impl_extension_aliases!(Int4DataType, v3: "int4");

impl FixedDataTypeTraits for Int4DataType {
    fn size(&self) -> usize {
        1
    }
}

impl DataTypeTraits for Int4DataType {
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
            .as_i64()
            .ok_or(DataTypeFillValueMetadataError)?;
        // int4 range: -8 to 7
        if !(-8..=7).contains(&int) {
            return Err(DataTypeFillValueMetadataError);
        }
        #[expect(clippy::cast_possible_truncation)]
        Ok(FillValue::from(int as i8))
    }

    fn metadata_fill_value(
        &self,
        fill_value: &FillValue,
    ) -> Result<zarrs_metadata::FillValueMetadata, DataTypeFillValueError> {
        let bytes: [u8; 1] = fill_value
            .as_ne_bytes()
            .try_into()
            .map_err(|_| DataTypeFillValueError)?;
        let number = i8::from_ne_bytes(bytes);
        Ok(zarrs_metadata::FillValueMetadata::from(number))
    }

    fn compatible_element_types(&self) -> &'static [std::any::TypeId] {
        const TYPES: [std::any::TypeId; 1] = [std::any::TypeId::of::<i8>()];
        &TYPES
    }
}

zarrs_data_type::codec_traits::impl_pack_bits_data_type_traits!(Int4DataType, 4, signed, 1);
zarrs_data_type::codec_traits::impl_bytes_data_type_traits!(Int4DataType, 1);
zarrs_data_type::codec_traits::impl_cast_value_data_type_traits_signed_integer!(
    Int4DataType,
    i8,
    4
);
