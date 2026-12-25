//! Buffers that threads keep for the decodes of the stored bytes of chunks that are decoded before
//! their elements are read from them (see [`ComputeResources::kept_decode_buffer_limit`]).

use std::cell::Cell;

use crate::{
    BytesRepresentation, BytesToBytesCodecTraits, CodecError, CodecOptions, ComputeResources,
    CowBytes, InvalidBytesLengthError,
};

thread_local! {
    /// The decode buffer this thread keeps, empty if none.
    static KEPT: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
}

/// A decoded value in a buffer that goes back to the thread that drops it.
struct KeptBuffer(Vec<u8>);

impl AsRef<[u8]> for KeptBuffer {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl Drop for KeptBuffer {
    fn drop(&mut self) {
        // In place of any buffer the thread kept (a thread that is exiting keeps none)
        let buffer = std::mem::take(&mut self.0);
        let _ = KEPT.try_with(|kept| kept.set(buffer));
    }
}

/// Decode `encoded`, the stored bytes of a chunk, with `codec`: into a buffer that this thread
/// kept if the codec decodes into buffers and the decoded value has a fixed size of at most the
/// kept decode buffer limit, the size of the kept buffer (as the chunks of an array mostly are),
/// so that a thread decoding many chunks does not page in a new buffer for each. The buffer goes
/// back to the thread that drops the decoded value, which keeps it in place of any other.
///
/// # Errors
/// Returns the codec's decoding error, or an [`InvalidBytesLengthError`] if a value of a fixed size
/// decodes to another.
pub(crate) fn decode<'a>(
    codec: &dyn BytesToBytesCodecTraits,
    encoded: CowBytes<'a>,
    decoded_representation: &BytesRepresentation,
    options: &CodecOptions,
    resources: &ComputeResources,
) -> Result<CowBytes<'a>, CodecError> {
    let fixed = match decoded_representation {
        BytesRepresentation::FixedSize(len) => usize::try_from(*len).ok(),
        BytesRepresentation::BoundedSize(_) | BytesRepresentation::UnboundedSize => None,
    };
    let limit = resources.kept_decode_buffer_limit();
    if let (Some(into), Some(len)) = (
        codec.as_decode_into(),
        fixed.filter(|&len| len > 0 && len <= limit),
    ) {
        let mut buffer = KEPT.try_with(Cell::take).unwrap_or_default();
        if buffer.capacity() != len {
            buffer = Vec::with_capacity(len);
        }
        buffer.clear();
        into.decode_into(
            encoded,
            decoded_representation,
            &mut buffer.spare_capacity_mut()[..len],
            options,
            resources,
        )?;
        // SAFETY: a successful `decode_into` initialises all of its output, the first `len` bytes
        unsafe { buffer.set_len(len) };
        return Ok(CowBytes::Shared(bytes::Bytes::from_owner(KeptBuffer(
            buffer,
        ))));
    }
    let decoded = codec.decode(encoded, decoded_representation, options, resources)?;
    match fixed {
        Some(len) if decoded.len() != len => {
            Err(InvalidBytesLengthError::new(decoded.len(), len).into())
        }
        _ => Ok(decoded),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::borrow::Cow;
    use std::mem::MaybeUninit;
    use std::sync::Arc;

    use zarrs_plugin::{ExtensionName, ZarrVersion};

    use crate::{
        BytesToBytesCodecDecodeInto, CodecMetadataOptions, CodecTraits, RecommendedConcurrency,
        copy_decoded_bytes_into,
    };

    /// A test codec that decodes into buffers by copying.
    #[derive(Debug)]
    struct CopyCodec;

    impl ExtensionName for CopyCodec {
        fn name(&self, _: ZarrVersion) -> Option<Cow<'static, str>> {
            None
        }
    }

    impl CodecTraits for CopyCodec {
        fn configuration(
            &self,
            _: ZarrVersion,
            _: &CodecMetadataOptions,
        ) -> Option<zarrs_metadata::Configuration> {
            None
        }
    }

    impl BytesToBytesCodecTraits for CopyCodec {
        fn recommended_concurrency(
            &self,
            _: &BytesRepresentation,
        ) -> Result<RecommendedConcurrency, CodecError> {
            Ok(RecommendedConcurrency::new_maximum(1))
        }
        fn into_dyn(self: Arc<Self>) -> Arc<dyn BytesToBytesCodecTraits> {
            self
        }
        fn encoded_representation(&self, repr: &BytesRepresentation) -> BytesRepresentation {
            *repr
        }
        fn encode<'a>(
            &self,
            bytes: CowBytes<'a>,
            _: &CodecOptions,
            _: &ComputeResources,
        ) -> Result<CowBytes<'a>, CodecError> {
            Ok(bytes)
        }
        fn decode<'a>(
            &self,
            bytes: CowBytes<'a>,
            _: &BytesRepresentation,
            _: &CodecOptions,
            _: &ComputeResources,
        ) -> Result<CowBytes<'a>, CodecError> {
            Ok(bytes)
        }
        fn as_decode_into(&self) -> Option<&dyn BytesToBytesCodecDecodeInto> {
            Some(self)
        }
    }

    // SAFETY: copies all of the encoded value into an output of its length, or fails.
    unsafe impl BytesToBytesCodecDecodeInto for CopyCodec {
        fn decode_into(
            &self,
            encoded_value: CowBytes<'_>,
            _: &BytesRepresentation,
            output: &mut [MaybeUninit<u8>],
            _: &CodecOptions,
            _: &ComputeResources,
        ) -> Result<(), CodecError> {
            Ok(copy_decoded_bytes_into(&encoded_value, output)?)
        }
    }

    fn decode_with(
        encoded_len: usize,
        len: usize,
        limit: usize,
    ) -> Result<CowBytes<'static>, CodecError> {
        let encoded: Vec<u8> = (0..=255u8).cycle().take(encoded_len).collect();
        decode(
            &CopyCodec,
            CowBytes::Shared(encoded.into()),
            &BytesRepresentation::FixedSize(len as u64),
            &CodecOptions::default(),
            &ComputeResources::default().with_kept_decode_buffer_limit(limit),
        )
    }

    fn decode_kept(len: usize, limit: usize) -> CowBytes<'static> {
        let decoded = decode_with(len, len, limit).unwrap();
        let expected: Vec<u8> = (0..=255u8).cycle().take(len).collect();
        assert_eq!(&*decoded, expected.as_slice());
        decoded
    }

    /// The buffer this thread keeps, if any: its address and capacity.
    fn kept() -> (usize, usize) {
        KEPT.with(|kept| {
            let buffer = kept.take();
            let found = (buffer.as_ptr() as usize, buffer.capacity());
            kept.set(buffer);
            found
        })
    }

    /// A decoded value of a size within the limit is in a buffer that goes back to the thread that
    /// drops it, which reuses it for its next decode of that size; a value of another size gets a
    /// new buffer, which the thread then keeps in place of the other; a value over the limit, or
    /// with no limit, is decoded as without one.
    #[test]
    fn decoded_values_reuse_kept_buffers() {
        KEPT.take();
        let first = decode_kept(64, 64);
        let pointer = first.as_ptr() as usize;
        drop(first);
        assert_eq!(kept(), (pointer, 64));
        let second = decode_kept(64, 64);
        assert_eq!(second.as_ptr() as usize, pointer);
        assert_eq!(kept().1, 0);
        drop(second);

        let other = decode_kept(32, 64);
        assert_ne!(other.as_ptr() as usize, pointer);
        drop(other);
        assert_eq!(kept().1, 32);

        for (len, limit) in [(128, 64), (32, 0)] {
            drop(decode_kept(len, limit));
            assert_eq!(kept().1, 32);
        }
    }

    /// A value of a fixed size that decodes to another is an error, with or without a kept buffer.
    #[test]
    fn decoded_values_have_their_fixed_size() {
        for limit in [0, 64] {
            assert!(decode_with(10, 12, limit).is_err());
            assert!(decode_with(12, 12, limit).is_ok());
        }
    }

    /// A buffer goes back to the thread that drops the decoded value.
    #[test]
    fn kept_buffers_go_back_to_the_dropping_thread() {
        KEPT.take();
        let decoded = decode_kept(64, 64);
        let pointer = decoded.as_ptr() as usize;
        let on_other = std::thread::spawn(move || {
            drop(decoded);
            kept().0
        })
        .join()
        .unwrap();
        assert_eq!(on_other, pointer);
        assert_eq!(kept().1, 0);
    }
}
