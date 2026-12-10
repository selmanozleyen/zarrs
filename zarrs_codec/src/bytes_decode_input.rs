use std::cell::RefCell;
use std::mem::MaybeUninit;

use crate::{
    BytesRepresentation, BytesToBytesCodecTraits, CodecError, CodecOptions, ComputeResources,
    CowBytes, copy_decoded_bytes_into,
};

thread_local! {
    /// The decoded bytes of [`BytesDecodeSource::decode_with_scratch`], kept for the next decode of the thread.
    static SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Immediate or deferred encoded input for an array-to-bytes decoder.
#[derive(Debug)]
pub enum BytesDecodeInput<'a> {
    /// Already-produced encoded bytes.
    Bytes(CowBytes<'a>),
    /// One pending bytes-to-bytes decode.
    Deferred(BytesDecodeSource<'a>),
}

impl<'a> From<CowBytes<'a>> for BytesDecodeInput<'a> {
    fn from(bytes: CowBytes<'a>) -> Self {
        Self::Bytes(bytes)
    }
}

impl<'a> BytesDecodeInput<'a> {
    /// Resolve this input without cloning its bytes.
    ///
    /// # Errors
    /// Returns the producer's decoding error.
    pub fn into_bytes(
        self,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        match self {
            Self::Bytes(bytes) => Ok(bytes),
            Self::Deferred(source) => source.decode(options, resources),
        }
    }
}

/// A single-use bytes-to-bytes decode whose output placement is not yet chosen.
///
/// Both decoding routes consume the source, retaining ownership of its encoded
/// bytes and ensuring that only one route can execute.
///
/// Sources cannot be cloned:
/// ```compile_fail
/// use zarrs_codec::BytesDecodeSource;
/// fn duplicate(source: BytesDecodeSource<'_>) {
///     let _ = source.clone();
/// }
/// ```
///
/// Nor can a consumed source be decoded again:
/// ```compile_fail
/// use zarrs_codec::{BytesDecodeSource, CodecOptions, ComputeResources};
/// fn twice(source: BytesDecodeSource<'_>, options: &CodecOptions, resources: &ComputeResources) {
///     let _ = source.decode(options, resources);
///     let _ = source.decode(options, resources);
/// }
/// ```
#[derive(Debug)]
pub struct BytesDecodeSource<'a> {
    codec: &'a dyn BytesToBytesCodecTraits,
    bytes: CowBytes<'a>,
    decoded_representation: BytesRepresentation,
}

impl<'a> BytesDecodeSource<'a> {
    /// Construct a source without cloning the encoded bytes.
    #[must_use]
    pub fn new(
        codec: &'a dyn BytesToBytesCodecTraits,
        bytes: CowBytes<'a>,
        decoded_representation: BytesRepresentation,
    ) -> Self {
        Self {
            codec,
            bytes,
            decoded_representation,
        }
    }

    /// Return the expected decoded representation.
    #[must_use]
    pub fn decoded_representation(&self) -> &BytesRepresentation {
        &self.decoded_representation
    }

    /// Consume this source and decode into `output`, which may be uninitialised.
    ///
    /// This decodes with the producer's [`BytesToBytesCodecDirectDecodeTraits`](crate::BytesToBytesCodecDirectDecodeTraits) implementation if it has one.
    /// Otherwise, it decodes normally and copies the decoded bytes into `output`.
    ///
    /// Every byte of `output` is initialised on success.
    /// On error, `output` may have been partially written.
    ///
    /// # Errors
    /// Returns a decoding error, including when decoded bytes do not fill `output`.
    pub fn decode_into(
        self,
        output: &mut [MaybeUninit<u8>],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<(), CodecError> {
        if let Some(codec) = self.codec.as_direct_decoder() {
            codec.decode_into_direct(
                self.bytes,
                &self.decoded_representation,
                output,
                options,
                resources,
            )
        } else {
            let decoded_value =
                self.codec
                    .decode(self.bytes, &self.decoded_representation, options, resources)?;
            Ok(copy_decoded_bytes_into(&decoded_value, output)?)
        }
    }

    /// Decode this source in pieces, passing each to `sink` in order, if its producer decodes in pieces.
    ///
    /// Returns [`None`] without calling `sink` otherwise, leaving the source to decode another way.
    ///
    /// # Errors
    /// Returns the producer's decoding error, or the first error of `sink`.
    pub fn decode_streaming(
        &self,
        sink: &mut dyn FnMut(&[u8]) -> Result<(), CodecError>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Option<Result<(), CodecError>> {
        self.codec.as_direct_decoder()?.decode_streaming(
            &self.bytes,
            &self.decoded_representation,
            sink,
            options,
            resources,
        )
    }

    /// Consume this source, decode it into a buffer that the thread keeps for later decodes, and call `f` with the decoded bytes.
    ///
    /// This is for a decode whose target is not one contiguous slice, which needs the whole decoded value before placing it.
    /// Decoding into a new allocation each time faults in every page of it, which costs as much as decompressing a large chunk.
    /// The buffer grows to the largest value the thread has decoded.
    /// A decode reentered from `f` uses a new buffer.
    ///
    /// # Errors
    /// Returns [`CodecError::UnexpectedChunkDecodedSize`] if the decoded representation is not of fixed size, a decoding error, or the error of `f`.
    pub fn decode_with_scratch<R>(
        self,
        f: impl FnOnce(&mut [u8]) -> Result<R, CodecError>,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<R, CodecError> {
        let len = self
            .decoded_representation
            .size()
            .and_then(|size| usize::try_from(size).ok())
            .ok_or_else(|| {
                CodecError::from("a scratch decode needs a decoded value of fixed size")
            })?;
        let decode = |scratch: &mut Vec<u8>| {
            if scratch.len() < len {
                scratch.resize(len, 0);
            }
            let scratch = &mut scratch[..len];
            // SAFETY: `MaybeUninit<u8>` has the layout of `u8`, and a decode only writes initialised bytes.
            let output = unsafe {
                std::slice::from_raw_parts_mut(scratch.as_mut_ptr().cast::<MaybeUninit<u8>>(), len)
            };
            self.decode_into(output, options, resources)?;
            f(scratch)
        };
        SCRATCH.with(|scratch| match scratch.try_borrow_mut() {
            Ok(mut scratch) => decode(&mut scratch),
            Err(_) => decode(&mut Vec::new()),
        })
    }

    /// Consume this source and decode normally.
    ///
    /// # Errors
    /// Returns the producer's decoding error.
    pub fn decode(
        self,
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        self.codec
            .decode(self.bytes, &self.decoded_representation, options, resources)
    }
}

#[cfg(test)]
mod tests {
    //! The `BytesDecodeSource::decode_into` fallback for codecs without a direct decoder.
    //!
    //! Run under Miri with `MIRIFLAGS=-Zmiri-ignore-leaks`: Rayon's
    //! `use_current_thread` pools retain their thread-local registry allocations.

    use crate::*;
    use std::borrow::Cow;
    use std::mem::MaybeUninit;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use zarrs_plugin::{ExtensionName, ZarrVersion};

    #[derive(Debug, Default)]
    struct Producer {
        normal: AtomicUsize,
    }

    impl ExtensionName for Producer {
        fn name(&self, _: ZarrVersion) -> Option<Cow<'static, str>> {
            None
        }
    }

    impl CodecTraits for Producer {
        fn partial_decoder_capability(&self) -> PartialDecoderCapability {
            PartialDecoderCapability {
                partial_read: false,
                partial_decode: false,
            }
        }
        fn partial_encoder_capability(&self) -> PartialEncoderCapability {
            PartialEncoderCapability {
                partial_encode: false,
            }
        }

        fn configuration(
            &self,
            _: ZarrVersion,
            _: &CodecMetadataOptions,
        ) -> Result<Option<zarrs_metadata::Configuration>, CodecCreateError> {
            Ok(None)
        }
    }

    impl BytesToBytesCodecTraits for Producer {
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
            repr: &BytesRepresentation,
            _options: &CodecOptions,
            resources: &ComputeResources,
        ) -> Result<CowBytes<'a>, CodecError> {
            self.normal.fetch_add(1, Ordering::Relaxed);
            assert_eq!(*repr, BytesRepresentation::FixedSize(3));
            assert_eq!(resources.compute_target(), 7);
            Ok(bytes)
        }
    }

    fn options() -> CodecOptions {
        CodecOptions::default()
    }

    fn resources() -> ComputeResources {
        // Default resources query Rayon. Keep that query on a single-thread local
        // pool so Miri does not start persistent global worker threads.
        thread_local! {
            static POOL: rayon::ThreadPool = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .use_current_thread()
                .build()
                .unwrap();
        }
        POOL.with(|pool| pool.install(|| ComputeResources::default().with_compute_target(7)))
    }

    #[test]
    fn byte_decode_fallback_validates_length_before_copying() {
        let producer = Producer::default();
        for len in [2, 3, 4] {
            let mut output = vec![MaybeUninit::new(0xa5); len];
            let result = BytesDecodeSource::new(
                &producer,
                vec![1, 2, 3].into(),
                BytesRepresentation::FixedSize(3),
            )
            .decode_into(&mut output, &options(), &resources());
            assert_eq!(result.is_ok(), len == 3);
            assert_eq!(
                output
                    .into_iter()
                    // SAFETY: the output is initialised.
                    .map(|byte| unsafe { byte.assume_init() })
                    .collect::<Vec<u8>>(),
                if len == 3 {
                    vec![1, 2, 3]
                } else {
                    vec![0xa5; len]
                }
            );
        }
        assert_eq!(producer.normal.load(Ordering::Relaxed), 3);
        assert!(producer.as_direct_decoder().is_none());
    }
}
