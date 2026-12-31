//! Synchronous full-block I/O for existing local Zarr v3 arrays.
//! See spec/operations/zarr.md for the supported profiles and ownership contract.
mod ffi;
mod volume;

use std::{
    borrow::Cow,
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};
use zarrs::array::{
    codec::api::{ArrayToBytesCodecTraits, CodecOptions},
    Array, ArrayBytes, ArrayMetadataV3, ChunkShape,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const MIB: usize = 1 << 20;
/// Default decoded chunk admission limit used by both bindings.
pub const DEFAULT_LIMIT: usize = 64 * MIB;

/// File policy. Neither writable mode synchronizes directory entries.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Access {
    /// Reject writes.
    ReadOnly,
    /// Ordinary buffered writes, close before rename.
    Close,
    /// Also call sync_all on the staged file before rename.
    SyncAll,
}

#[derive(PartialEq, Eq)]
enum Codec {
    Raw,
    Zstd,
    Blosc,
}

fn read_frame(
    mut reader: impl Read,
    len: usize,
    decoded: usize,
    buffer: &mut Vec<u8>,
) -> Result<&[u8]> {
    // The decoded size limit checked at open also bounds this arithmetic.
    if len == 0 || len > decoded * 2 + MIB {
        return Err("invalid encoded size".into());
    }
    if len > buffer.len() {
        // The previous frame is dead. Avoid copying it or holding two frames
        // during growth. Keep initialized bytes for subsequent shorter reads.
        *buffer = Vec::new();
        buffer.try_reserve_exact(len)?;
        buffer.resize(len, 0);
    }
    let frame = &mut buffer[..len];
    reader.read_exact(frame)?;
    Ok(frame)
}

/// Metadata and codec plan. No open files, block cache or retained caller buffers.
pub struct ZarrArray {
    root: PathBuf,
    access: Access,
    json: String,
    dtype: String,
    array: Array<()>,
    shape: ChunkShape,
    chunks: Vec<u64>,
    bytes: usize,
    codec: Codec,
    swap: bool,
    options: CodecOptions,
}

impl ZarrArray {
    /// Open an array directory containing zarr.json. Never create or modify metadata.
    pub fn open(path: impl AsRef<Path>, access: Access, max_chunk_bytes: usize) -> Result<Self> {
        let root = fs::canonicalize(path)?;
        let mut json = String::new();
        File::open(root.join("zarr.json"))?
            .take(MIB as u64 + 1)
            .read_to_string(&mut json)?;
        if json.len() > MIB {
            return Err("metadata exceeds 1 MiB".into());
        }
        let m: ArrayMetadataV3 = serde_json::from_str(&json)?;
        if !(1..=5).contains(&m.shape.len())
            || m.shape.contains(&0)
            || m.chunk_grid.name() != "regular"
            || m.chunk_key_encoding.name() != "default"
            || !m.storage_transformers.is_empty()
        {
            return Err(
                "expected positive regular array, rank 1-5, default keys, no storage transformers"
                    .into(),
            );
        }
        let dtype = m.data_type.name().to_owned();
        let width = match dtype.as_str() {
            "uint8" | "int8" => 1usize,
            "uint16" | "int16" => 2,
            "uint32" | "int32" | "float32" => 4,
            "uint64" | "int64" | "float64" | "complex64" => 8,
            "complex128" => 16,
            _ => return Err("unsupported Zarr data type".into()),
        };
        let Some((bytes_codec, tail)) = m.codecs.split_first() else {
            return Err("missing bytes codec".into());
        };
        if bytes_codec.name() != "bytes" {
            return Err("expected bytes codec first".into());
        }
        let swap = match bytes_codec
            .configuration()
            .and_then(|c| c.get("endian"))
            .and_then(|v| v.as_str())
        {
            Some("little") => cfg!(target_endian = "big"),
            Some("big") => cfg!(target_endian = "little"),
            _ if width == 1 => false,
            _ => return Err("missing or invalid bytes endian".into()),
        } && width > 1;
        let codec = match tail {
            [] => Codec::Raw,
            [c] if c.name() == "zstd" => Codec::Zstd,
            [c] if c.name() == "blosc"
                && matches!(
                    c.configuration()
                        .and_then(|v| v.get("cname"))
                        .and_then(|v| v.as_str()),
                    Some("lz4" | "zstd")
                ) =>
            {
                Codec::Blosc
            }
            _ => return Err("unsupported Zarr codec chain".into()),
        };
        // zarrs validates the grid, keys, codec settings and fill. I/O below uses
        // the resulting plan without a filesystem store's per-key lock table.
        let array = Array::new_with_metadata(Arc::new(()), "/", m.into())?;
        let shape = array.chunk_shape(&[0; 5][..array.shape().len()])?;
        let chunks: Vec<_> = shape.iter().map(|n| n.get()).collect();
        let bytes = chunks
            .iter()
            .try_fold(width, |n, &d| n.checked_mul(usize::try_from(d).ok()?))
            .filter(|&n| n <= max_chunk_bytes && n <= (isize::MAX as usize - MIB) / 2)
            .ok_or("chunk size exceeds limit")?;
        if array.data_type().fixed_size() != Some(width)
            || array.fill_value().as_ne_bytes().len() != width
        {
            return Err("invalid sample width".into());
        }
        let options = CodecOptions::default()
            .with_concurrent_target(1)
            .with_store_empty_chunks(true);
        Ok(Self {
            root,
            access,
            json,
            dtype,
            array,
            shape,
            chunks,
            bytes,
            codec,
            swap,
            options,
        })
    }

    /// Logical dimensions in metadata order.
    pub fn shape(&self) -> &[u64] {
        self.array.shape()
    }
    /// Physical chunk dimensions including edge padding.
    pub fn chunks(&self) -> &[u64] {
        &self.chunks
    }
    /// Zarr scalar name.
    pub fn dtype(&self) -> &str {
        &self.dtype
    }
    /// One native-order sample for absent keys.
    pub fn fill(&self) -> &[u8] {
        self.array.fill_value().as_ne_bytes()
    }
    /// Original UTF-8 zarr.json including application attributes.
    pub fn metadata(&self) -> &str {
        &self.json
    }
    /// Exact active buffer length.
    pub fn chunk_bytes(&self) -> usize {
        self.bytes
    }
    /// True if both directions bypass codec buffers.
    pub fn direct(&self) -> bool {
        self.codec == Codec::Raw && !self.swap
    }

    fn path(&self, index: &[u64], len: usize) -> Result<PathBuf> {
        if len != self.bytes {
            return Err("wrong active chunk byte length".into());
        }
        if index.len() != self.chunks.len()
            || index
                .iter()
                .zip(self.shape())
                .zip(&self.chunks)
                .any(|((&i, &n), &c)| i >= n.div_ceil(c))
        {
            return Err("chunk index outside grid".into());
        }
        Ok(self.root.join(self.array.chunk_key(index).as_str()))
    }

    fn fill_block(&self, dst: &mut [u8]) {
        let fill = self.fill();
        if fill.iter().all(|&b| b == fill[0]) {
            dst.fill(fill[0])
        } else {
            for p in dst.chunks_exact_mut(fill.len()) {
                p.copy_from_slice(fill)
            }
        }
    }

    /// Read one complete block. Discard the destination on I/O or codec error.
    pub fn read_chunk_into(&self, index: &[u64], dst: &mut [u8]) -> Result<()> {
        self.read_chunk_with_buffer(index, dst, &mut Vec::new())
    }

    fn read_chunk_with_buffer(
        &self,
        index: &[u64],
        dst: &mut [u8],
        encoded: &mut Vec<u8>,
    ) -> Result<()> {
        let path = self.path(index, dst.len())?;
        let mut file = match File::open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                self.fill_block(dst);
                return Ok(());
            }
            Err(e) => return Err(e.into()),
        };
        let len = usize::try_from(file.metadata()?.len())?;
        if self.codec == Codec::Raw {
            if len != self.bytes {
                return Err("incorrect raw chunk size".into());
            }
            file.read_exact(dst)?;
        } else {
            let buf = read_frame(&mut file, len, self.bytes, encoded)?;
            if self.codec == Codec::Zstd {
                // zarrs' generic decoder allocates from the frame size. Decode
                // straight into the bounded caller buffer with its same backend.
                if zstd::bulk::decompress_to_buffer(buf, dst)? != self.bytes {
                    return Err("wrong Zstd decoded length".into());
                }
            } else {
                decode_blosc(buf, dst)?;
            }
        }
        if self.swap {
            let component = if self.dtype().starts_with("complex") {
                self.fill().len() / 2
            } else {
                self.fill().len()
            };
            for v in dst.chunks_exact_mut(component) {
                v.reverse()
            }
        }
        Ok(())
    }

    /// Replace a single key. The source includes all edge padding.
    pub fn write_chunk(&self, index: &[u64], src: &[u8]) -> Result<()> {
        if self.access == Access::ReadOnly {
            return Err("read-only array".into());
        }
        let path = self.path(index, src.len())?;
        let encoded = if self.direct() {
            Cow::Borrowed(src)
        } else {
            self.array.codecs().encode(
                ArrayBytes::new_flen(src),
                &self.shape,
                self.array.data_type(),
                self.array.fill_value(),
                &self.options,
            )?
        };
        if encoded.len() > self.bytes * 2 + MIB {
            return Err("encoded chunk exceeds limit".into());
        }
        replace(&path, &encoded, self.access)
    }
}

// zarrs' Vec-returning decoder duplicates the entire decoded block. Use its
// validator and the same C-Blosc context API with the existing exclusive span.
fn decode_blosc(src: &[u8], dst: &mut [u8]) -> Result<()> {
    if src.len() < 16 || zarrs::array::codec::blosc_validate(src) != Some(dst.len()) {
        return Err("invalid Blosc frame or decoded length".into());
    }
    // SAFETY: blosc_cbuffer_validate checked the complete source length and
    // nbytes. The two slices are disjoint, live and exactly bounded. This call
    // uses one thread, returns synchronously and retains neither pointer.
    let written = unsafe {
        blosc_src::blosc_decompress_ctx(src.as_ptr().cast(), dst.as_mut_ptr().cast(), dst.len(), 1)
    };
    if usize::try_from(written)? != dst.len() {
        return Err("Blosc decompression failed".into());
    }
    Ok(())
}

fn replace(path: &Path, bytes: &[u8], access: Access) -> Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let parent = path.parent().ok_or("missing chunk directory")?;
    fs::create_dir_all(parent)?;
    let (tmp, mut file) = loop {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let tmp = parent.join(format!(".cp-{}-{id}.tmp", std::process::id()));
        match File::create_new(&tmp) {
            Ok(f) => break (tmp, f),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    };
    let result = (|| -> io::Result<()> {
        file.write_all(bytes)?;
        if access == Access::SyncAll {
            file.sync_all()?
        }
        drop(file);
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    Ok(result?)
}

#[test]
fn short_read_cannot_reuse_old_frame_bytes() {
    let mut buffer = vec![42; 256];
    let err = read_frame(&[1, 2][..], 3, 256, &mut buffer).unwrap_err();
    assert_eq!(
        err.downcast_ref::<io::Error>().unwrap().kind(),
        io::ErrorKind::UnexpectedEof
    );
    assert_eq!(
        read_frame(&[3, 4][..], 2, 256, &mut buffer).unwrap(),
        [3, 4]
    );
    assert_eq!(buffer.len(), 256);
}
