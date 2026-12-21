//! Synchronous logical regions in one local HDF5 dataset. See spec/operations/hdf5.md.
use rust_hdf5::{
    ByteOrder, DatatypeMessage, FillValue, H5Dataset, H5File, H5Type, LinkClass, StorageLayout,
};
use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
/// Default admission limit for one decoded storage chunk.
pub const DEFAULT_LIMIT: usize = 64 << 20;

mod sealed {
    pub trait Sealed {}
}
/// Supported native scalar, with the same representation as one dataset element.
pub trait Pixel: H5Type + sealed::Sealed {
    /// Corresponding scalar type.
    const TYPE: Scalar;
}

// Keep the ABI numbers, runtime dispatch and exact type checks in one list.
macro_rules! scalars {
    ($($kind:ident: $ty:ty = $id:literal),* $(,)?) => {
        /// Exact scalar representation in host memory.
        #[repr(u32)]
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        pub enum Scalar {
            $(#[doc = stringify!($ty)] $kind = $id),*
        }

        macro_rules! dispatch {
            ($code:expr, $op:ident, $args:expr) => {
                match $code {
                    $($id => $op::<$ty>($args),)*
                    _ => Err("invalid HDF5 dtype".into()),
                }
            }
        }

        $(
            impl sealed::Sealed for $ty {}
            impl Pixel for $ty {
                const TYPE: Scalar = Scalar::$kind;
            }
        )*

        impl Scalar {
            fn parse(mut dt: DatatypeMessage) -> Result<Self> {
                // read_slice_into converts byte order. No other conversion is
                // permitted, even for types with the same element width.
                match &mut dt {
                    DatatypeMessage::FixedPoint { byte_order, .. }
                    | DatatypeMessage::FloatingPoint { byte_order, .. }
                        if matches!(byte_order, ByteOrder::LittleEndian | ByteOrder::BigEndian) => {
                            *byte_order = ByteOrder::LittleEndian;
                        }
                    _ => return Err("unsupported HDF5 datatype".into()),
                }
                $(if dt == <$ty>::hdf5_type() { return Ok(Self::$kind); })*
                Err("expected full-width integer or IEEE float".into())
            }

            /// Number of bytes per sample.
            pub fn bytes(self) -> usize {
                match self { $(Self::$kind => std::mem::size_of::<$ty>()),* }
            }
        }
    }
}

scalars!(
    U8: u8 = 1, I8: i8 = 2,
    U16: u16 = 3, I16: i16 = 4,
    U32: u32 = 5, I32: i32 = 6,
    U64: u64 = 7, I64: i64 = 8,
    F32: f32 = 9, F64: f64 = 10,
);

mod ffi;

/// File configuration for new datasets.
#[derive(Clone, Copy)]
pub struct Options {
    /// 0 for no compression, 1–9 for Deflate.
    pub deflate: u32,
    /// Byte shuffle before optional compression.
    pub shuffle: bool,
    /// Request a file barrier before publishing.
    pub sync: bool,
    /// Maximum decoded bytes per physical chunk.
    pub max_chunk_bytes: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            deflate: 0,
            shuffle: false,
            sync: false,
            max_chunk_bytes: DEFAULT_LIMIT,
        }
    }
}

/// Dataset dimensions in file order. No implicit axis interpretation.
pub struct Info {
    /// Logical shape, last dimension fastest.
    pub shape: Vec<u64>,
    /// Storage shape, empty for contiguous.
    pub chunks: Vec<u64>,
    /// Scalar type after native byte ordering.
    pub dtype: Scalar,
}

impl Info {
    fn new(shape: &[u64], chunks: &[u64], dtype: Scalar, limit: usize) -> Result<Self> {
        if limit == 0 || !(1..=5).contains(&shape.len()) || shape.contains(&0) {
            return Err("expected positive rank 1-5 shape and chunk limit".into());
        }
        if !chunks.is_empty()
            && (chunks.len() != shape.len() || chunks.contains(&0) || bytes(chunks, dtype)? > limit)
        {
            return Err("invalid or oversized storage chunk".into());
        }
        Ok(Self {
            shape: shape.to_vec(),
            chunks: chunks.to_vec(),
            dtype,
        })
    }
    fn check<T: Pixel>(&self, start: &[u64], count: &[u64], len: usize) -> Result<()> {
        if T::TYPE != self.dtype {
            return Err("pixel type mismatch".into());
        }
        if start.len() != self.shape.len()
            || count.len() != start.len()
            || start
                .iter()
                .zip(count)
                .zip(&self.shape)
                .any(|((&i, &n), &d)| n == 0 || i >= d || n > d - i)
        {
            return Err("region outside dataset or wrong rank".into());
        }
        if len != bytes(count, self.dtype)? / self.dtype.bytes() {
            return Err("wrong active region length".into());
        }
        Ok(())
    }
}
fn bytes(dims: &[u64], dtype: Scalar) -> Result<usize> {
    dims.iter()
        .try_fold(dtype.bytes(), |n, &d| {
            n.checked_mul(usize::try_from(d).ok()?)
        })
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| "region byte overflow".into())
}
fn name_parts(name: &str) -> Result<(&str, &str)> {
    let name = name.strip_prefix('/').unwrap_or(name);
    if name.contains('\0') || name.split('/').any(|p| matches!(p, "" | "." | "..")) {
        return Err("invalid dataset path".into());
    }
    Ok(name.rsplit_once('/').unwrap_or(("", name)))
}

/// Stable read-only view of one local dataset.
pub struct Reader {
    dataset: H5Dataset,
    info: Info,
    _file: H5File,
}
impl Reader {
    /// Open a hard-linked dataset. No external storage or virtual datasets.
    pub fn open(path: impl AsRef<Path>, name: &str, max_chunk_bytes: usize) -> Result<Self> {
        let (parent, leaf) = name_parts(name)?;
        let file = H5File::open(path)?;
        let mut group = file.root_group();
        for part in parent.split('/').filter(|s| !s.is_empty()) {
            if !matches!(group.link_class(part)?, LinkClass::Hard) {
                return Err("expected hard link".into());
            }
            group = group.group(part)?;
        }
        if !matches!(group.link_class(leaf)?, LinkClass::Hard) {
            return Err("expected hard link".into());
        }
        let dataset = file.dataset(name)?;
        let chunks = match dataset.storage_layout()? {
            StorageLayout::Contiguous if dataset.external_files()?.is_empty() => vec![],
            StorageLayout::Chunked => dataset
                .chunk_dims()
                .filter(|v| !v.is_empty())
                .ok_or("missing chunk dimensions")?,
            _ => return Err("unsupported HDF5 storage layout".into()),
        };
        if matches!(dataset.fill_value()?, FillValue::Undefined) {
            return Err("undefined fill value".into());
        }
        for f in dataset.filters()? {
            let supported = match f.id {
                1 | 2 | 3 | 32015 => true,
                // Both plugin IDs cover several different compression algorithms.
                32001 => f.cd_values.get(6) == Some(&1), // Blosc LZ4
                32008 => f.cd_values.get(4) == Some(&2), // Bitshuffle LZ4
                _ => false,
            };
            if !supported {
                return Err(format!("unsupported HDF5 filter {}", f.id).into());
            }
        }
        let info = Info::new(
            &dataset.shape()?,
            &chunks,
            Scalar::parse(dataset.datatype()?)?,
            max_chunk_bytes,
        )?;
        Ok(Self {
            dataset,
            info,
            _file: file,
        })
    }
    /// Immutable metadata for sizing active buffers.
    pub fn info(&self) -> &Info {
        &self.info
    }
    /// Read directly into one native-order, tightly packed destination.
    pub fn read_into<T: Pixel>(&self, start: &[u64], count: &[u64], dst: &mut [T]) -> Result<()> {
        self.info.check::<T>(start, count, dst.len())?;
        self.dataset.read_slice_into(dst, start, count)?;
        Ok(())
    }
}

// Use a private sibling directory so the backend's truncating create cannot
// overwrite a competing file. Hard-link installation fails if the target exists.
struct Stage {
    target: PathBuf,
    temp: PathBuf,
}
impl Stage {
    fn new(path: &Path) -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let target = std::env::current_dir()?.join(path);
        if target.try_exists()? {
            return Err("output already exists".into());
        }
        let parent = target.parent().ok_or("missing output parent")?;
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = parent.join(format!(".cp-h5-{}-{id}", std::process::id()));
            match fs::create_dir(&dir) {
                Ok(()) => {
                    return Ok(Self {
                        target,
                        temp: dir.join("data.h5"),
                    })
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            }
        }
    }
}
impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.temp);
        if let Some(dir) = self.temp.parent() {
            let _ = fs::remove_dir(dir);
        }
    }
}

/// A new staged file. Drop aborts. Only finish publishes.
pub struct Writer {
    dataset: H5Dataset,
    file: H5File,
    stage: Stage,
    info: Info,
    sync: bool,
    failed: bool,
}
impl Writer {
    /// Create a fixed-size dataset. Pass an empty chunk shape for contiguous storage.
    pub fn create<T: Pixel>(
        path: impl AsRef<Path>,
        name: &str,
        shape: &[u64],
        chunks: &[u64],
        options: Options,
    ) -> Result<Self> {
        let info = Info::new(shape, chunks, T::TYPE, options.max_chunk_bytes)?;
        let (parent, leaf) = name_parts(name)?;
        if options.deflate > 9
            || (chunks.is_empty() && (options.shuffle || options.deflate != 0))
            || chunks.iter().zip(shape).any(|(c, d)| c > d)
        {
            return Err("invalid chunks or compression options".into());
        }
        shape
            .iter()
            .try_fold(T::TYPE.bytes() as u64, |n, &d| n.checked_mul(d))
            .ok_or("dataset size overflow")?;
        let stage = Stage::new(path.as_ref())?;
        let file = H5File::create(&stage.temp)?;
        let mut group = file.root_group();
        for part in parent.split('/').filter(|s| !s.is_empty()) {
            group = group.create_group(part)?
        }
        let mut builder = group.new_dataset::<T>().shape(shape);
        if !chunks.is_empty() {
            builder = builder.chunk(chunks)
        }
        if options.shuffle {
            builder = builder.shuffle()
        }
        if options.deflate != 0 {
            builder = builder.deflate(options.deflate)
        }
        let dataset = builder.create(leaf)?;
        Ok(Self {
            file,
            dataset,
            info,
            stage,
            sync: options.sync,
            failed: false,
        })
    }
    /// Write or replace one bounded logical region. The caller retains the source.
    pub fn write<T: Pixel>(&mut self, start: &[u64], count: &[u64], src: &[T]) -> Result<()> {
        if self.failed {
            return Err("discard failed HDF5 writer".into());
        }
        self.info.check::<T>(start, count, src.len())?;
        self.failed = true;
        self.dataset.write_slice(start, count, src)?;
        self.failed = false;
        Ok(())
    }
    /// Finalize metadata and publish without replacing an existing file.
    pub fn finish(self) -> Result<()> {
        if self.failed {
            return Err("discard failed HDF5 writer".into());
        }
        // Explicit dataset flush would force a barrier even in ordinary-close mode.
        // Finalize the file while the dataset is still live so errors reach the caller.
        if self.sync {
            self.file.close()?
        } else {
            self.file.close_no_sync()?
        }
        drop(self.dataset);
        fs::hard_link(&self.stage.temp, &self.stage.target)?;
        Ok(())
    }
}
