//! Synchronous one-file TIFF operations. See spec/operations/tiff.md.
use std::{io, path::Path};
use tiff_core::{ByteOrder, TagValue};
use tiff_reader::{Ifd, TiffFile};
mod writer;
pub use writer::{Finished, Options, Writer};

/// One native operation or an actionable file error.
pub type Result<T> = std::result::Result<T, Error>;
/// Stable category from tiff.h and the underlying diagnostic.
#[derive(Debug)]
pub struct Error(pub i32, pub String);
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.1.fmt(f)
    }
}
impl std::error::Error for Error {}
fn invalid(s: &str) -> Error {
    Error(1, s.into())
}
fn unsupported(s: &str) -> Error {
    Error(2, s.into())
}
fn limit() -> Error {
    Error(3, "TIFF size or block limit exceeded".into())
}
impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error(
            if e.kind() == io::ErrorKind::AlreadyExists {
                5
            } else {
                4
            },
            e.to_string(),
        )
    }
}
impl From<tiff_reader::TiffError> for Error {
    fn from(e: tiff_reader::TiffError) -> Self {
        use tiff_reader::TiffError::*;
        let code = match &e {
            Io(..) => 4,
            IfdNotFound(_) => 1,
            DecodeOutputTooLarge { .. } | DecodeOutputAllocationFailed { .. } => 3,
            UnsupportedCompression(_)
            | UnsupportedBitsPerSample(_)
            | UnsupportedVersion(_)
            | UnsupportedSampleFormat(_)
            | UnsupportedPredictor(_)
            | UnsupportedPlanarConfiguration(_) => 2,
            _ => 6,
        };
        Error(code, e.to_string())
    }
}
fn endian(order: ByteOrder) -> u32 {
    if order == ByteOrder::LittleEndian {
        1
    } else {
        2
    }
}
const NATIVE: u32 = if cfg!(target_endian = "little") { 1 } else { 2 };

/// Native interleaved TIFF samples, with TIFF SampleFormat codes.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    /// Pixels per row.
    pub width: u32,
    /// Rows per page.
    pub height: u32,
    /// Bits per stored sample.
    pub bits: u32,
    /// TIFF SampleFormat, 1 unsigned, 2 signed or 3 IEEE.
    pub format: u32,
    /// Samples per interleaved pixel.
    pub channels: u32,
}
impl Layout {
    /// Check the supported layout and compute its exact active length.
    pub fn byte_len(self) -> Result<usize> {
        if self.width == 0 || self.height == 0 {
            return Err(invalid("empty TIFF page"));
        }
        if !matches!(
            (self.format, self.bits, self.channels),
            (1 | 2, 8 | 16 | 32 | 64, 1) | (3, 32 | 64, 1 | 2) | (1, 8, 3)
        ) {
            return Err(unsupported("unsupported TIFF sample layout"));
        }
        [self.width, self.height, self.bits / 8, self.channels]
            .into_iter()
            .try_fold(1usize, |x, y| x.checked_mul(y as usize))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(limit)
    }
}
#[derive(Default, Debug, Clone, Copy)]
#[repr(C)]
/// Optional rational TIFF X and Y resolutions.
pub struct Resolution {
    /// X numerator.
    pub xn: u32,
    /// X denominator, zero when unavailable.
    pub xd: u32,
    /// Y numerator.
    pub yn: u32,
    /// Y denominator, zero when unavailable.
    pub yd: u32,
    /// Resolution unit, zero if absent, 1 unspecified, 2 inch, 3 cm.
    pub unit: u32,
}

/// Effective tag values and presence flags as defined in include/tiff.h.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct PageInfo {
    /// Stored samples.
    pub layout: Layout,
    /// Pixels per unit or all zeros to omit.
    pub resolution: Resolution,
    /// 1 for BigTIFF.
    pub big: u32,
    /// 1 little or 2 big endian, 0 selects native for writes.
    pub byteorder: u32,
    /// TIFF code, 1 raw, 5 LZW or 8 Deflate for writing, 0 writes raw.
    pub compression: u32,
    /// PhotometricInterpretation or u32::MAX if absent.
    pub photometric: u32,
    /// PlanarConfiguration, 1 for interleaved.
    pub planar: u32,
    /// Orientation, top-left defaults to 1.
    pub orientation: u32,
    /// Predictor code, 1 means no prediction.
    pub predictor: u32,
    /// Strip height, zero for tiled input or automatic sizing on write.
    pub rows: u32,
    /// Tile width, zero for strips.
    pub tile_width: u32,
    /// Tile height, zero for strips.
    pub tile_height: u32,
    /// Presence and layout bits defined in the private C header.
    pub flags: u32,
    /// Zero if eligible, otherwise a native error category.
    pub status: u32,
    /// Byte length.
    pub bytes: u64,
    /// Length of the description as UTF-8 bytes.
    pub description_bytes: u64,
    /// Largest declared block byte count.
    pub encoded_max: u64,
    /// Largest logical decoded block size.
    pub decoded_max: u64,
    /// Description spacing field, NaN if absent.
    pub spacing: f64,
    /// ModelPixelScale X or NaN.
    pub scale_x: f64,
    /// ModelPixelScale Y or NaN.
    pub scale_y: f64,
    /// ModelPixelScale Z or NaN.
    pub scale_z: f64,
}
#[derive(Clone, Copy)]
/// Independent per-page and per-block limits, excluding metadata and codec state.
pub struct Limits {
    /// Maximum destination size for one page.
    pub page_bytes: u64,
    /// Maximum individual stored and decoded block length.
    pub block_bytes: u64,
    /// Allow a full extra page of tiled decoding workspace.
    pub allow_tiles: bool,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            page_bytes: 1 << 30,
            block_bytes: 64 << 20,
            allow_tiles: false,
        }
    }
}
/// File-backed physical pages. Keep the source unchanged until drop.
pub struct Reader {
    file: TiffFile,
    limits: Limits,
}
fn value(i: &Ifd, code: u16) -> Option<&TagValue> {
    i.tag(code).map(|t| &t.value)
}
fn rational(i: &Ifd, code: u16) -> [u32; 2] {
    value(i, code)
        .and_then(|v| v.as_rational_slice()?.first().copied())
        .unwrap_or_default()
}
fn description(i: &Ifd) -> Option<&str> {
    value(i, 270)?.as_str()
}
fn maximum(i: &Ifd, tag: u16) -> Result<u64> {
    match value(i, tag) {
        Some(TagValue::Short(v)) => v.iter().max().copied().map(u64::from),
        Some(TagValue::Long(v)) => v.iter().max().copied().map(u64::from),
        Some(TagValue::Long8(v)) => v.iter().max().copied(),
        _ => None,
    }
    .ok_or_else(|| Error(6, "missing or invalid TIFF block sizes".into()))
}
impl Reader {
    /// Parse the physical IFD chain with the decoded cache disabled.
    pub fn open(path: &Path, limits: Limits) -> Result<Self> {
        if limits.block_bytes == 0 || limits.page_bytes == 0 {
            return Err(invalid("zero TIFF limit"));
        }
        let options = tiff_reader::OpenOptions {
            block_cache_bytes: 0,
            block_cache_slots: 0,
            decode_output_bytes: limits.page_bytes.min(isize::MAX as u64) as usize,
            ..Default::default()
        };
        let file = TiffFile::open_with_options(path, options)?;
        if file.ifd_count() == 0 {
            return Err(Error(6, "empty TIFF".into()));
        }
        Ok(Self { file, limits })
    }
    /// Number of physical top-level IFDs.
    pub fn page_count(&self) -> usize {
        self.file.ifd_count()
    }
    /// Optional image description for one physical IFD.
    pub fn description(&self, index: usize) -> Result<Option<&str>> {
        Ok(description(self.file.ifd(index)?))
    }
    /// Inspect tags and eligibility without decoding pixels.
    pub fn page_info(&self, index: usize) -> Result<PageInfo> {
        let i = self.file.ifd(index)?;
        let l = i.raster_layout()?;
        let short = |code| value(i, code).and_then(TagValue::as_u16).map(u32::from);
        let layout = Layout {
            width: i.width(),
            height: i.height(),
            bits: l.bits_per_sample.into(),
            format: short(339).unwrap_or(1),
            channels: i.samples_per_pixel().into(),
        };
        let byteorder = endian(self.file.byte_order());
        let compression = u32::from(i.compression());
        let planar = u32::from(i.planar_configuration());
        let predictor = u32::from(i.predictor());
        let photometric = short(262).unwrap_or(u32::MAX);
        let orientation = short(274).unwrap_or(if i.tag(274).is_some() { 0 } else { 1 });
        let tiled = i.is_tiled();
        let (tile_width, tile_height, rows) = if tiled {
            (i.tile_width().unwrap_or(0), i.tile_height().unwrap_or(0), 0)
        } else {
            (0, 0, i.rows_per_strip())
        };
        let (w, h) = if tiled {
            (tile_width, tile_height)
        } else {
            (layout.width, rows.min(layout.height))
        };
        if w == 0 || h == 0 {
            return Err(Error(6, "invalid TIFF block dimensions".into()));
        }
        let encoded_max = maximum(i, if tiled { 325 } else { 279 })?;
        let decoded_max = (w as u64 * h as u64)
            .checked_mul(l.checked_pixel_stride_bytes().map_err(|_| limit())? as u64)
            .ok_or_else(limit)?;
        let bytes = layout.byte_len().map(|n| n as u64);
        let supported = match (layout.channels, photometric) {
            (1, 1) | (3, 2) => true,
            (2, 1) => matches!(
                i.extra_samples()?.as_slice(),
                [] | [tiff_core::ExtraSample::Unspecified]
            ),
            _ => false,
        };
        let status = if let Err(ref e) = bytes {
            e.0 as u32
        } else if !supported
            || planar != 1
            || orientation != 1
            || !matches!(compression, 1 | 5 | 8 | 32946 | 32773)
            || (tiled && !self.limits.allow_tiles)
        {
            2
        } else if bytes.as_ref().is_ok_and(|&n| n > self.limits.page_bytes)
            || encoded_max.max(decoded_max) > self.limits.block_bytes
        {
            3
        } else {
            0
        };
        let direct = !tiled
            && compression == 1
            && layout.channels == 1
            && planar == 1
            && predictor == 1
            && i.fill_order() == 1
            && byteorder == NATIVE
            && status == 0;
        let [xn, xd] = rational(i, 282);
        let [yn, yd] = rational(i, 283);
        let resolution = Resolution {
            xn,
            xd,
            yn,
            yd,
            unit: short(296).unwrap_or(0),
        };
        let desc = description(i);
        let spacing = desc
            .and_then(|s| {
                s.lines()
                    .find_map(|line| line.strip_prefix("spacing=")?.parse::<f64>().ok())
            })
            .unwrap_or(f64::NAN);
        let scale = match value(i, 33550) {
            Some(TagValue::Double(v)) if v.len() == 3 => [v[0], v[1], v[2]],
            _ => [f64::NAN; 3],
        };
        let has = |code| i.tag(code).is_some();
        let reduced = value(i, 254)
            .and_then(TagValue::as_u32)
            .is_some_and(|x| x & 1 != 0);
        let flags = [
            has(274),
            has(284),
            has(339),
            has(270),
            has(330),
            reduced,
            direct,
            has(296),
            has(259),
            has(262),
        ]
        .into_iter()
        .enumerate()
        .fold(0, |bits, (j, b)| bits | ((b as u32) << j));
        Ok(PageInfo {
            layout,
            resolution,
            big: self.file.is_bigtiff() as u32,
            byteorder,
            compression,
            photometric,
            planar,
            orientation,
            predictor,
            rows,
            tile_width,
            tile_height,
            flags,
            status,
            bytes: bytes.unwrap_or(0),
            description_bytes: desc.map_or(0, |s| s.len() as u64),
            encoded_max,
            decoded_max,
            spacing,
            scale_x: scale[0],
            scale_y: scale[1],
            scale_z: scale[2],
        })
    }
    /// Decode one complete zero-based page. Discard output on error.
    pub fn read_page_into(&self, index: usize, layout: Layout, dst: &mut [u8]) -> Result<()> {
        let p = self.page_info(index)?;
        if p.status != 0 {
            return Err(Error(
                p.status as i32,
                format!("ineligible TIFF page {index}, layout, codec or memory limits"),
            ));
        }
        if layout != p.layout || dst.len() as u64 != p.bytes {
            return Err(invalid("page layout or active length mismatch"));
        }
        self.file.read_image_bytes_into(index, dst)?;
        Ok(())
    }
}
mod ffi;
