use super::*;
use std::fs::{self, File, OpenOptions};
use std::io::{Seek, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use tiff_core::{Compression, ExtraSample, PhotometricInterpretation, SampleFormat, Tag};
use tiff_writer::{ImageBuilder, TiffVariant, TiffWriter, WriteOptions};

impl From<tiff_writer::Error> for Error {
    fn from(e: tiff_writer::Error) -> Self {
        use tiff_writer::Error::*;
        let code = match &e {
            Io(_) => 4,
            ClassicOffsetOverflow { .. } | ClassicByteCountOverflow { .. } => 3,
            _ => 6,
        };
        Error(code, e.to_string())
    }
}
#[derive(Clone, Copy, Default)]
#[repr(C)]
/// Strip writer options. Defaults to automatic variant and native raw output.
pub struct Options {
    /// 0 auto, 1 Classic or 2 BigTIFF.
    pub variant: u32,
    /// 1 little or 2 big endian, 0 selects native for writes.
    pub byteorder: u32,
    /// TIFF code, 1 raw, 5 LZW or 8 Deflate for writing, 0 writes raw.
    pub compression: u32,
    /// Strip height, zero for tiled input or automatic sizing on write.
    pub rows: u32,
    /// Pixels per unit or all zeros to omit.
    pub resolution: Resolution,
    /// Optional Deflate level 1 through 9. Zero keeps the codec default.
    pub deflate_level: u32,
}
#[derive(Debug, Clone, Copy)]
#[repr(C)]
/// Result of successful file finalization.
pub struct Finished {
    /// Physical page count.
    pub pages: u64,
    /// Byte length.
    pub bytes: u64,
    /// 1 for BigTIFF.
    pub big: u64,
}

struct Stage {
    tmp: PathBuf,
    target: PathBuf,
}
impl Stage {
    fn create(path: &Path) -> Result<(File, Self)> {
        let target = std::path::absolute(path)?;
        if target.try_exists()? {
            return Err(io::Error::from(io::ErrorKind::AlreadyExists).into());
        }
        static ID: AtomicU64 = AtomicU64::new(0);
        let tmp = target.with_file_name(format!(
            ".cp-tiff-{}-{}-{}.tmp",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        let file = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        Ok((file, Self { tmp, target }))
    }

    fn remove(&mut self) -> Result<()> {
        if !self.tmp.as_os_str().is_empty() {
            fs::remove_file(&self.tmp)?;
            self.tmp.clear();
        }
        Ok(())
    }
}
impl Drop for Stage {
    fn drop(&mut self) {
        let _ = self.remove();
    }
}
/// One streaming file. Dropping a staged writer removes its temporary file.
/// The caller owns cleanup of direct files, including on failure.
pub struct Writer {
    inner: Option<TiffWriter<io::BufWriter<File>>>,
    stage: Option<Stage>,
    options: Options,
    codec: Compression,
    pages: u64,
}
impl Writer {
    /// Create an exclusive staged file next to the target.
    pub fn create(path: &Path, options: Options) -> Result<Self> {
        Self::open(path, options, false)
    }

    /// Create a new file directly in a private directory owned by the caller.
    ///
    /// The name is visible immediately. Existing names are never replaced.
    /// On any failure, including initialization, discard the private series.
    /// Neither abort nor drop removes a direct file.
    pub fn create_direct(path: &Path, options: Options) -> Result<Self> {
        Self::open(path, options, true)
    }

    fn open(path: &Path, mut options: Options, direct: bool) -> Result<Self> {
        let variant = match options.variant {
            0 => TiffVariant::Auto,
            1 => TiffVariant::Classic,
            2 => TiffVariant::BigTiff,
            _ => return Err(invalid("invalid TIFF variant")),
        };
        if options.byteorder == 0 {
            options.byteorder = NATIVE;
        }
        let byte_order = match options.byteorder {
            1 => ByteOrder::LittleEndian,
            2 => ByteOrder::BigEndian,
            _ => return Err(invalid("invalid byte order")),
        };
        let codec = match options.compression {
            0 | 1 => Compression::None,
            5 => Compression::Lzw,
            8 => Compression::Deflate,
            _ => return Err(unsupported("unsupported TIFF compression")),
        };
        if options.deflate_level > 9
            || (options.deflate_level != 0 && codec != Compression::Deflate)
        {
            return Err(invalid("expected level 1 through 9 with Deflate only"));
        }
        let r = options.resolution;
        let fields = [r.xn, r.xd, r.yn, r.yd, r.unit];
        if fields.iter().any(|&v| v != 0) && (fields.contains(&0) || r.unit > 3) {
            return Err(invalid("invalid TIFF resolution"));
        }
        let (file, stage) = if direct {
            (
                OpenOptions::new().write(true).create_new(true).open(path)?,
                None,
            )
        } else {
            let (file, stage) = Stage::create(path)?;
            (file, Some(stage))
        };
        let inner = TiffWriter::new(
            // Coalesce small IFD writes. Ordinary strips bypass this buffer.
            io::BufWriter::with_capacity(4096, file),
            WriteOptions {
                byte_order,
                variant,
            },
        )?;
        Ok(Self {
            inner: Some(inner),
            stage,
            options,
            codec,
            pages: 0,
        })
    }
    /// Append a native-order page. Any error poisons this writer.
    pub fn write_page(&mut self, layout: Layout, src: &[u8], description: &str) -> Result<()> {
        // Taking ownership first also poisons on an unwinding codec.
        let mut w = self.inner.take().ok_or_else(poisoned)?;
        let len = layout.byte_len()?;
        if len != src.len() {
            return Err(invalid("wrong active length"));
        }
        if !description.is_ascii() || description.as_bytes().contains(&0) {
            return Err(invalid("TIFF description must be ASCII without NUL"));
        }
        let row = len / layout.height as usize;
        let rows = if self.options.rows == 0 {
            (262144 / row).max(1) as u32
        } else {
            self.options.rows
        }
        .min(layout.height);
        let mut b = ImageBuilder::new(layout.width, layout.height)
            .samples_per_pixel(layout.channels as u16)
            .bits_per_sample(layout.bits as u16)
            .sample_format(SampleFormat::from_code(layout.format as u16).unwrap())
            .photometric(if layout.channels == 3 {
                PhotometricInterpretation::Rgb
            } else {
                PhotometricInterpretation::MinIsBlack
            })
            .compression(self.codec)
            .strips(rows);
        if layout.channels == 2 {
            b = b.extra_samples(vec![ExtraSample::Unspecified]);
        }
        if !description.is_empty() {
            b = b.tag(Tag::new(270, TagValue::Ascii(description.into())));
        }
        let r = self.options.resolution;
        if r.unit != 0 {
            b = b
                .tag(Tag::new(282, TagValue::Rational(vec![[r.xn, r.xd]])))
                .tag(Tag::new(283, TagValue::Rational(vec![[r.yn, r.yd]])))
                .tag(Tag::new(296, TagValue::Short(vec![r.unit as u16])));
        }
        let image = w.add_image(b)?;
        let mut swapped = Vec::new();
        // Reuse workspace within this page. Each strip is still a complete stream.
        let mut deflate = if self.codec == Compression::Deflate {
            let level = self.options.deflate_level;
            Some(tiff_writer::compress::DeflateEncoder::new(
                (level != 0).then_some(level),
            )?)
        } else {
            None
        };
        let mut compressed = Vec::new();
        for (index, strip) in src.chunks(row * rows as usize).enumerate() {
            // CPU tuning: no predictor or packing. Only non-native multi-byte
            // samples need a strip buffer. The fork can encode borrowed bytes.
            let bytes = if self.options.byteorder != NATIVE && layout.bits > 8 {
                swapped.clear();
                swapped.extend_from_slice(strip);
                for s in swapped.chunks_exact_mut(layout.bits as usize / 8) {
                    s.reverse();
                }
                swapped.as_slice()
            } else {
                strip
            };
            let encoded;
            let payload = if self.codec == Compression::None {
                bytes
            } else if let Some(encoder) = &mut deflate {
                encoder.compress_into(bytes, &mut compressed, index)?;
                &compressed
            } else {
                encoded =
                    tiff_writer::compress::compress_with_level(bytes, self.codec, None, index)?;
                &encoded
            };
            w.write_block_raw(&image, index, payload)?;
        }
        self.inner = Some(w);
        self.pages += 1;
        Ok(())
    }
    /// Finalize and close. Only staged files need a separate exclusive install.
    pub fn finish(mut self) -> Result<Finished> {
        let w = self.inner.take().ok_or_else(poisoned)?;
        if self.pages == 0 {
            return Err(Error(7, "cannot finish an empty TIFF".into()));
        }
        let mut file = w.finish()?;
        file.flush()?;
        let bytes = file.stream_position()?;
        drop(file);
        if let Some(stage) = &mut self.stage {
            fs::hard_link(&stage.tmp, &stage.target)?;
            stage.remove()?;
        }
        Ok(Finished {
            pages: self.pages,
            bytes,
            big: u64::from(self.options.variant == 2 || bytes > u32::MAX as u64),
        })
    }
    /// Close without finalizing. Only staged files are removed.
    pub fn abort(mut self) -> Result<()> {
        drop(self.inner.take());
        self.stage.as_mut().map_or(Ok(()), Stage::remove)
    }
}
fn poisoned() -> Error {
    Error(7, "writer failed, discard output".into())
}
impl Writer {
    pub(crate) fn poison(&mut self) {
        self.inner = None;
    }
}
