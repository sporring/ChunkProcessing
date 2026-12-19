//! Optional file benchmark for the exact layouts prepared by storage.py.
use std::{
    env,
    fs::{self, File},
    io::{BufReader, BufWriter, Write},
    path::Path,
    sync::Arc,
    time::Instant,
};
use tiff::{
    decoder::Decoder,
    encoder::{colortype::Gray16, Compression, TiffEncoder},
};
use unsafe_cell_slice::UnsafeCellSlice;
use zarrs::{
    array::{
        codec::api::{ArrayToBytesCodecTraits, CodecOptions},
        ArrayBytes, ArraySubset,
    },
    array::{Array, ArrayBytesDecodeIntoTarget, ArrayBytesFixedDisjointView},
    filesystem::FilesystemStore,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn open(path: &Path) -> Result<Array<FilesystemStore>> {
    Ok(Array::open(Arc::new(FilesystemStore::new(path)?), "/0")?)
}

fn read(
    a: &Array<FilesystemStore>,
    coord: &[u64; 5],
    dims: &[u64; 5],
    buf: &mut [u16],
) -> Result<()> {
    let source = a.chunk_subset(coord)?;
    let local = ArraySubset::new_with_shape(dims.to_vec());
    let bytes = UnsafeCellSlice::new(bytemuck::cast_slice_mut(buf));
    // SAFETY: this is the only view created from the exclusive borrowed buffer.
    // The full-block view is dropped before the synchronous call returns.
    let mut view = unsafe { ArrayBytesFixedDisjointView::new(bytes, 2, dims, local)? };
    a.retrieve_array_subset_into(&source, ArrayBytesDecodeIntoTarget::Fixed(&mut view))?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let root = Path::new(&args[0]);
    let zarr = args[1] == "zarr";
    let buffered = env::var("CP_BUFFERED").ok();
    let compression = if args[2] == "deflate" {
        Compression::Deflate(Default::default())
    } else {
        Compression::Uncompressed
    };
    let [d, h, w, bz, by, bx, trials]: [u64; 7] = args[3..]
        .iter()
        .map(|s| s.parse().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let dims = [1, 1, bz, by, bx];
    let mut expected = fs::read(root.join("block.bin"))?;
    let mut buf = vec![0u16; expected.len() / 2];
    bytemuck::cast_slice_mut(&mut buf).copy_from_slice(&expected);
    assert_eq!(expected.len() as u64, 2 * bz * by * bx);
    for op in ["read", "write", "copy", "verify"] {
        for trial in 0..if op == "verify" { 1 } else { trials } {
            let start = Instant::now();
            let src = root.join("src");
            let dst = root.join(format!("{op}{trial}"));
            let input = (zarr && op != "write").then(|| open(&src)).transpose()?;
            let output = (zarr && matches!(op, "write" | "copy"))
                .then(|| open(&dst))
                .transpose()?;
            let mut i = 0u64;
            for z in 0..d / bz {
                for y in 0..h / by {
                    for x in 0..w / bx {
                        let coord = [0, 0, z, y, x];
                        i += 1;
                        if op == "write" {
                            bytemuck::cast_slice_mut(&mut buf)[..8]
                                .copy_from_slice(&i.to_le_bytes());
                        } else if let Some(a) = &input {
                            read(a, &coord, &dims, &mut buf)?;
                        } else {
                            let mut page = Decoder::new(BufReader::new(File::open(
                                src.join(format!("{z}.tif")),
                            )?))?;
                            assert_eq!(page.dimensions()?, (w as u32, h as u32));
                            page.read_image_bytes(bytemuck::cast_slice_mut(&mut buf))?;
                        }
                        if let Some(a) = &output {
                            if let Some(mode) = &buffered {
                                // Test only. The harness creates fresh complete chunks,
                                // with a nonzero marker, no sharding or storage transformers.
                                let encoded = a.codecs().encode(
                                    ArrayBytes::new_flen(bytemuck::cast_slice::<u16, u8>(&buf)),
                                    &a.chunk_shape(&coord)?,
                                    a.data_type(),
                                    a.fill_value(),
                                    &CodecOptions::default(),
                                )?;
                                let file = dst.join(a.chunk_key(&coord).as_str());
                                fs::create_dir_all(file.parent().unwrap())?;
                                let mut output = File::create(file)?;
                                output.write_all(&encoded)?;
                                if mode == "synced" {
                                    output.sync_all()?;
                                }
                            } else {
                                a.store_chunk(&coord, buf.as_slice())?;
                            }
                        } else if matches!(op, "write" | "copy") {
                            let mut file =
                                BufWriter::new(File::create(dst.join(format!("{z}.tif")))?);
                            let mut encoder =
                                TiffEncoder::new(&mut file)?.with_compression(compression);
                            let mut page = encoder.new_image::<Gray16>(w as u32, h as u32)?;
                            page.rows_per_strip(h as u32)?;
                            // In tiff 0.11.3 write_data installs the configured compressor.
                            // Calling write_strip directly can tag raw bytes as Deflate.
                            page.write_data(&buf)?;
                            file.flush()?;
                        }
                        if op == "verify" {
                            expected[..8].copy_from_slice(&i.to_le_bytes());
                            assert!(expected == bytemuck::cast_slice::<u16, u8>(&buf));
                        }
                    }
                }
            }
            drop((input, output));
            let elapsed = start.elapsed().as_nanos();
            expected[..8].copy_from_slice(&i.to_le_bytes());
            assert!(expected == bytemuck::cast_slice::<u16, u8>(&buf));
            if op != "verify" {
                println!("{op} {trial} {elapsed} -1");
            }
        }
    }
    Ok(())
}
