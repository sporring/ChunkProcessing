use chunkprocessing_tiff::*;
use std::path::PathBuf;
fn path(s: &str) -> PathBuf {
    std::env::temp_dir().join(format!("cp-粒-{}-{s}.tif", std::process::id()))
}
fn image() -> (Layout, Vec<u8>) {
    let pixels = include_str!("../../tests/fixtures/tiff-u16.txt")
        .split_whitespace()
        .flat_map(|x| x.parse::<u16>().unwrap().to_ne_bytes())
        .collect();
    (
        Layout {
            width: 5,
            height: 3,
            bits: 16,
            format: 1,
            channels: 1,
        },
        pixels,
    )
}
#[test]
fn roundtrip() {
    let p = path("round");
    let (layout, src) = image();
    for variant in [0, 1, 2] {
        for byteorder in [1, 2] {
            for compression in [1, 8, 5] {
                let mut w = Writer::create(
                    &p,
                    Options {
                        variant,
                        byteorder,
                        compression,
                        rows: 2,
                        ..Default::default()
                    },
                )
                .unwrap();
                w.write_page(layout, &src, "z=0").unwrap();
                w.write_page(layout, &[0; 30], "").unwrap();
                let file = w.finish().unwrap();
                assert_eq!(file.big, u64::from(variant == 2));
                assert_eq!(file.bytes, p.metadata().unwrap().len());
                assert!(Writer::create(&p, Options::default()).is_err());
                let r = Reader::open(&p, Limits::default()).unwrap();
                assert_eq!(r.page_count(), 2);
                let info = r.page_info(0).unwrap();
                assert_eq!(
                    (info.layout, info.rows, info.byteorder, info.compression),
                    (layout, 2, byteorder, compression)
                );
                assert_eq!(r.description(0).unwrap(), Some("z=0"));
                let mut dst = [77; 42];
                assert!(r.read_page_into(2, layout, &mut dst[3..33]).is_err());
                assert!(r.read_page_into(0, layout, &mut dst).is_err());
                assert!(r
                    .read_page_into(
                        0,
                        Layout {
                            format: 2,
                            ..layout
                        },
                        &mut dst[3..33]
                    )
                    .is_err());
                assert_eq!(dst, [77; 42]);
                for i in [1, 0] {
                    r.read_page_into(i, layout, &mut dst[3..33]).unwrap();
                    assert_eq!(&dst[3..33], if i == 0 { src.as_slice() } else { &[0; 30] });
                }
                assert!(dst[..3].iter().chain(&dst[33..]).all(|x| *x == 77));
                drop(r);
                std::fs::remove_file(&p).unwrap();
            }
        }
    }
}
#[test]
fn incomplete() {
    let p = path("abort");
    let (layout, src) = image();
    assert!(Reader::open(&p, Limits::default()).is_err());
    assert!(Writer::create(&p, Options::default())
        .unwrap()
        .finish()
        .is_err());
    let mut w = Writer::create(&p, Options::default()).unwrap();
    w.write_page(layout, &src, "").unwrap();
    assert!(w.write_page(layout, &src[..28], "").is_err());
    assert!(w.finish().is_err());
    assert!(!p.exists());
    let mut w = Writer::create(&p, Options::default()).unwrap();
    w.write_page(layout, &src, "").unwrap();
    std::fs::write(&p, b"race").unwrap();
    assert!(w.finish().is_err());
    assert_eq!(std::fs::read(&p).unwrap(), b"race");
    std::fs::remove_file(p).unwrap();
}

#[test]
#[ignore = "requires a sparse filesystem"]
fn large_file_finalization() {
    let root = path("sparse");
    std::fs::create_dir(&root).unwrap();
    let p = root.join("out.tif");
    let (layout, src) = image();
    for variant in [1, 0] {
        let mut w = Writer::create(
            &p,
            Options {
                variant,
                ..Default::default()
            },
        )
        .unwrap();
        w.write_page(layout, &src, "").unwrap();
        // Test-only sparse hole before the next strip and the IFDs.
        let stage = root.read_dir().unwrap().next().unwrap().unwrap().path();
        std::fs::OpenOptions::new()
            .write(true)
            .open(stage)
            .unwrap()
            .set_len((1 << 32) + 4096)
            .unwrap();
        // Classic already rejects a second strip beyond u32. Test the IFD overflow separately.
        if variant == 1 {
            assert_eq!(w.finish().unwrap_err().0, 3);
            assert!(!p.exists());
        } else {
            w.write_page(layout, &src, "").unwrap();
            let info = w.finish().unwrap();
            assert_eq!(info.big, 1);
            let r = Reader::open(&p, Limits::default()).unwrap();
            let mut out = [0u8; 30];
            for j in [0, 1] {
                r.read_page_into(j, layout, &mut out).unwrap();
                assert_eq!(&out[..], src);
            }
            drop(r);
            std::fs::remove_file(&p).unwrap();
        }
    }
    std::fs::remove_dir(root).unwrap();
}

#[test]
fn direct_is_visible_exclusive_and_matches_staged() {
    let dir = path("direct");
    std::fs::create_dir(&dir).unwrap();
    let p = dir.join("direct.tif");
    let staged = dir.join("staged.tif");
    let (layout, src) = image();
    for (variant, compression) in [(0, 1), (2, 8), (1, 5)] {
        let options = Options {
            variant,
            compression,
            rows: 2,
            ..Options::default()
        };
        let mut direct = Writer::create_direct(&p, options).unwrap();
        assert!(p.is_file());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        assert!(matches!(
            Writer::create_direct(&p, options),
            Err(Error(5, _))
        ));
        let mut buffered = Writer::create(&staged, options).unwrap();
        for w in [&mut direct, &mut buffered] {
            w.write_page(layout, &src, "first").unwrap();
            w.write_page(layout, &[0; 30], "second").unwrap();
        }
        assert!(!staged.exists());
        let a = direct.finish().unwrap();
        let b = buffered.finish().unwrap();
        assert_eq!((a.pages, a.bytes, a.big), (2, b.bytes, b.big));
        assert!(matches!(
            Writer::create_direct(&p, options),
            Err(Error(5, _))
        ));
        assert_eq!(std::fs::read(&p).unwrap(), std::fs::read(&staged).unwrap());
        std::fs::remove_file(&p).unwrap();
        std::fs::remove_file(&staged).unwrap();
    }
    std::fs::remove_dir(dir).unwrap();
}

#[test]
fn direct_leaves_cleanup_to_host() {
    let p = path("incomplete-direct");
    let (layout, src) = image();
    assert!(Writer::create_direct(
        &p,
        Options {
            compression: 999,
            ..Options::default()
        }
    )
    .is_err());
    assert!(!p.exists());
    for mode in 0..4 {
        let mut w = Writer::create_direct(&p, Options::default()).unwrap();
        if mode != 0 {
            w.write_page(layout, &src, "").unwrap();
        }
        match mode {
            0 => assert!(w.finish().is_err()),
            1 => w.abort().unwrap(),
            2 => drop(w),
            _ => {
                assert!(w.write_page(layout, &src[..28], "").is_err());
                assert!(w.finish().is_err());
            }
        }
        assert!(p.exists());
        std::fs::remove_file(&p).unwrap();
    }
}
