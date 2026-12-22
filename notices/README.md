# Third-party dependency records

The [inventory](dependencies.tsv) maps each Cargo package and version to
the [numbered texts](licenses.txt). The included components are the Rust
numerical workspace with FFT, portable TIFF, TIFF with libdeflate, local
Zarr and HDF5. The 161 distinct dependencies include development tools,
build scripts and packages shared across workspaces. This is a conservative
union of four target graphs for macOS arm64 and x64, Windows x64 MSVC and
Linux x64 GNU. It includes windows-link for Windows. These are resolved
dependencies, independent of which hosts ran tests. It does not assert that every
listed crate is linked into a particular binary.

Read this together with [project notices](../THIRD_PARTY_NOTICES.md) and
the [MPL](../LICENSE). Code and data credited directly by the project,
such as the morphology parameters, are outside Cargo's dependency graph.
The Python and .NET test environments and consumer programs are not bundled.

## Reproduce

From the repository root, use Python 3.11 or newer and Cargo with the
[specified TIFF checkout](../tiff/README.md#source-and-build). Checkouts
and downloaded crates are read-only inputs. With the dependencies cached,
set `CARGO_NET_OFFLINE=true` to avoid network access.

```sh
python3 -B tools/notices.py --check
```

For a reviewed dependency update run without `--check` and inspect the
diff. The generator groups identical texts, normalizes whitespace at
line ends and reports license expressions from the exact manifests.
Where MIT is an available option the inventory generally includes its
text. LERC 0.5.2 declares MIT OR Apache-2.0 in all three manifests
but omits standalone license files. We include the standard Apache-2.0
text for those crates. Moka includes its Apache-only exceptions and
NOTICE. Additional entries cover Unicode data, ported implementations,
native codecs and their nested notices. Recheck changes to features,
bundled sources, toolchains and linked libraries for each actual release
artifact. No package has been approved for publication.

## Sources outside the crate archives

* The TIFF path dependencies use the license from the
  [pinned fork](https://github.com/sporring/geotiff-rust/tree/39e1615f2f94d68b27ccc6f69615943907a38ee5).
* `upstream/plugin.txt` is the [zarrs workspace MIT text](https://github.com/zarrs/zarrs/blob/6aa24c4e87ed7ab8135fed64181aad8e7b9ea5ca/LICENCE-MIT)
  at the commit recorded in zarrs_plugin 0.4.2.
* [blosc-src 0.3.9](https://github.com/mulimoen/rust-blosc-src/tree/4fff5ad639c7467ecf09d7ae6237295aadb49229)
  declares BSD-3-Clause and provides no separate Rust license file.
  `upstream/blosc-src.txt` identifies the listed author and reproduces
  the [standard terms](https://spdx.org/licenses/BSD-3-Clause.html).
  No copyright year or holder has been inferred. Recheck the Rust
  wrapper attribution before binary distribution.
* That revision pins [C-Blosc](https://github.com/Blosc/c-blosc/tree/34c47e36ac3edcb1954d0eab9c38d7efd8816e7c).
  `upstream/blosc-pin.txt` is its LICENSE.txt. BITSHUFFLE.txt, FASTLZ.txt
  and ZLIB-NG.txt come from its [LICENSES directory](https://github.com/Blosc/c-blosc/tree/34c47e36ac3edcb1954d0eab9c38d7efd8816e7c/LICENSES).
  The vendored C headers reference these files, which the crate omits.
