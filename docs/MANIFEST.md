# Documentation Manifest

| Technology | Version (installed / project) | Official source URL (version-specific) | Format | Date downloaded | Local path | Size |
|---|---|---|---|---|---|---|
| Rust | 1.100.0 / 1.100.0 | https://doc.rust-lang.org/1.100.0/ | Official archive (rustup component) | 2026-12-14 | docs/rust-1.100.0/ | 1654 KiB (12 pages copied from the 918M component at ~/.rustup/toolchains/1.100.0-aarch64-unknown-linux-gnu/share/doc/rust/html/) |
| candle (candle-core/candle-nn) | not a toolchain component / 0.11.1 | https://docs.rs/candle-core/0.11.1/candle_core/ and https://docs.rs/candle-nn/0.11.1/candle_nn/ | Individual pages | 2026-12-14 | docs/candle-0.11.1/ | 1681 KiB (20 pages) |
| serde_json | (crate) / 1.0.157 | https://docs.rs/serde_json/1.0.157/serde_json/ | Individual pages | 2026-12-14 | docs/serde_json-1.0.157/ | ~136 KiB (4 pages) |
| fancy-regex | (crate) / 0.21.0 | https://docs.rs/fancy-regex/0.21.0/fancy_regex/ | Individual pages | 2026-12-14 | docs/fancy-regex-0.21.0/ | ~186 KiB (2 pages) |
| serde | (crate) / 1.0.230 | https://docs.rs/serde/1.0.230/serde/ | Individual pages | 2026-12-14 | docs/serde-1.0.230/ | ~19 KiB (1 page) |
| rand | (crate) / 0.10.5 | https://docs.rs/rand/0.10.5/rand/ | Individual pages | 2026-12-14 | docs/rand-0.10.5/ | ~239 KiB (6 pages: index, Rng, RngExt, SeedableRng, StdRng, random) |
| candle (safetensors API) | (crate dep of candle-core) / via candle-core 0.11.1 | candle_core::safetensors module (see candle docs) | (via candle-core source) | 2026-12-14 | docs/candle-0.11.1/ | covered by candle-core entry above |
| sha2 | (crate) / 0.11.3 | https://docs.rs/sha2/0.11.3/sha2/ | Individual pages | 2026-12-14 | docs/sha2-0.11.3/ | ~142 KiB (2 pages) |
| blake2 | (crate) / 0.11.0 | https://docs.rs/blake2/0.11.0/blake2/ | Individual pages | 2026-12-14 | docs/blake2-0.11.0/ | ~18 KiB (1 page) |
| clap | (crate) / 4.6.10 | https://docs.rs/clap/4.6.10/clap/ | Individual pages | 2026-12-14 | docs/clap-4.6.10/ | ~28 KiB (1 page) |
| ureq | (crate) / 3.6.0 | https://docs.rs/ureq/3.6.0/ureq/ | Individual pages | 2026-12-14 | docs/ureq-3.6.0/ | ~50 KiB (1 page) |
| Python | 3.12.3 (installed, `python3 --version`) / >=3.10 (pyproject) | https://docs.python.org/3.12/library/dataclasses.html | Individual pages | 2026-12-15 | docs/python-3.12/library-dataclasses.html | 125 KiB (1 page; page itself is Python 3.12.16 docs — same 3.12 series, minor-version discrepancy recorded) |
| PyTorch | 2.15.0+cpu (installed, `.venv`) / >=2.0 optional extra | https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html and https://docs.pytorch.org/docs/2.15/notes/autograd.html | Individual pages | 2026-12-15 | docs/pytorch-2.15.0/ (nn-module.html, no-grad.html) | ~945 KiB (2 pages) |
| arXiv JEPA papers (research sources, not language docs) | n/a / n/a | https://arxiv.org/pdf/<id> per paper | Official PDF | 2026-12-15 | docs/jepa-papers/<id>.pdf (30 PDFs) | see research/jepa/SOURCES.tsv (per-file bytes + sha256_12) |
| MED — Multi-Encoder-Decoder Transformer (arXiv:2006.10414) | n/a / n/a | https://arxiv.org/pdf/2006.10414 | Official PDF | 2026-12-15 | docs/papers/2006.10414-multi-encoder-decoder.pdf | 1,224,530 bytes |

Notes:

- Rust version determined by `rustc --version` → `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `cargo 1.100.0`. The offline doc archive URL `https://static.rust-lang.org/dist/1.100.0/rust-docs-1.100.0-x86_64-unknown-linux-gnu.tar.xz` returned 404 for this toolchain; the equivalent official component was installed with `rustup component add rust-docs` instead (highest-preference format available). Copied pages: `std::{collections::{HashMap,BinaryHeap,BTreeMap}, path::{Path,PathBuf}, fs::{File,read,write,create_dir_all}, io::Cursor}`, std index, book title page. Full docs remain at the toolchain path above.
- candle version is the latest stable resolved by `cargo search` on 2026-12-14 (`candle-core = "0.11.1"`, `candle-nn = "0.11.1"`); the workspace pins `=0.11.1` (Cargo.lock). Downloaded pages cover `candle_core::{Tensor, Var, TensorId, DType, Device, Error, Module, ModuleT}` and `candle_nn::{Linear, Embedding, AdamW, Optimizer, VarBuilder, VarMap, Dropout, RmsNorm, LayerNorm, loss::cross_entropy}` plus crate indexes. Verified: every file non-empty with a `<title>` matching the expected item.
- Additional crates (fancy-regex, clap, serde, rand, ureq, safetensors, …) get manifest entries when their task starts, before code that uses them.
