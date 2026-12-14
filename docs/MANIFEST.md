# Documentation Manifest

| Technology | Version (installed / project) | Official source URL (version-specific) | Format | Date downloaded | Local path | Size |
|---|---|---|---|---|---|---|
| Rust | 1.100.0 / 1.100.0 | https://doc.rust-lang.org/1.100.0/ | Official archive (rustup component) | 2026-12-14 | docs/rust-1.100.0/ | 1654 KiB (12 pages copied from the 918M component at ~/.rustup/toolchains/1.100.0-aarch64-unknown-linux-gnu/share/doc/rust/html/) |
| candle (candle-core/candle-nn) | not a toolchain component / 0.11.1 | https://docs.rs/candle-core/0.11.1/candle_core/ and https://docs.rs/candle-nn/0.11.1/candle_nn/ | Individual pages | 2026-12-14 | docs/candle-0.11.1/ | 1681 KiB (20 pages) |

Notes:

- Rust version determined by `rustc --version` → `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `cargo 1.100.0`. The offline doc archive URL `https://static.rust-lang.org/dist/1.100.0/rust-docs-1.100.0-x86_64-unknown-linux-gnu.tar.xz` returned 404 for this toolchain; the equivalent official component was installed with `rustup component add rust-docs` instead (highest-preference format available). Copied pages: `std::{collections::{HashMap,BinaryHeap,BTreeMap}, path::{Path,PathBuf}, fs::{File,read,write,create_dir_all}, io::Cursor}`, std index, book title page. Full docs remain at the toolchain path above.
- candle version is the latest stable resolved by `cargo search` on 2026-12-14 (`candle-core = "0.11.1"`, `candle-nn = "0.11.1"`); the workspace pins `=0.11.1` (Cargo.lock). Downloaded pages cover `candle_core::{Tensor, Var, TensorId, DType, Device, Error, Module, ModuleT}` and `candle_nn::{Linear, Embedding, AdamW, Optimizer, VarBuilder, VarMap, Dropout, RmsNorm, LayerNorm, loss::cross_entropy}` plus crate indexes. Verified: every file non-empty with a `<title>` matching the expected item.
- Additional crates (fancy-regex, clap, serde, rand, ureq, safetensors, …) get manifest entries when their task starts, before code that uses them.
