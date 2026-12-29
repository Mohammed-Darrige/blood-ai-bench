# blood-ai-bench

Fair, parity-verified benchmark of **Blood 0.0.26** (`anomalyco/blood`, pre-alpha) against **Rust 1.101.0** and **Python 3.12** on two CPU-bound AI/NLP workloads:

1. **Hybrid search engine:** BM25 + 384-dim `float32` cosine similarity + Reciprocal Rank Fusion (top-10) on L3-resident (`5,000` docs) and DRAM-bound (`50,000` docs) datasets.
2. **Byte-level BPE tokenizer:** training (`500 KB`, `500` merges) and encoding/decoding (`1 MB x 10` runs) on multilingual UTF-8 text (Turkish, English, Arabic, emoji).

Every run (`18/18` across both tasks) passed an exact bit-for-bit output parity check before timing was recorded.

![Task 1 Hybrid Search Latency](assets/task1_hybrid_search.png)

![Task 2 BPE and Tooling](assets/task2_bpe_and_tooling.png)

## Summary of findings

Blood is not empty hype, but it is not ready for production either.

- **Runtime speed sits close to Rust.** With matched `x86-64-v3` target ISA, identical algorithms, and FNV-1a hashing (removing Rust's default SipHash cost), Blood ran within **1.08x to 1.21x** of Rust on hybrid search (`16.62 ms` vs `15.37 ms` at 50k docs) and within **1.05x to 1.20x** on BPE training, encoding, and decoding.
- **Hybrid Python loops lose to native code.** In Task 1, `Python + NumPy` (1-thread) took `72.47 ms` at 50k docs (4.4x slower than Blood) because Python's BM25 posting-list loops dominated the fast OpenBLAS dot product. Running NumPy across all cores was slower (`85.80 ms`) due to thread-pool overhead.
- **Specialized libraries still win.** In Task 2, HuggingFace `tokenizers 1.0.1` (Rust FFI with a specialized BPE engine) encoded at `74.70 MB/s`, 24.5x faster than our zero-dependency Track A implementations in either Blood (`3.05 MB/s`) or Rust (`3.53 MB/s`). On decoding, native Blood (`867 MB/s`) and Rust (`1,044 MB/s`) outpaced HF's Python decode path (`29.6 MB/s`).
- **Compiler feedback and binary size stand out.** Incremental `blood check` took `16.6–17.3 ms` median vs `52.1–54.4 ms` for `cargo check` (3.1x faster). Native binaries were roughly half Rust's size (`230–272 KB` vs `505–540 KB`), and a pure Blood BPE entry compiled to `31.3 KB` raw / `13.2 KB` gzipped WASM.
- **Pre-alpha caveats remain.** Cold release builds (`--opt 3 --lto thin`) took `12.2 s` in Blood vs `4.7 s` in Rust (though Blood's store-backed incremental rebuild dropped to `69 ms`). Blood's ownership checker, crypto, and TLS are explicitly unaudited pre-alpha.

## Fairness controls

Most language benchmarks leak bias through mismatched hashers, compiler flags, or Python strawmen. This repo enforces six controls:

1. **Same OS and pinned P-core:** All runs executed inside the same WSL2 Ubuntu 24.04 ext4 environment on an Intel i5-12450H (4 P-cores + 4 E-cores, 15.7 GB RAM). Single-threaded runs pinned to verified P-core `cpu 0` (`taskset -c 0`); NumPy pinned via `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`. Multi-core runs are listed separately.
2. **Matched ISA in Track A:** Blood targets `x86-64-v3` by default, so Track A Rust builds use `RUSTFLAGS="-C target-cpu=x86-64-v3"` alongside a separate `target-cpu=native` Track B build.
3. **No SipHash or algorithm leakage:** Track A uses identical data structures and 64-bit FNV-1a hashing across languages.
4. **Honest Python baselines:** Pure Python stdlib is kept as a reference footnote, not a headline. Track B compares against real idiomatic Python FFI (`NumPy 2.6.0` and HuggingFace `tokenizers 1.0.1`).
5. **No dead-code elimination:** Every timed iteration feeds an observable checksum (`black_box` / XOR sink) and logs `VmRSS` and peak `VmHWM` from `/proc/self/status`.
6. **Thermal cooldown:** A 2-second pause separates every benchmark run.

## Results

### Task 1: hybrid search (`5,000` L3-resident vs `50,000` DRAM-bound)

100 timed queries after 5 warm-up queries. Exact checksum parity: `9000169` (5k, 6/6 PASS) and `14461644` (50k, 6/6 PASS).

| Implementation | Threads | 5k Med (ms) | 5k p95 (ms) | 50k Med (ms) | 50k p95 (ms) | 50k Peak HWM (MB) |
|---|---:|---:|---:|---:|---:|---:|
| Rust (`x86-64-v3`, Track A) | 1 | **1.274** | 1.759 | 15.369 | 20.311 | 169.8 |
| Rust (`native`, Track B) | 1 | 1.524 | 2.160 | **14.457** | 18.877 | 169.8 |
| Blood `0.0.26` (Track A) | 1 | 1.537 | 2.211 | 16.621 | 26.963 | 174.5 |
| Python + NumPy FFI | 1 | 4.546 | 6.702 | 72.467 | 93.416 | 193.5 |
| Python + NumPy FFI | all | 6.690 | 9.761 | 85.799 | 110.342 | 217.6 |
| Pure Python (ref) | 1 | 88.651 | 97.422 | 987.460 | 1052.872 | 331.9 |

### Task 2: byte-level BPE tokenizer

Train `500` merges on `500 KB` UTF-8 text; encode/decode `999.8 KB` (`6,950` lines) x `10` timed runs (`3` for Pure Python). Exact parity: `237,712` tokens and lossless UTF-8 round-trip across all `6/6` runs.

| Implementation | Train (ms) | Encode (MB/s) | Decode (MB/s) | Peak HWM (MB) | Parity |
|---|---:|---:|---:|---:|---|
| Rust (`x86-64-v3`, Track A) | **147.7** | **3.53** | **1043.9** | 25.1 | PASS |
| Blood `0.0.26` (Track A) | 155.5 | 3.05 | 867.4 | 33.0 | PASS |
| Rust (`native`, Track B) | 187.2 | 3.27 | 1004.8 | 23.6 | PASS |
| Pure Python (ref) | 2875.2 | 0.14 | 71.3 | 225.9 | PASS |
| Python + HF `tokenizers` (1t, FFI) | N/A | **74.70** | 29.6 | 62.7 | PASS |
| Python + HF `tokenizers` (all, FFI) | N/A | 66.55 | 33.3 | 90.6 | PASS |

### Tooling, verification, and WASM

| Metric | Blood `0.0.26` | Rust `1.101.0` | Notes |
|---|---:|---:|---|
| Incremental check — Task 1 (median, 5 edits) | **16.61 ms** | 52.14 ms | 3.14x faster |
| Incremental check — Task 2 (median, 5 edits) | **17.30 ms** | 54.35 ms | 3.14x faster |
| Cold release build — Task 1 (`--opt 3 --lto thin`) | 12,232 ms | **4,660 ms** | Rust 2.6x faster cold |
| Incremental release build — Task 2 | **69 ms** | 3,484 ms | `.blood/store` cache |
| Native release binary — Task 1 / Task 2 | **230 KB / 272 KB** | 540 KB / 505 KB | ~2x smaller |
| Pure BPE WASM (`--opt z`, `wasm32-unknown-unknown`) | **31.3 KB raw / 13.2 KB gz** | — | Effect system isolates pure entry from `Host` I/O |
| Round-trip tests | `blood test` PASS (`497 ms`) | — | Python `hypothesis` (100 UTF-8 cases): PASS (`1,645 ms`) |

## Known limitations

- **Pre-alpha status:** `anomalyco/blood 0.0.26` is experimental. Its maintainers explicitly warn that the ownership checker, crypto, and TLS layers are unaudited and not ready for production.
- **Track A BPE algorithm:** Track A uses a clean, identical textbook BPE loop to isolate language overhead; production tokenizers use specialized trie/priority-queue algorithms.
- **WSL2 jitter:** All runs shared the same WSL2 Ubuntu 24.04 kernel for fairness, though bare-metal Linux may exhibit tighter `p99` tails.

## Reproduce

Requirements on Linux or WSL2 Ubuntu: `blood 0.0.26`, `clang 16+` + `lld`, `rustc`/`cargo`, and Python 3.12 with `numpy`, `tokenizers`, `hypothesis`, and `matplotlib`.

```bash
# 1. Generate deterministic shared datasets (with SHA-256 manifest)
python3 scripts/generate_data.py

# 2. Build & run Task 1 (Hybrid Search)
bash scripts/build_task1.sh
bash scripts/build_task1_blood.sh
python3 scripts/run_task1_bench.py

# 3. Build & run Task 2 (BPE Tokenizer)
bash scripts/build_task2.sh
python3 scripts/run_task2_bench.py

# 4. Run tooling, check latency, Hypothesis, and pure WASM checks
bash scripts/run_phase4_tooling.sh
bash scripts/run_phase4_wasm_test.sh

# 5. Regenerate charts from JSON outputs
python3 scripts/generate_charts.py
```

Raw JSON measurements and dataset hashes live under [`results/`](results/). Full technical report: [`REPORT.md`](REPORT.md).
