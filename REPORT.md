# Blood vs. Rust vs. Python on Real CPU AI/NLP Workloads (Fairness-First Benchmark)

> **Date:** 2026-12-29  
> **Hardware:** Intel Core i5-12450H (4 P-cores + 4 E-cores / 12 threads, 12 MB L3, 15.7 GB RAM)  
> **OS / Environment:** All languages executed inside the **same WSL2 Ubuntu 24.04** instance on ext4. Single-threaded runs pinned to verified P-core (`taskset -c 0`; CPU 0 verified fastest at `0.1076s` vs `0.1455s` on slower cores). `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` enforced on 1-thread NumPy runs; 2-second thermal cooldown between every run.  
> **Toolchains (Pinned):** `blood 0.0.26 (#9278c48e)` + `clang 18.1.3` / `lld 18.1.3`, `rustc 1.101.0` (`cargo 1.101.0`), `Python 3.12.3`, `numpy 2.6.0`, `tokenizers 1.0.1`, `hypothesis 6.179.0`.

---

## Executive Summary (Bottom Line)

**Is `anomalyco/blood` (Dec 2026 pre-alpha) just hype?** **No — its compiler engineering is real, with clear trade-offs:**

1. **Runtime Speed vs. Rust (`x86-64-v3` matched ISA, 1-thread, bit-for-bit identical outputs):**
   - **Task 1 (Hybrid Search — BM25 + 384d Float32 Cosine + RRF Top-10):** Blood landed within **1.21×** of Rust on L3-resident 5k docs (`1.537 ms` vs `1.274 ms`) and **1.08×** on DRAM-bound 50k docs (`16.621 ms` vs `15.369 ms`), while running **3.0×–4.4× faster than `Python + NumPy (1-thread)`** (where Python BM25 loops dominate the dense BLAS matmul) and **~58×–59× faster than Pure Python**.
   - **Task 2 (Byte-Level BPE Tokenizer — 500 KB Train × 500 Merges + 1 MB Multilingual UTF-8 Encode/Decode):** Blood matched Rust within **1.05× on training** (`155.5 ms` vs `147.7 ms`), **1.16× on encode** (`3.05 MB/s` vs `3.53 MB/s`), and **1.20× on decode** (`867.4 MB/s` vs `1043.9 MB/s`), using **6.8× less peak RAM than Pure Python** (`33.0 MB` vs `225.9 MB`).
2. **Production Reality Check (No Strawmen):**
   - On BPE encoding, HuggingFace `tokenizers 1.0.1` (Rust FFI with specialized trie/priority-queue engine) hit **`74.70 MB/s`** — **24.5× faster** than our zero-dep Track A algorithm in either Blood or Rust. However, its Python Unicode/ByteLevel decode layer dropped to `29.6 MB/s` vs `867–1,044 MB/s` in native Blood/Rust.
3. **Where Blood Genuinely Shines Today:**
   - **Incremental type/ownership check (`blood check`):** `16.6–17.3 ms` median vs `cargo check` `52.1–54.4 ms` (**3.14× faster**).
   - **Native binary size:** `230–272 KB` vs Rust `505–540 KB` (**1.9×–2.3× smaller**).
   - **Pure WASM (`--opt z --target wasm32-unknown-unknown`):** Full linked-list + max-heap BPE trainer compiled to **`31.3 KB` raw / `13.2 KB` gzipped** — cleanly enforced by Blood's effect system (functions using `std.sys.Host` fail link on bare `wasm32`, while pure functions compile directly).
   - **AI-Agent Ergonomics (Qualitative Observation):** Across ~900 lines of non-trivial Blood written from scratch (inverted index, binary max-heap, doubly-linked list, float32 decoding, BPE), Blood's checker caught literally **2 one-line issues total** (`.set` → `.insert`, unhandled `Vec.pop()` failure effect) with zero lifetime annotation battles.
4. **Honest Pre-Alpha Limits (Why You Shouldn't Put It in Production Yet):**
   - Ownership checker, crypto, and TLS are explicitly pre-alpha/unaudited; requires `clang 16+` + `lld` on Linux/WSL; cold `--release --opt 3 --lto thin` builds (`~12s`) were slower than Rust (`~3.6–4.6s`), though incremental rebuilds via `.blood/store` dropped to **`69 ms`**.

---

## 1. Fairness & Parity Controls

- **Track A (Zero-Dep, Same Algorithm, 1-Thread, Matched `x86-64-v3` ISA):** Blood (`--release --opt 3 --lto thin`) vs Rust (`RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release`, FNV-1a hasher to eliminate `SipHash` tax) vs Pure Python 3.12 (reference baseline, not headline).
- **Track B (Production Reality):** Honestly labeled **Python + C/Rust FFI** (`NumPy` OpenBLAS, HuggingFace `tokenizers 1.0.1`) and Rust (`-C target-cpu=native`).
- **Bit-for-Bit Parity Gate:** Every single run (`12/12` in Task 1, `6/6` in Task 2) verified identical checksums and outputs before timing counted.
- **DCE Guard & Memory:** Observable XOR-checksum / `black_box` sink on every iteration; `/proc/self/status` `VmRSS` (post-load & post-query) and `VmHWM` (peak) recorded separately.
- **Data Provenance:** Shared deterministic inputs on disk (`results/manifest.sha256.json`), I/O load timed separately from query/compute loops.

---

## 2. Task 1 — Hybrid Search Engine (BM25 + 384d Float32 Cosine + RRF Top-10)

Workload: `5` warm-up + `100` timed queries on realistic Turkish/English UTF-8 corpora + unit-normalized 384-dim `float32` embeddings.

### 2.1 L3-Resident Tier (`5,000` docs, `7.68 MB` vectors — `checksum = 9000169`, 6/6 `PASS`)

| Track / Implementation | Threads | Load+Index (ms) | Median (ms) | p95 (ms) | p99 (ms) | Post-Query RSS (MB) | Peak HWM (MB) | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Rust (`x86-64-v3`, Track A)** | 1 (P-core) | 27.8 | **1.274** | 1.759 | 1.825 | 12.4 | 19.4 | PASS |
| **Rust (`native`, Track B)** | 1 (P-core) | 26.0 | 1.524 | 2.160 | 2.340 | 12.4 | 19.4 | PASS |
| **Blood (`release`, Track A)** | 1 (P-core) | 32.2 | **1.537** | 2.211 | 2.410 | 19.0 | 19.0 | PASS |
| **Python + NumPy FFI (1t)** | 1 (P-core) | 264.2 | 4.546 | 6.702 | 7.648 | 45.4 | 45.4 | PASS |
| **Python + NumPy FFI (all)** | all | 180.1 | 6.690 | 9.761 | 11.425 | 69.8 | 69.8 | PASS |
| *Pure Python (ref footnote)* | 1 (P-core) | 76.8 | 88.651 | 97.422 | 100.380 | 31.3 | 45.7 | PASS |

### 2.2 DRAM-Bound Tier (`50,000` docs, `76.80 MB` vectors — `checksum = 14461644`, 6/6 `PASS`)

| Track / Implementation | Threads | Load+Index (ms) | Median (ms) | p95 (ms) | p99 (ms) | Post-Query RSS (MB) | Peak HWM (MB) | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Rust (`native`, Track B)** | 1 (P-core) | 180.8 | **14.457** | 18.877 | 22.025 | 98.5 | 169.8 | PASS |
| **Rust (`x86-64-v3`, Track A)** | 1 (P-core) | 229.7 | **15.369** | 20.311 | 21.841 | 98.5 | 169.8 | PASS |
| **Blood (`release`, Track A)** | 1 (P-core) | 321.9 | **16.621** | 26.963 | 30.251 | 28.1 | 174.5 | PASS |
| **Python + NumPy FFI (1t)** | 1 (P-core) | 701.8 | 72.467 | 93.416 | 106.512 | 192.3 | 193.5 | PASS |
| **Python + NumPy FFI (all)** | all | 695.3 | 85.799 | 110.342 | 116.817 | 215.4 | 217.6 | PASS |
| *Pure Python (ref footnote)* | 1 (P-core) | 746.3 | 987.460 | 1052.872 | 1072.817 | 181.7 | 331.9 | PASS |

*Note:* On both `5k` and `50k`, `python-numpy-all` was slower than `python-numpy-1t` because OpenBLAS thread-pool synchronization overhead outweighed the 384d matrix-vector product, while Python's BM25 posting-list loop remained single-threaded.

---

## 3. Task 2 — Byte-Level BPE Tokenizer (Multilingual UTF-8: TR / EN / AR / Emoji)

Workload: Train `500` merges on `500 KB` multilingual corpus (array-backed doubly-linked list + binary max-heap + deterministic lexicographic tie-breaking), then encode & decode `999.8 KB` (`6,950` lines) × `10` timed runs (`3` runs for Pure Python ref).  
**Exact Parity:** All `6/6` runs produced identical `237,712` tokens, identical merge/encode checksums, and `decode_exact = true`.

| Track / Implementation | Threads | Train 500KB (ms) | Encode (MB/s) | Encode Med (ms) | Decode (MB/s) | Peak HWM (MB) | Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| **Rust (`x86-64-v3`, Track A)** | 1 (P-core) | **147.7** | **3.53** | 283.0 | **1043.9** | 25.1 | PASS |
| **Blood (`release`, Track A)** | 1 (P-core) | **155.5** | **3.05** | 327.8 | **867.4** | 33.0 | PASS |
| **Rust (`native`, Track B)** | 1 (P-core) | 187.2 | 3.27 | 306.2 | 1004.8 | 23.6 | PASS |
| *Pure Python (ref footnote)* | 1 (P-core) | 2875.2 | 0.14 | 7270.4 | 71.3 | 225.9 | PASS |
| **Python + HF `tokenizers` FFI (1t)** | 1 (P-core) | N/A | **74.70** | 13.4 | 29.6 | 62.7 | PASS |
| **Python + HF `tokenizers` FFI (all)** | all | N/A | 66.55 | 15.0 | 33.3 | 90.6 | PASS |

---

## 4. Tooling, Verification & WASM Measurements (Phase 4)

| Metric | Blood `0.0.26` | Rust `1.101.0` | Ratio / Note |
|---|---:|---:|---|
| **Incremental Check — Task 1 (median, 5 trials)** | **16.61 ms** | 52.14 ms | **3.14× faster** |
| **Incremental Check — Task 2 (median, 5 trials)** | **17.30 ms** | 54.35 ms | **3.14× faster** |
| **Cold Release Build — Task 1 (`--opt 3 --lto thin`)** | 12,232 ms | 4,660 ms (`v3`) | Rust 2.6× faster cold |
| **Incremental Release Build — Task 2 (`.blood/store`)** | **69 ms** | 3,484 ms (`v3`) | **50.5× faster** |
| **Native Release Binary Size — Task 1** | **230.2 KB** | 539.8 KB | **2.34× smaller** |
| **Native Release Binary Size — Task 2** | **271.7 KB** | 505.1 KB | **1.86× smaller** |
| **Pure BPE WASM (`--opt z`, `wasm32-unknown-unknown`)** | **31.3 KB raw / 13.2 KB gz** | — | Built in `3.62 s`; effect system cleanly separates pure vs `Host` I/O |
| **Round-Trip Verification** | `blood test` `PASS` (`497 ms`) | — | Python `hypothesis` (100 random UTF-8 cases): `PASS` (`1644.9 ms`) |

---

## 5. Known Limitations & Honest Caveats

1. **Pre-alpha status:** `anomalyco/blood 0.0.26` is explicitly pre-alpha (unaudited ownership checker, crypto, and TLS). This benchmark evaluates technical promise and compiler speed, not production readiness.
2. **Track A vs. Track B BPE gap:** Our Track A encode loop intentionally used the clean textbook merge-rank loop identically across Blood, Rust, and Python so language overhead was isolated; production tokenizers (`HF tokenizers`) use specialized priority-queue/Aho-Corasick/trie algorithms and remain 24× faster.
3. **WSL2 environment:** All runs shared the exact same WSL2 Ubuntu 24.04 kernel and ext4 filesystem for fairness, though bare-metal Linux may yield slightly lower tail (`p99`) jitter.

---

## 6. Reproducibility

All source code, data generator, benchmark runners, and raw JSON outputs are stored in `C:\Users\topda\Desktop\temp\blood-ai-bench\`:
- `scripts/generate_data.py` → `results/manifest.sha256.json`
- `results/task1_results.json` (12 runs, 100% parity `PASS`)
- `results/task2_results.json` (6 runs, 100% parity `PASS`)
- `results/phase4_tooling.json`
