#!/usr/bin/env python3
"""Task 1 Hybrid Search (BM25 + 384d Float32 Cosine + RRF Top-10) in Python.
Modes:
  - pure:  stdlib only (reference baseline)
  - numpy: idiomatic Python + NumPy BLAS (labeled Python+C/FFI)
"""
from __future__ import annotations

import argparse
import array
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

DIM = 384
K1 = 1.5
B = 0.75
RRF_K = 60.0
TOP_CANDIDATES = 100
TOP_K = 10
WARMUP = 5


def read_proc_mem_kb() -> tuple[int, int]:
    rss = 0
    hwm = 0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1])
                elif line.startswith("VmHWM:"):
                    hwm = int(line.split()[1])
    except OSError:
        pass
    return rss, hwm


def load_and_index(data_dir: Path, mode: str):
    t0 = time.perf_counter()
    docs_text = (data_dir / "docs.txt").read_text(encoding="utf-8").splitlines()
    n_docs = len(docs_text)

    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    doc_lens = [0] * n_docs
    total_len = 0

    for doc_id, line in enumerate(docs_text):
        terms = line.split(" ")
        dl = len(terms)
        doc_lens[doc_id] = dl
        total_len += dl
        tf_map: dict[str, int] = {}
        for t in terms:
            tf_map[t] = tf_map.get(t, 0) + 1
        for t, tf in tf_map.items():
            postings[t].append((doc_id, tf))

    avgdl = total_len / n_docs
    idf: dict[str, float] = {}
    for t, plist in postings.items():
        df = len(plist)
        idf[t] = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)

    queries = (data_dir / "queries.txt").read_text(encoding="utf-8").splitlines()

    if mode == "numpy":
        import numpy as np
        vecs = np.fromfile(data_dir / "vecs.f32", dtype="<f4").reshape(n_docs, DIM)
        qvecs = np.fromfile(data_dir / "qvecs.f32", dtype="<f4").reshape(len(queries), DIM)
    else:
        raw_v = (data_dir / "vecs.f32").read_bytes()
        flat_v = array.array("f")
        flat_v.frombytes(raw_v)
        vecs = [flat_v[i * DIM:(i + 1) * DIM] for i in range(n_docs)]

        raw_q = (data_dir / "qvecs.f32").read_bytes()
        flat_q = array.array("f")
        flat_q.frombytes(raw_q)
        qvecs = [flat_q[i * DIM:(i + 1) * DIM] for i in range(len(queries))]

    load_ms = (time.perf_counter() - t0) * 1000.0
    return n_docs, postings, idf, doc_lens, avgdl, vecs, queries, qvecs, load_ms


def bm25_top100(q_terms: list[str], postings, idf, doc_lens, avgdl) -> list[int]:
    seen = set()
    scores: dict[int, float] = {}
    for t in q_terms:
        if t in seen:
            continue
        seen.add(t)
        t_idf = idf.get(t)
        if t_idf is None:
            continue
        for doc_id, tf in postings[t]:
            dl = doc_lens[doc_id]
            denom = tf + K1 * (1.0 - B + B * (dl / avgdl))
            scores[doc_id] = scores.get(doc_id, 0.0) + t_idf * (tf * (K1 + 1.0)) / denom
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_CANDIDATES]
    return [doc_id for doc_id, _ in ranked]


def dense_top100_pure(vecs, qvec, n_docs: int) -> list[int]:
    scores = [sum(a * b for a, b in zip(vecs[i], qvec)) for i in range(n_docs)]
    ranked = sorted(range(n_docs), key=lambda i: (-scores[i], i))[:TOP_CANDIDATES]
    return ranked


def dense_top100_numpy(vecs, qvec) -> list[int]:
    import numpy as np
    scores = vecs @ qvec
    k = min(TOP_CANDIDATES, scores.shape[0])
    idx = np.argpartition(-scores, k - 1)[:k]
    # Exact deterministic tie-breaking on (-score, doc_id)
    pairs = [(float(scores[int(i)]), int(i)) for i in idx]
    pairs.sort(key=lambda x: (-x[0], x[1]))
    return [doc_id for _, doc_id in pairs]


def rrf_top10(bm25_ids: list[int], dense_ids: list[int]) -> list[int]:
    rrf: dict[int, float] = {}
    for rank, doc_id in enumerate(bm25_ids, start=1):
        rrf[doc_id] = rrf.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
    for rank, doc_id in enumerate(dense_ids, start=1):
        rrf[doc_id] = rrf.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
    ranked = sorted(rrf.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_K]
    return [doc_id for doc_id, _ in ranked]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--mode", choices=["pure", "numpy"], required=True)
    args = ap.parse_args()

    n_docs, postings, idf, doc_lens, avgdl, vecs, queries, qvecs, load_ms = load_and_index(args.data_dir, args.mode)
    rss_load, _ = read_proc_mem_kb()

    # Warmup
    for qi in range(WARMUP):
        q_terms = queries[qi].split(" ")
        b_top = bm25_top100(q_terms, postings, idf, doc_lens, avgdl)
        d_top = dense_top100_numpy(vecs, qvecs[qi]) if args.mode == "numpy" else dense_top100_pure(vecs, qvecs[qi], n_docs)
        _ = rrf_top10(b_top, d_top)

    times_ms: list[float] = []
    checksum = 0
    samples: list[list[int]] = []

    for qi in range(WARMUP, len(queries)):
        q_terms = queries[qi].split(" ")
        t0 = time.perf_counter()
        b_top = bm25_top100(q_terms, postings, idf, doc_lens, avgdl)
        d_top = dense_top100_numpy(vecs, qvecs[qi]) if args.mode == "numpy" else dense_top100_pure(vecs, qvecs[qi], n_docs)
        top10 = rrf_top10(b_top, d_top)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(elapsed_ms)
        for r_idx, doc_id in enumerate(top10):
            checksum ^= ((doc_id + 1) * (r_idx + 17) * (qi + 1)) & 0xFFFFFFFFFFFFFFFF
        if len(samples) < 5:
            samples.append(top10)

    rss_query, hwm_peak = read_proc_mem_kb()
    sorted_t = sorted(times_ms)
    n_t = len(sorted_t)
    out = {
        "lang": f"python-{args.mode}",
        "dataset": args.data_dir.name,
        "n_docs": n_docs,
        "load_index_ms": round(load_ms, 3),
        "query_median_ms": round(statistics.median(sorted_t), 4),
        "query_p95_ms": round(sorted_t[int(0.95 * (n_t - 1))], 4),
        "query_p99_ms": round(sorted_t[int(0.99 * (n_t - 1))], 4),
        "query_total_ms": round(sum(sorted_t), 3),
        "rss_post_load_kb": rss_load,
        "rss_post_query_kb": rss_query,
        "hwm_peak_kb": hwm_peak,
        "checksum": checksum,
        "top10_sample": samples,
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
