#!/usr/bin/env python3
"""Deterministic dataset generator for Blood vs Rust vs Python AI Benchmark.

Generates:
  1) Task 1 Hybrid Search (BM25 + 384-dim float32 cosine + RRF Top-10):
     - task1_5k  (5,000 docs, ~7.68 MB vectors -> L3-resident)
     - task1_50k (50,000 docs, ~76.8 MB vectors -> DRAM-bound)
     Each has: docs.txt, vecs.f32 (raw LE float32), queries.txt (105), qvecs.f32
  2) Task 2 Byte-Level BPE Tokenizer (UTF-8 TR/EN/AR/Emoji):
     - train_500kb.txt (~500 KB)
     - eval_10mb.txt   (~10 MB)
  3) manifest.sha256.json
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np

DIM = 384
NUM_QUERIES = 105  # 5 warmup + 100 timed

# Realistic multilingual AI/NLP/CV/systems vocabulary (Zipf-weighted)
VOCAB = [
    # Turkish AI/engineering terms
    "yapay", "zeka", "model", "veri", "sistem", "hizli", "bellek", "islemci",
    "arama", "vektor", "metin", "goruntu", "ses", "egitim", "dogruluk", "olcum",
    "guvenlik", "sunucu", "uretim", "optimizasyon", "kalibrasyon", "gecikme",
    "pipeline", "indeks", "sorgu", "filtre", "kume", "katman", "dikkat", "temsil",
    "turkce", "dil", "isleme", "siniflandirma", "tespit", "tahmin", "hata", "payi",
    "deney", "rapor", "sonuc", "karar", "analiz", "mimarisi", "cevap", "belge",
    "parca", "kodlama", "cozumleme", "akisi", "gercek", "zamanli", "kaynak", "maliyet",
    "bulut", "konteyner", "test", "dogrulama", "sizinti", "ayrim", "etiket", "gurultu",
    # Turkish UTF-8 diacritics
    "çözüm", "ölçüm", "doğrulama", "sızıntı", "görüntü", "işleme", "ağır", "gürültü",
    "düğüm", "küme", "şifre", "öğrenme", "çekirdek", "yüksek", "düşük", "güçlü",
    "bağlam", "dağıtım", "öncelik", "yönetim", "başarım", "hızlı", "karşılaştırma",
    # English AI/ML terms
    "retrieval", "hybrid", "ranking", "fusion", "embedding", "transformer", "latency",
    "throughput", "memory", "cache", "bandwidth", "compiler", "native", "wasm",
    "tokenizer", "subword", "entropy", "calibration", "benchmark", "baseline",
    "vector", "cosine", "sparse", "dense", "query", "document", "corpus", "index",
    "inference", "quantization", "distillation", "pretraining", "selfsupervised",
    "multimodal", "acoustic", "spectrogram", "vision", "semantic", "provenance",
    "deterministic", "reproducible", "verification", "invariant", "allocation",
    "pipeline", "cluster", "shard", "replica", "metrics", "percentile", "median",
    # Domain-specific rare terms (high IDF)
    "wavjepa", "audioset", "dinov2", "siglip", "berturk", "bm25", "rrf", "hnsw",
    "onnx", "avx2", "simd", "fnv1a", "siphash", "pcore", "dram", "l3cache",
    "bloodlang", "rustlang", "cpython", "openblas", "huggingface", "pytorch",
    "teknofest", "tubitak", "elazig", "firat", "diyak", "esc50", "cbir", "tspa",
]

MULTILINGUAL_SENTENCES = [
    "Yapay zeka sistemleri hızlı, ölçülebilir ve doğru çalışmalıdır; bellek sızıntısı kabul edilemez. ",
    "Hibrit arama motoru BM25 ve vektör benzerliğini RRF ile birleştirerek yüksek doğruluk sağlar. ",
    "Modern compiler toolchains optimize SIMD loops, cache locality, and deterministic UTF-8 parsing! ",
    "ذَكاء اصطناعي ومعالجة اللغة الطبيعية تحتاج إلى ترميز دقيق وسريع للبيانات متعددة اللغات. ",
    "Türkçe eklemeli morfoloji (çözümleyebileceklerimizden) BPE alt-kelime birleştirmelerini zorlar. ",
    "Benchmark parity requires identical inputs, fixed seeds, P-core pinning, and zero-bias flags 🚀📊⚡ ",
    "Görüntü işleme ve ses sınıflandırma hatlarında CPU ön-işleme maliyeti dikkatle ölçülmelidir. ",
    "Zero-lifetime ownership with typed effects (needs/fails) simplifies static verification ✅🔒 ",
    "الكفاءة في استخدام الذاكرة وسرعة الاستجابة عاملان حاسمان في أنظمة الإنتاج الحقيقية. ",
    "Edge cases: naïve café résumé — 2026-12-29T18:55:00Z, 99.95%, €42.50, ₺1.250,00, 🧪🔥🤖! ",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_zipf_weights(n: int, alpha: float = 1.15) -> np.ndarray:
    ranks = np.arange(1, n + 1, dtype=np.float64)
    w = 1.0 / (ranks ** alpha)
    return w / w.sum()


def generate_task1(out_dir: Path, n_docs: int, seed: int) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)
    weights = make_zipf_weights(len(VOCAB))
    vocab_arr = np.array(VOCAB)

    # 16 topic centroids for realistic semantic clustering
    n_topics = 16
    centroids = rng.standard_normal((n_topics, DIM)).astype(np.float32)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)

    docs_path = out_dir / "docs.txt"
    with docs_path.open("w", encoding="utf-8", newline="\n") as f:
        for i in range(n_docs):
            doc_len = py_rng.randint(24, 44)
            topic_id = i % n_topics
            # Inject 2 topic anchor tokens + Zipf-sampled tokens
            anchor1 = VOCAB[(topic_id * 5) % len(VOCAB)]
            anchor2 = VOCAB[(topic_id * 5 + 1) % len(VOCAB)]
            sampled = rng.choice(vocab_arr, size=doc_len - 2, p=weights).tolist()
            words = [anchor1, anchor2] + sampled
            f.write(" ".join(words) + "\n")

    # Unit-normalized float32 vectors: centroid + noise
    topic_ids = np.arange(n_docs) % n_topics
    noise = rng.standard_normal((n_docs, DIM)).astype(np.float32) * 0.45
    vecs = centroids[topic_ids] + noise
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = np.ascontiguousarray(vecs, dtype="<f4")
    vecs_path = out_dir / "vecs.f32"
    vecs.tofile(vecs_path)

    # Queries (105: 5 warmup + 100 timed)
    queries_path = out_dir / "queries.txt"
    with queries_path.open("w", encoding="utf-8", newline="\n") as f:
        for q in range(NUM_QUERIES):
            qlen = py_rng.randint(3, 6)
            topic_id = q % n_topics
            anchor = VOCAB[(topic_id * 5) % len(VOCAB)]
            sampled = rng.choice(vocab_arr, size=qlen - 1, p=weights).tolist()
            f.write(" ".join([anchor] + sampled) + "\n")

    q_topics = np.arange(NUM_QUERIES) % n_topics
    q_noise = rng.standard_normal((NUM_QUERIES, DIM)).astype(np.float32) * 0.35
    qvecs = centroids[q_topics] + q_noise
    qvecs /= np.linalg.norm(qvecs, axis=1, keepdims=True)
    qvecs = np.ascontiguousarray(qvecs, dtype="<f4")
    qvecs_path = out_dir / "qvecs.f32"
    qvecs.tofile(qvecs_path)

    return {
        f"{out_dir.name}/docs.txt": sha256_file(docs_path),
        f"{out_dir.name}/vecs.f32": sha256_file(vecs_path),
        f"{out_dir.name}/queries.txt": sha256_file(queries_path),
        f"{out_dir.name}/qvecs.f32": sha256_file(qvecs_path),
    }


def generate_task2(out_dir: Path, seed: int) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    py_rng = random.Random(seed)

    def build_corpus(target_bytes: int) -> bytes:
        chunks = []
        total = 0
        idx = 0
        while total < target_bytes:
            s = MULTILINGUAL_SENTENCES[py_rng.randrange(len(MULTILINGUAL_SENTENCES))]
            # Add small deterministic variation so text isn't pure trivial repetition
            if idx % 7 == 0:
                w = VOCAB[py_rng.randrange(len(VOCAB))]
                s = f"[{idx}:{w}] " + s
            b = s.encode("utf-8")
            chunks.append(b)
            total += len(b)
            idx += 1
        data = b"".join(chunks)
        # Trim cleanly on a UTF-8 character boundary
        while len(data) > target_bytes:
            data = data[:-1]
            try:
                data.decode("utf-8")
                break
            except UnicodeDecodeError:
                continue
        return data

    train_path = out_dir / "train_500kb.txt"
    eval_path = out_dir / "eval_10mb.txt"
    train_bytes = build_corpus(500_000)
    eval_bytes = build_corpus(10_000_000)
    train_path.write_bytes(train_bytes)
    eval_path.write_bytes(eval_bytes)

    return {
        "task2_bpe/train_500kb.txt": sha256_file(train_path),
        "task2_bpe/eval_10mb.txt": sha256_file(eval_path),
    }


def check_pcores() -> dict[int, float]:
    results = {}
    for cpu in [0, 2, 4, 6, 8, 10]:
        code = "import time; t0=time.perf_counter(); s=sum(i*i for i in range(2500000)); print(time.perf_counter()-t0)"
        out = subprocess.check_output(["taskset", "-c", str(cpu), "python3", "-c", code], text=True).strip()
        results[cpu] = round(float(out), 4)
    return results


def main() -> None:
    root = Path(os.environ.get("BENCH_ROOT", str(Path.home() / "blood-ai-bench")))
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    print("=== P-Core Verification (lower = faster) ===")
    pcore_times = check_pcores()
    for cpu, sec in pcore_times.items():
        print(f"  cpu {cpu:2d}: {sec:.4f}s")

    t0 = time.perf_counter()
    manifest = {}
    manifest.update(generate_task1(data_dir / "task1_5k", 5_000, seed=202601))
    manifest.update(generate_task1(data_dir / "task1_50k", 50_000, seed=202602))
    manifest.update(generate_task2(data_dir / "task2_bpe", seed=202603))

    manifest_path = data_dir / "manifest.sha256.json"
    manifest_path.write_text(json.dumps({"pcore_probe_sec": pcore_times, "files": manifest}, indent=2), encoding="utf-8")
    print(f"=== Generated all datasets in {time.perf_counter() - t0:.2f}s ===")
    for k, v in manifest.items():
        p = data_dir / k
        print(f"  {k:28s} {p.stat().st_size / 1e6:6.2f} MB  sha256={v[:12]}...")


if __name__ == "__main__":
    main()
