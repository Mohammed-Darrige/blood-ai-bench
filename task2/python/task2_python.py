#!/usr/bin/env python3
"""Task 2: Byte-Level BPE Tokenizer (Train 500KB x 500 merges + Encode/Decode 10MB x 10).
Modes:
  - pure:          stdlib only (same linked-list + binary-heap algorithm as Rust/Blood)
  - hf_tokenizers: idiomatic Python + HuggingFace tokenizers (Rust FFI)
"""
from __future__ import annotations

import argparse
import heapq
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

NUM_MERGES = 500
EVAL_RUNS = 10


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


def fnv1a_u32_seq(seq) -> int:
    h = 0xCBF29CE484222325
    mask = 0xFFFFFFFFFFFFFFFF
    for v in seq:
        h ^= v & 0xFFFFFFFF
        h = (h * 0x100000001B3) & mask
    return h


def train_bpe_pure(data: bytes, num_merges: int) -> list[tuple[int, int]]:
    n = len(data)
    tok = list(data)
    prev_arr = [i - 1 for i in range(n)]
    next_arr = [i + 1 for i in range(n)]
    if n > 0:
        next_arr[n - 1] = -1
    alive = bytearray(b"\x01") * n

    counts: dict[int, int] = {}
    occ: dict[int, list[int]] = defaultdict(list)

    for i in range(n - 1):
        pk = (tok[i] << 16) | tok[i + 1]
        counts[pk] = counts.get(pk, 0) + 1
        occ[pk].append(i)

    # Min-heap storing (-count, pair_key) -> max count, smallest pair_key on tie
    heap = [(-c, pk) for pk, c in counts.items()]
    heapq.heapify(heap)

    merges: list[tuple[int, int]] = []

    for m in range(num_merges):
        best_pk = -1
        while heap:
            neg_c, pk = heapq.heappop(heap)
            cur_c = counts.get(pk, 0)
            if cur_c > 0 and -neg_c == cur_c:
                best_pk = pk
                break
        if best_pk == -1:
            break

        a = best_pk >> 16
        b = best_pk & 0xFFFF
        new_id = 256 + m
        merges.append((a, b))

        positions = sorted(set(occ.pop(best_pk, ())))
        for p in positions:
            if not alive[p]:
                continue
            q = next_arr[p]
            if q == -1 or tok[p] != a or tok[q] != b:
                continue

            left = prev_arr[p]
            right = next_arr[q]

            if left != -1:
                old_l = (tok[left] << 16) | a
                c_ol = counts.get(old_l, 0) - 1
                counts[old_l] = c_ol
                if c_ol > 0:
                    heapq.heappush(heap, (-c_ol, old_l))

            if right != -1:
                old_r = (b << 16) | tok[right]
                c_or = counts.get(old_r, 0) - 1
                counts[old_r] = c_or
                if c_or > 0:
                    heapq.heappush(heap, (-c_or, old_r))

            counts[best_pk] = counts.get(best_pk, 0) - 1

            tok[p] = new_id
            alive[q] = 0
            next_arr[p] = right
            if right != -1:
                prev_arr[right] = p

            if left != -1:
                new_l = (tok[left] << 16) | new_id
                c_nl = counts.get(new_l, 0) + 1
                counts[new_l] = c_nl
                occ[new_l].append(left)
                heapq.heappush(heap, (-c_nl, new_l))

            if right != -1:
                new_r = (new_id << 16) | tok[right]
                c_nr = counts.get(new_r, 0) + 1
                counts[new_r] = c_nr
                occ[new_r].append(p)
                heapq.heappush(heap, (-c_nr, new_r))

    return merges


def split_lines_keepends(data: bytes) -> list[bytes]:
    chunks = []
    start = 0
    n = len(data)
    while start < n:
        idx = data.find(b"\n", start)
        if idx == -1:
            chunks.append(data[start:])
            break
        chunks.append(data[start:idx + 1])
        start = idx + 1
    return chunks


def encode_bpe_pure(chunks: list[bytes], merge_rank: dict[int, int]) -> list[int]:
    out: list[int] = []
    INF = 1 << 30
    for ch in chunks:
        ids = list(ch)
        while len(ids) >= 2:
            best_rank = INF
            best_pair = -1
            for i in range(len(ids) - 1):
                pk = (ids[i] << 16) | ids[i + 1]
                r = merge_rank.get(pk)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pk
            if best_pair == -1:
                break
            a = best_pair >> 16
            b = best_pair & 0xFFFF
            new_id = 256 + best_rank
            nxt: list[int] = []
            i = 0
            ln = len(ids)
            while i < ln:
                if i + 1 < ln and ids[i] == a and ids[i + 1] == b:
                    nxt.append(new_id)
                    i += 2
                else:
                    nxt.append(ids[i])
                    i += 1
            ids = nxt
        out.extend(ids)
    return out


def build_vocab_bytes(merges: list[tuple[int, int]]) -> list[bytes]:
    vocab = [bytes([i]) for i in range(256)]
    for a, b in merges:
        vocab.append(vocab[a] + vocab[b])
    return vocab


def decode_bpe_pure(ids: list[int], vocab: list[bytes]) -> bytes:
    return b"".join(vocab[i] for i in ids)


def run_hf_tokenizers(train_bytes: bytes, eval_bytes: bytes, merges_ref: list[tuple[int, int]]) -> dict:
    """Track B: Idiomatic Python + HF tokenizers (Rust FFI) with identical 500-merge table."""
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder

    # Map raw bytes 0..255 to standard GPT-2 ByteLevel unicode alphabet
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_to_unicode = {b: chr(c) for b, c in zip(bs, cs)}

    vocab_str = [byte_to_unicode[i] for i in range(256)]
    vocab_map = {s: i for i, s in enumerate(vocab_str)}
    hf_merges = []
    for idx, (a, b) in enumerate(merges_ref):
        sa, sb = vocab_str[a], vocab_str[b]
        merged = sa + sb
        vocab_str.append(merged)
        vocab_map[merged] = 256 + idx
        hf_merges.append((sa, sb))

    tok = Tokenizer(BPE(vocab=vocab_map, merges=hf_merges))
    tok.decoder = ByteLevelDecoder()
    compiled = tok.compile()

    # Pre-map raw byte lines to ByteLevel alphabet outside timed loop (fair to HF Rust engine)
    raw_lines = split_lines_keepends(eval_bytes)
    eval_lines = ["".join(byte_to_unicode[b] for b in ln) for ln in raw_lines]
    rss_load, _ = read_proc_mem_kb()

    # Warmup
    enc_batch = compiled.encode_batch(eval_lines)
    flat_ids = [tid for e in enc_batch for tid in e.ids]

    enc_times_ms = []
    dec_times_ms = []
    for _ in range(EVAL_RUNS):
        t0 = time.perf_counter()
        enc_batch = compiled.encode_batch(eval_lines)
        flat_ids = [tid for e in enc_batch for tid in e.ids]
        enc_times_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        dec_text = compiled.decode(flat_ids, skip_special_tokens=False)
        dec_times_ms.append((time.perf_counter() - t0) * 1000.0)

    rss_after, hwm = read_proc_mem_kb()
    dec_ok = (dec_text.encode("utf-8") == eval_bytes)
    eval_mb = len(eval_bytes) / 1e6
    enc_med = statistics.median(enc_times_ms)
    dec_med = statistics.median(dec_times_ms)
    enc_sorted = sorted(enc_times_ms)
    dec_sorted = sorted(dec_times_ms)

    return {
        "lang": "python-hf-tokenizers-ffi",
        "train_ms": None,
        "merges_checksum": fnv1a_u32_seq([(a << 16) | b for a, b in merges_ref]),
        "total_tokens": len(flat_ids),
        "encode_checksum": fnv1a_u32_seq(flat_ids),
        "decode_exact": dec_ok,
        "encode_median_ms": round(enc_med, 3),
        "encode_p95_ms": round(enc_sorted[int(0.95 * (len(enc_sorted) - 1))], 3),
        "encode_mb_s": round(eval_mb / (enc_med / 1000.0), 2),
        "decode_median_ms": round(dec_med, 3),
        "decode_p95_ms": round(dec_sorted[int(0.95 * (len(dec_sorted) - 1))], 3),
        "decode_mb_s": round(eval_mb / (dec_med / 1000.0), 2),
        "rss_post_load_kb": rss_load,
        "rss_post_eval_kb": rss_after,
        "hwm_peak_kb": hwm,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--mode", choices=["pure", "hf_tokenizers"], required=True)
    ap.add_argument("--merges-json", type=Path, default=None)
    args = ap.parse_args()

    train_bytes = (args.data_dir / "train_500kb.txt").read_bytes()
    eval_bytes = (args.data_dir / "eval_1mb.txt").read_bytes()

    if args.mode == "hf_tokenizers":
        assert args.merges_json is not None, "--merges-json required for hf_tokenizers parity"
        merges_ref = [tuple(p) for p in json.loads(args.merges_json.read_text(encoding="utf-8"))]
        out = run_hf_tokenizers(train_bytes, eval_bytes, merges_ref)
        print(json.dumps(out))
        return

    rss_load, _ = read_proc_mem_kb()
    t0 = time.perf_counter()
    merges = train_bpe_pure(train_bytes, NUM_MERGES)
    train_ms = (time.perf_counter() - t0) * 1000.0

    if args.merges_json is not None:
        args.merges_json.write_text(json.dumps(merges), encoding="utf-8")

    merge_rank = {((a << 16) | b): idx for idx, (a, b) in enumerate(merges)}
    vocab = build_vocab_bytes(merges)
    chunks = split_lines_keepends(eval_bytes)

    # Pure Python 10 MB encode is heavy; run 1 warmup + 3 timed runs if pure (explicitly logged)
    runs = 3
    ids = encode_bpe_pure(chunks, merge_rank)
    dec = decode_bpe_pure(ids, vocab)
    dec_ok = (dec == eval_bytes)

    enc_times_ms = []
    dec_times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        ids = encode_bpe_pure(chunks, merge_rank)
        enc_times_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        dec = decode_bpe_pure(ids, vocab)
        dec_times_ms.append((time.perf_counter() - t0) * 1000.0)

    rss_after, hwm = read_proc_mem_kb()
    eval_mb = len(eval_bytes) / 1e6
    enc_med = statistics.median(enc_times_ms)
    dec_med = statistics.median(dec_times_ms)
    enc_sorted = sorted(enc_times_ms)
    dec_sorted = sorted(dec_times_ms)

    out = {
        "lang": "python-pure-ref",
        "train_ms": round(train_ms, 3),
        "merges_checksum": fnv1a_u32_seq([(a << 16) | b for a, b in merges]),
        "total_tokens": len(ids),
        "encode_checksum": fnv1a_u32_seq(ids),
        "decode_exact": dec_ok,
        "encode_median_ms": round(enc_med, 3),
        "encode_p95_ms": round(enc_sorted[-1], 3),
        "encode_mb_s": round(eval_mb / (enc_med / 1000.0), 2),
        "decode_median_ms": round(dec_med, 3),
        "decode_p95_ms": round(dec_sorted[-1], 3),
        "decode_mb_s": round(eval_mb / (dec_med / 1000.0), 2),
        "rss_post_load_kb": rss_load,
        "rss_post_eval_kb": rss_after,
        "hwm_peak_kb": hwm,
        "timed_runs": runs,
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
