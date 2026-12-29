#!/usr/bin/env python3
"""Task 2 BPE Tokenizer Benchmark Runner: interleaved runs + strict parity gate."""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path.home() / "blood-ai-bench"
PY = str(Path.home() / ".venvs/blood-bench/bin/python")
OUT_PATH = ROOT / "results" / "task2_results.json"


def run_cmd(cmd: list[str], env_extra: dict[str, str] | None = None, pin_cpu0: bool = True) -> dict:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    full_cmd = (["taskset", "-c", "0"] + cmd) if pin_cpu0 else cmd
    res = subprocess.run(full_cmd, capture_output=True, text=True, env=env, check=True)
    line = res.stdout.strip().splitlines()[-1]
    return json.loads(line)


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ds_dir = str(ROOT / "data/task2_bpe")
    merges_json = str(ROOT / "results/task2_merges_ref.json")

    configs = [
        ("blood-release-1t", [str(ROOT / "task2/task2_blood"), ds_dir, "blood-release-1t"], None, True),
        ("rust-v3-1t", [str(ROOT / "task2/task2_rust_v3"), ds_dir, "rust-v3-1t"], None, True),
        ("rust-native-1t", [str(ROOT / "task2/task2_rust_native"), ds_dir, "rust-native-1t"], None, True),
        (
            "python-pure-ref-1t",
            [PY, str(ROOT / "task2/python/task2_python.py"), ds_dir, "--mode", "pure", "--merges-json", merges_json],
            None,
            True,
        ),
        (
            "python-hf-tokenizers-1t",
            [PY, str(ROOT / "task2/python/task2_python.py"), ds_dir, "--mode", "hf_tokenizers", "--merges-json", merges_json],
            {"RAYON_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"},
            True,
        ),
        (
            "python-hf-tokenizers-all",
            [PY, str(ROOT / "task2/python/task2_python.py"), ds_dir, "--mode", "hf_tokenizers", "--merges-json", merges_json],
            {"TOKENIZERS_PARALLELISM": "true"},
            False,
        ),
    ]

    results = []
    ref_merges = None
    ref_enc = None
    ref_tokens = None

    print("=== RUNNING TASK 2 (BPE Tokenizer: 500KB train x 500 merges + 10MB encode/decode) ===", flush=True)
    for name, cmd, env_extra, pin in configs:
        r = run_cmd(cmd, env_extra=env_extra, pin_cpu0=pin)
        r["run_name"] = name
        r["pinned_cpu0"] = pin

        if ref_merges is None:
            ref_merges = r["merges_checksum"]
            ref_enc = r["encode_checksum"]
            ref_tokens = r["total_tokens"]
            r["parity_pass"] = bool(r["decode_exact"])
        else:
            r["parity_pass"] = (
                r["merges_checksum"] == ref_merges
                and r["encode_checksum"] == ref_enc
                and r["total_tokens"] == ref_tokens
                and bool(r["decode_exact"])
            )

        train_str = f"{r['train_ms']:8.1f} ms" if r["train_ms"] is not None else "      N/A"
        print(
            f"  {name:24s} | train={train_str} | enc={r['encode_mb_s']:6.2f} MB/s ({r['encode_median_ms']:7.1f}ms) | "
            f"dec={r['decode_mb_s']:7.1f} MB/s | HWM={r['hwm_peak_kb']/1024:5.1f} MB | "
            f"parity={'PASS' if r['parity_pass'] else 'FAIL'} (toks={r['total_tokens']})",
            flush=True,
        )
        results.append(r)
        time.sleep(2.0)

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    win_out = Path("/mnt/c/Users/topda/Desktop/temp/blood-ai-bench/results")
    win_out.mkdir(parents=True, exist_ok=True)
    (win_out / "task2_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {len(results)} Task 2 results to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
