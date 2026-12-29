#!/usr/bin/env python3
"""Task 1 Benchmark Runner: interleaved runs with thermal cooldown + strict parity gate."""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path.home() / "blood-ai-bench"
PY = str(Path.home() / ".venvs/blood-bench/bin/python")
OUT_PATH = ROOT / "results" / "task1_results.json"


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
    all_results = []

    for ds in ["task1_5k", "task1_50k"]:
        ds_dir = str(ROOT / "data" / ds)
        print(f"\n=== RUNNING {ds} ===", flush=True)

        configs = [
            ("blood-release-1t", [str(ROOT / "task1/task1_blood"), ds_dir, "blood-release-1t"], None, True),
            ("rust-v3-1t", [str(ROOT / "task1/task1_rust_v3"), ds_dir, "rust-v3-1t"], None, True),
            ("rust-native-1t", [str(ROOT / "task1/task1_rust_native"), ds_dir, "rust-native-1t"], None, True),
            (
                "python-numpy-1t",
                [PY, str(ROOT / "task1/python/task1_python.py"), ds_dir, "--mode", "numpy"],
                {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
                True,
            ),
            (
                "python-numpy-all",
                [PY, str(ROOT / "task1/python/task1_python.py"), ds_dir, "--mode", "numpy"],
                {},
                False,
            ),
            (
                "python-pure-ref-1t",
                [PY, str(ROOT / "task1/python/task1_python.py"), ds_dir, "--mode", "pure"],
                None,
                True,
            ),
        ]

        ref_checksum = None
        ref_sample = None

        for name, cmd, env_extra, pin in configs:
            r = run_cmd(cmd, env_extra=env_extra, pin_cpu0=pin)
            r["run_name"] = name
            r["pinned_cpu0"] = pin

            if ref_checksum is None:
                ref_checksum = r["checksum"]
                ref_sample = r["top10_sample"]
                r["parity_pass"] = True
            else:
                r["parity_pass"] = (r["checksum"] == ref_checksum and r["top10_sample"] == ref_sample)

            print(
                f"  {name:20s} | med={r['query_median_ms']:8.3f} ms | p95={r['query_p95_ms']:8.3f} ms | "
                f"load={r['load_index_ms']:7.1f} ms | RSS={r['rss_post_query_kb']/1024:5.1f} MB | "
                f"HWM={r['hwm_peak_kb']/1024:5.1f} MB | parity={'PASS' if r['parity_pass'] else 'FAIL'} ({r['checksum']})",
                flush=True,
            )
            all_results.append(r)
            time.sleep(2.0)  # Thermal cooldown between runs

    OUT_PATH.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    # Also mirror to Windows temp folder
    win_out = Path("/mnt/c/Users/topda/Desktop/temp/blood-ai-bench/results")
    win_out.mkdir(parents=True, exist_ok=True)
    (win_out / "task1_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved {len(all_results)} Task 1 results to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
