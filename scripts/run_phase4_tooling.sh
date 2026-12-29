#!/usr/bin/env bash
set -e
export PATH="$HOME/.blood/bin:$HOME/.cargo/bin:$PATH"

DST="$HOME/blood-ai-bench"
PY="$HOME/.venvs/blood-bench/bin/python"

echo "=== 1. NATIVE BINARY SIZES (bytes) ==="
for f in task1/task1_blood task1/task1_rust_v3 task1/task1_rust_native task2/task2_blood task2/task2_rust_v3 task2/task2_rust_native; do
  sz=$(stat -c%s "$DST/$f")
  echo "$f: $sz bytes"
done

echo "=== 2. INCREMENTAL CHECK LATENCY (5 trials after 1-line edit) ==="
$PY - <<'PYEOF'
import json, statistics, subprocess, time
from pathlib import Path

dst = Path.home() / "blood-ai-bench"
results = {"incremental_check_ms": {}, "native_binary_bytes": {}}

for f in [
    "task1/task1_blood", "task1/task1_rust_v3", "task1/task1_rust_native",
    "task2/task2_blood", "task2/task2_rust_v3", "task2/task2_rust_native",
]:
    results["native_binary_bytes"][f] = (dst / f).stat().st_size

def bench_check(name: str, cwd: Path, src_file: Path, cmd: list[str], comment_prefix: str):
    orig = src_file.read_text(encoding="utf-8")
    # Warmup
    subprocess.run(cmd, cwd=cwd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    times = []
    try:
        for i in range(5):
            # Touch a non-trivial constant/comment at top to force re-check
            src_file.write_text(orig + f"\n{comment_prefix} bench_touch_{i}\n", encoding="utf-8")
            t0 = time.perf_counter()
            subprocess.run(cmd, cwd=cwd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            times.append((time.perf_counter() - t0) * 1000.0)
    finally:
        src_file.write_text(orig, encoding="utf-8")
    med = round(statistics.median(times), 2)
    results["incremental_check_ms"][name] = {"median_ms": med, "all_ms": [round(x, 2) for x in times]}
    print(f"  {name:22s}: median={med:6.2f} ms  all={[round(x, 1) for x in times]}")

bench_check("task1_blood_check", dst / "task1/blood", dst / "task1/blood/main.blood", ["blood", "check"], "//")
bench_check("task1_rust_check", dst / "task1/rust", dst / "task1/rust/src/main.rs", ["cargo", "check"], "//")
bench_check("task2_blood_check", dst / "task2/blood", dst / "task2/blood/main.blood", ["blood", "check"], "//")
bench_check("task2_rust_check", dst / "task2/rust", dst / "task2/rust/src/main.rs", ["cargo", "check"], "//")

# 3. Hypothesis property test (Python BPE round-trip)
print("=== 3. PROPERTY-BASED ROUND-TRIP TEST (Python Hypothesis, 100 UTF-8 cases) ===")
import sys
sys.path.insert(0, str(dst / "task2/python"))
import task2_python as t2
from hypothesis import given, settings, strategies as st

merges_ref = [tuple(p) for p in json.loads((dst / "results/task2_merges_ref.json").read_text())]
merge_rank = {((a << 16) | b): idx for idx, (a, b) in enumerate(merges_ref)}
vocab = t2.build_vocab_bytes(merges_ref)

t0 = time.perf_counter()
checked = 0
@settings(max_examples=100, deadline=None)
@given(st.text(min_size=0, max_size=200))
def prop_roundtrip(s: str):
    global checked
    b = s.encode("utf-8")
    chunks = t2.split_lines_keepends(b)
    ids = t2.encode_bpe_pure(chunks, merge_rank)
    dec = t2.decode_bpe_pure(ids, vocab)
    assert dec == b
    checked += 1

prop_roundtrip()
hyp_ms = round((time.perf_counter() - t0) * 1000.0, 2)
print(f"  python_hypothesis_100_cases: PASS ({checked} cases in {hyp_ms} ms)")
results["property_tests"] = {"python_hypothesis_100_cases_ms": hyp_ms, "python_hypothesis_pass": True}

out_p = dst / "results/phase4_tooling.json"
out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
win_out = Path("/mnt/c/Users/topda/Desktop/temp/blood-ai-bench/results/phase4_tooling.json")
win_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
PYEOF

echo "=== 4. BLOOD WASM TARGET PROBE ==="
cd "$DST/task2/blood"
blood build main --release --opt z --target wasm32-unknown-unknown -o "$DST/task2/task2_blood.wasm" 2>&1 || true
ls -lh "$DST/task2/task2_blood.wasm" 2>/dev/null || true
