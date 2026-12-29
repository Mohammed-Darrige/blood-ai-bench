#!/usr/bin/env bash
set -e
export PATH="$HOME/.blood/bin:$PATH"
echo "clang: $(clang --version | head -n 1)"
echo "ld.lld: $(ld.lld --version | head -n 1)"

SRC="/mnt/c/Users/topda/Desktop/temp/blood-ai-bench/task1/blood"
DST="$HOME/blood-ai-bench/task1/blood"
mkdir -p "$DST"
sed 's/\r$//' "$SRC/package.blood" > "$DST/package.blood"
sed 's/\r$//' "$SRC/main.blood" > "$DST/main.blood"
rm -f "$DST/task1_blood.blood"

cd "$DST"
t0=$(date +%s%3N)
blood build main --release --opt 3 --lto thin -o "$HOME/blood-ai-bench/task1/task1_blood"
t1=$(date +%s%3N)
echo "blood_build_ms=$((t1 - t0))"

echo "=== PARITY TEST (task1_5k, P-core cpu 0) ==="
taskset -c 0 "$HOME/blood-ai-bench/task1/task1_blood" "$HOME/blood-ai-bench/data/task1_5k" blood-release
