#!/usr/bin/env bash
set -e
export PATH="$HOME/.blood/bin:$HOME/.cargo/bin:$PATH"

SRC="/mnt/c/Users/topda/Desktop/temp/blood-ai-bench/task2"
DST="$HOME/blood-ai-bench/task2"
mkdir -p "$DST/rust/src" "$DST/blood" "$DST/python"

sed 's/\r$//' "$SRC/python/task2_python.py" > "$DST/python/task2_python.py"
sed 's/\r$//' "$SRC/rust/Cargo.toml" > "$DST/rust/Cargo.toml"
sed 's/\r$//' "$SRC/rust/src/main.rs" > "$DST/rust/src/main.rs"
sed 's/\r$//' "$SRC/blood/package.blood" > "$DST/blood/package.blood"
sed 's/\r$//' "$SRC/blood/main.blood" > "$DST/blood/main.blood"

python3 -c 'from pathlib import Path; p=Path.home()/"blood-ai-bench/data/task2_bpe"; txt=(p/"eval_10mb.txt").read_text(encoding="utf-8")[:1000000]; lines=txt.replace(". ", ".\n").replace("! ", "!\n"); b=lines.encode("utf-8")[:1000000]; cut=b.rfind(b"\n")+1; (p/"eval_1mb.txt").write_bytes(b[:cut]); print("eval_1mb bytes:", cut, "lines:", b[:cut].count(b"\n"))'

echo "=== BUILD TASK2 RUST (x86-64-v3) ==="
cd "$DST/rust"
t0=$(date +%s%3N)
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release
t1=$(date +%s%3N)
cp target/release/task2_rust "$DST/task2_rust_v3"
echo "rust_v3_build_ms=$((t1 - t0))"

echo "=== BUILD TASK2 RUST (native) ==="
t0=$(date +%s%3N)
RUSTFLAGS="-C target-cpu=native" cargo build --release
t1=$(date +%s%3N)
cp target/release/task2_rust "$DST/task2_rust_native"
echo "rust_native_build_ms=$((t1 - t0))"

echo "=== CHECK & BUILD TASK2 BLOOD ==="
cd "$DST/blood"
blood check --all-errors
t0=$(date +%s%3N)
blood build main --release --opt 3 --lto thin -o "$DST/task2_blood"
t1=$(date +%s%3N)
echo "blood_build_ms=$((t1 - t0))"
