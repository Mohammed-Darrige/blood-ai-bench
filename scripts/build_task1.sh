#!/usr/bin/env bash
set -e
export PATH="$HOME/.blood/bin:$HOME/.cargo/bin:$PATH"

SRC="/mnt/c/Users/topda/Desktop/temp/blood-ai-bench"
DST="$HOME/blood-ai-bench"

mkdir -p "$DST/task1/rust/src" "$DST/task1/blood" "$DST/task1/python"
sed 's/\r$//' "$SRC/task1/python/task1_python.py" > "$DST/task1/python/task1_python.py"
sed 's/\r$//' "$SRC/task1/rust/Cargo.toml" > "$DST/task1/rust/Cargo.toml"
sed 's/\r$//' "$SRC/task1/rust/src/main.rs" > "$DST/task1/rust/src/main.rs"
sed 's/\r$//' "$SRC/task1/blood/package.blood" > "$DST/task1/blood/package.blood"
sed 's/\r$//' "$SRC/task1/blood/main.blood" > "$DST/task1/blood/main.blood"

echo "=== BUILD RUST (Track A: x86-64-v3) ==="
cd "$DST/task1/rust"
t0=$(date +%s%3N)
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release
t1=$(date +%s%3N)
cp target/release/task1_rust "$DST/task1/task1_rust_v3"
echo "rust_v3_build_ms=$((t1 - t0))"

echo "=== BUILD RUST (Track B: native) ==="
t0=$(date +%s%3N)
RUSTFLAGS="-C target-cpu=native" cargo build --release
t1=$(date +%s%3N)
cp target/release/task1_rust "$DST/task1/task1_rust_native"
echo "rust_native_build_ms=$((t1 - t0))"

echo "=== BUILD BLOOD (Track A: --release --opt 3 --lto thin) ==="
cd "$DST/task1/blood"
t0=$(date +%s%3N)
blood build task1_blood.blood --release --opt 3 --lto thin -o "$DST/task1/task1_blood"
t1=$(date +%s%3N)
echo "blood_build_ms=$((t1 - t0))"
