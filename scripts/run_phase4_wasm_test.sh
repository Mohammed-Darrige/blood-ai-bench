#!/usr/bin/env bash
set -e
export PATH="$HOME/.blood/bin:$PATH"
DST="$HOME/blood-ai-bench/task2/blood"
cd "$DST"

# Append a pure WASM entry + blood test block for round-trip invariant into a temporary test copy
mkdir -p "$HOME/blood-ai-bench/task2/blood_wasm"
cp "$DST/package.blood" "$HOME/blood-ai-bench/task2/blood_wasm/package.blood"
cp "$DST/main.blood" "$HOME/blood-ai-bench/task2/blood_wasm/main.blood"

cat >> "$HOME/blood-ai-bench/task2/blood_wasm/main.blood" <<'BLOOD_EOF'

pub fn pure_bpe_wasm_entry() -> u8 {
    let sample = std.bytes.of_str("Yapay zeka sistemleri hızlı, ölçülebilir ve doğru çalışmalıdır! 🚀")
    let merges = train_bpe(sample, 16)
    merges.len().to_u8()
}

test "bpe_roundtrip_multilingual_utf8" {
    let cases: Vec<str> = [
        "",
        "a",
        "aaaaaa",
        "Türkçe çğışöü ÇĞİŞÖÜ çözümleyebileceklerimizden",
        "ذَكاء اصطناعي ومعالجة اللغة الطبيعية",
        "Emoji & symbols: 🚀📊⚡ ✅🔒 ₺1.250,00 €42.50",
        "line1\nline2\nline3\n",
    ]
    let corpus = std.bytes.of_str("Yapay zeka sistemleri hızlı, ölçülebilir ve doğru çalışmalıdır. Türkçe çözümleme 🚀\n")
    let merges = train_bpe(corpus, 32)
    let merge_rank: Map<u32, u32> = Map.new()
    let mi: u64 = 0
    while mi < merges.len() {
        merge_rank.insert(pair_key(merges[mi].a, merges[mi].b), mi.to_u32())
        mi += 1
    }
    let vocab: Vec<Vec<u8>> = Vec.with_capacity(256 + merges.len())
    let bi: u64 = 0
    while bi < 256 {
        let v: Vec<u8> = [bi.to_u8()]
        vocab.push(v)
        bi += 1
    }
    let mj: u64 = 0
    while mj < merges.len() {
        let va = vocab[merges[mj].a.to_u64()]
        let vb = vocab[merges[mj].b.to_u64()]
        let entry: Vec<u8> = Vec.with_capacity(va.len() + vb.len())
        for x in va { entry.push(x) }
        for x in vb { entry.push(x) }
        vocab.push(entry)
        mj += 1
    }
    let out: Vec<u32> = []
    let cur: Vec<u32> = []
    let nxt: Vec<u32> = []
    let dec: Vec<u8> = []
    for s in cases {
        let raw = std.bytes.of_str(s)
        let starts: Vec<u64> = [0]
        let ends: Vec<u64> = [raw.len()]
        encode_all(raw, starts, ends, merge_rank, mut out, mut cur, mut nxt)
        decode_all(out, vocab, mut dec)
        assert(bytes_equal(dec, raw))
    }
}
BLOOD_EOF

cd "$HOME/blood-ai-bench/task2/blood_wasm"
echo "=== BLOOD TEST (bpe_roundtrip_multilingual_utf8) ==="
t0=$(date +%s%3N)
blood test
t1=$(date +%s%3N)
echo "blood_test_ms=$((t1 - t0))"

echo "=== BLOOD PURE WASM BUILD (--opt z --target wasm32-unknown-unknown) ==="
t0=$(date +%s%3N)
blood build pure_bpe_wasm_entry --release --opt z --target wasm32-unknown-unknown -o "$HOME/blood-ai-bench/task2/task2_bpe_pure.wasm"
t1=$(date +%s%3N)
echo "blood_wasm_build_ms=$((t1 - t0))"
stat -c%s "$HOME/blood-ai-bench/task2/task2_bpe_pure.wasm"
gzip -c "$HOME/blood-ai-bench/task2/task2_bpe_pure.wasm" | wc -c
