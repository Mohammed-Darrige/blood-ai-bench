use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::env;
use std::fs;
use std::hash::{BuildHasherDefault, Hasher};
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

const NUM_MERGES: usize = 500;
const EVAL_RUNS: usize = 10;

#[derive(Default)]
struct Fnv1aHasher(u64);

impl Hasher for Fnv1aHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = if self.0 == 0 { 0xcbf29ce484222325 } else { self.0 };
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        self.0 = h;
    }
}

type FnvMap<K, V> = HashMap<K, V, BuildHasherDefault<Fnv1aHasher>>;

#[derive(Copy, Clone, Eq, PartialEq)]
struct HeapEntry {
    count: u32,
    pair: u32,
}

impl Ord for HeapEntry {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.count
            .cmp(&other.count)
            .then_with(|| other.pair.cmp(&self.pair))
    }
}

impl PartialOrd for HeapEntry {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn fnv1a_u32_seq(seq: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &v in seq {
        h ^= v as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn read_proc_mem_kb() -> (u64, u64) {
    let mut rss = 0u64;
    let mut hwm = 0u64;
    if let Ok(s) = fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(tok) = rest.split_whitespace().next() {
                    rss = tok.parse().unwrap_or(0);
                }
            } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(tok) = rest.split_whitespace().next() {
                    hwm = tok.parse().unwrap_or(0);
                }
            }
        }
    }
    (rss, hwm)
}

fn train_bpe(data: &[u8], num_merges: usize) -> Vec<(u32, u32)> {
    let n = data.len();
    let mut tok: Vec<u32> = data.iter().map(|&b| b as u32).collect();
    let mut prev: Vec<i32> = (0..n).map(|i| i as i32 - 1).collect();
    let mut next: Vec<i32> = (0..n).map(|i| if i + 1 < n { (i + 1) as i32 } else { -1 }).collect();
    let mut alive: Vec<u8> = vec![1; n];

    let mut counts: FnvMap<u32, u32> = FnvMap::default();
    let mut occ: FnvMap<u32, Vec<u32>> = FnvMap::default();

    for i in 0..n.saturating_sub(1) {
        let pk = (tok[i] << 16) | tok[i + 1];
        *counts.entry(pk).or_insert(0) += 1;
        occ.entry(pk).or_default().push(i as u32);
    }

    let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(counts.len());
    for (&pair, &count) in &counts {
        heap.push(HeapEntry { count, pair });
    }

    let mut merges: Vec<(u32, u32)> = Vec::with_capacity(num_merges);

    for m in 0..num_merges {
        let mut best_pk: Option<u32> = None;
        while let Some(top) = heap.pop() {
            let cur = *counts.get(&top.pair).unwrap_or(&0);
            if cur > 0 && cur == top.count {
                best_pk = Some(top.pair);
                break;
            }
        }
        let pk = match best_pk {
            Some(v) => v,
            None => break,
        };

        let a = pk >> 16;
        let b = pk & 0xFFFF;
        let new_id = (256 + m) as u32;
        merges.push((a, b));

        let mut positions = occ.remove(&pk).unwrap_or_default();
        positions.sort_unstable();
        positions.dedup();

        for &p_u32 in &positions {
            let p = p_u32 as usize;
            if alive[p] == 0 {
                continue;
            }
            let q_i = next[p];
            if q_i < 0 {
                continue;
            }
            let q = q_i as usize;
            if tok[p] != a || tok[q] != b {
                continue;
            }

            let left = prev[p];
            let right = next[q];

            if left >= 0 {
                let l = left as usize;
                let old_l = (tok[l] << 16) | a;
                if let Some(c) = counts.get_mut(&old_l) {
                    *c = c.saturating_sub(1);
                    if *c > 0 {
                        heap.push(HeapEntry { count: *c, pair: old_l });
                    }
                }
            }
            if right >= 0 {
                let r = right as usize;
                let old_r = (b << 16) | tok[r];
                if let Some(c) = counts.get_mut(&old_r) {
                    *c = c.saturating_sub(1);
                    if *c > 0 {
                        heap.push(HeapEntry { count: *c, pair: old_r });
                    }
                }
            }
            if let Some(c) = counts.get_mut(&pk) {
                *c = c.saturating_sub(1);
            }

            tok[p] = new_id;
            alive[q] = 0;
            next[p] = right;
            if right >= 0 {
                prev[right as usize] = p as i32;
            }

            if left >= 0 {
                let l = left as usize;
                let new_l = (tok[l] << 16) | new_id;
                let c_nl = {
                    let e = counts.entry(new_l).or_insert(0);
                    *e += 1;
                    *e
                };
                occ.entry(new_l).or_default().push(l as u32);
                heap.push(HeapEntry { count: c_nl, pair: new_l });
            }
            if right >= 0 {
                let r = right as usize;
                let new_r = (new_id << 16) | tok[r];
                let c_nr = {
                    let e = counts.entry(new_r).or_insert(0);
                    *e += 1;
                    *e
                };
                occ.entry(new_r).or_default().push(p as u32);
                heap.push(HeapEntry { count: c_nr, pair: new_r });
            }
        }
    }

    merges
}

fn split_lines_keepends(data: &[u8]) -> Vec<&[u8]> {
    let mut chunks = Vec::new();
    let mut start = 0usize;
    for (i, &b) in data.iter().enumerate() {
        if b == b'\n' {
            chunks.push(&data[start..=i]);
            start = i + 1;
        }
    }
    if start < data.len() {
        chunks.push(&data[start..]);
    }
    chunks
}

fn encode_bpe(chunks: &[&[u8]], merge_rank: &FnvMap<u32, u32>, out: &mut Vec<u32>, cur: &mut Vec<u32>, nxt: &mut Vec<u32>) {
    out.clear();
    for &ch in chunks {
        cur.clear();
        for &b in ch {
            cur.push(b as u32);
        }
        while cur.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_pair = 0u32;
            for i in 0..(cur.len() - 1) {
                let pk = (cur[i] << 16) | cur[i + 1];
                if let Some(&r) = merge_rank.get(&pk) {
                    if r < best_rank {
                        best_rank = r;
                        best_pair = pk;
                    }
                }
            }
            if best_rank == u32::MAX {
                break;
            }
            let a = best_pair >> 16;
            let b = best_pair & 0xFFFF;
            let new_id = 256 + best_rank;
            nxt.clear();
            let mut i = 0usize;
            let ln = cur.len();
            while i < ln {
                if i + 1 < ln && cur[i] == a && cur[i + 1] == b {
                    nxt.push(new_id);
                    i += 2;
                } else {
                    nxt.push(cur[i]);
                    i += 1;
                }
            }
            std::mem::swap(cur, nxt);
        }
        out.extend_from_slice(cur);
    }
}

fn build_vocab_bytes(merges: &[(u32, u32)]) -> Vec<Vec<u8>> {
    let mut vocab: Vec<Vec<u8>> = (0u8..=255u8).map(|b| vec![b]).collect();
    for &(a, b) in merges {
        let mut entry = vocab[a as usize].clone();
        entry.extend_from_slice(&vocab[b as usize]);
        vocab.push(entry);
    }
    vocab
}

fn decode_bpe(ids: &[u32], vocab: &[Vec<u8>], out: &mut Vec<u8>) {
    out.clear();
    for &id in ids {
        out.extend_from_slice(&vocab[id as usize]);
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: task2_rust <data_dir> [label]");
        std::process::exit(1);
    }
    let data_dir = Path::new(&args[1]);
    let label = if args.len() >= 3 { args[2].as_str() } else { "rust-v3-1t" };

    let train_bytes = fs::read(data_dir.join("train_500kb.txt")).expect("read train");
    let eval_bytes = fs::read(data_dir.join("eval_1mb.txt")).expect("read eval");
    let (rss_load, _) = read_proc_mem_kb();

    let t0 = Instant::now();
    let merges = train_bpe(&train_bytes, NUM_MERGES);
    let train_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut merge_rank: FnvMap<u32, u32> = FnvMap::default();
    let mut merge_keys: Vec<u32> = Vec::with_capacity(merges.len());
    for (idx, &(a, b)) in merges.iter().enumerate() {
        let pk = (a << 16) | b;
        merge_rank.insert(pk, idx as u32);
        merge_keys.push(pk);
    }
    let merges_checksum = fnv1a_u32_seq(&merge_keys);
    let vocab = build_vocab_bytes(&merges);
    let chunks = split_lines_keepends(&eval_bytes);

    let mut enc_out: Vec<u32> = Vec::with_capacity(eval_bytes.len());
    let mut cur: Vec<u32> = Vec::with_capacity(512);
    let mut nxt: Vec<u32> = Vec::with_capacity(512);
    let mut dec_out: Vec<u8> = Vec::with_capacity(eval_bytes.len());

    // Warmup
    encode_bpe(&chunks, &merge_rank, &mut enc_out, &mut cur, &mut nxt);
    decode_bpe(&enc_out, &vocab, &mut dec_out);
    let dec_ok = dec_out == eval_bytes;

    let mut enc_times: Vec<f64> = Vec::with_capacity(EVAL_RUNS);
    let mut dec_times: Vec<f64> = Vec::with_capacity(EVAL_RUNS);

    for _ in 0..EVAL_RUNS {
        let t1 = Instant::now();
        encode_bpe(&chunks, &merge_rank, &mut enc_out, &mut cur, &mut nxt);
        enc_times.push(t1.elapsed().as_secs_f64() * 1000.0);
        black_box(enc_out.len());

        let t2 = Instant::now();
        decode_bpe(&enc_out, &vocab, &mut dec_out);
        dec_times.push(t2.elapsed().as_secs_f64() * 1000.0);
        black_box(dec_out.len());
    }

    let (rss_after, hwm) = read_proc_mem_kb();
    let enc_checksum = fnv1a_u32_seq(&enc_out);
    let eval_mb = (eval_bytes.len() as f64) / 1e6;

    enc_times.sort_by(|a, b| a.total_cmp(b));
    dec_times.sort_by(|a, b| a.total_cmp(b));
    let enc_med = 0.5 * (enc_times[EVAL_RUNS / 2 - 1] + enc_times[EVAL_RUNS / 2]);
    let dec_med = 0.5 * (dec_times[EVAL_RUNS / 2 - 1] + dec_times[EVAL_RUNS / 2]);
    let enc_p95 = enc_times[(0.95 * ((EVAL_RUNS - 1) as f64)) as usize];
    let dec_p95 = dec_times[(0.95 * ((EVAL_RUNS - 1) as f64)) as usize];

    println!(
        "{{\"lang\":\"{}\",\"train_ms\":{:.3},\"merges_checksum\":{},\"total_tokens\":{},\"encode_checksum\":{},\"decode_exact\":{},\"encode_median_ms\":{:.3},\"encode_p95_ms\":{:.3},\"encode_mb_s\":{:.2},\"decode_median_ms\":{:.3},\"decode_p95_ms\":{:.3},\"decode_mb_s\":{:.2},\"rss_post_load_kb\":{},\"rss_post_eval_kb\":{},\"hwm_peak_kb\":{}}}",
        label,
        train_ms,
        merges_checksum,
        enc_out.len(),
        enc_checksum,
        dec_ok,
        enc_med,
        enc_p95,
        eval_mb / (enc_med / 1000.0),
        dec_med,
        dec_p95,
        eval_mb / (dec_med / 1000.0),
        rss_load,
        rss_after,
        hwm
    );
}
