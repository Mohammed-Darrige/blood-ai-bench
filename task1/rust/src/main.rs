use std::cmp::Ordering;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::hash::{BuildHasherDefault, Hasher};
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

const DIM: usize = 384;
const K1: f64 = 1.5;
const B: f64 = 0.75;
const RRF_K: f64 = 60.0;
const TOP_CANDIDATES: usize = 100;
const TOP_K: usize = 10;
const WARMUP: usize = 5;

/// Deterministic 64-bit FNV-1a hasher (Track A parity: no SipHash tax).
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

#[inline]
fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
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

fn read_f32_le(path: &Path) -> Vec<f32> {
    let bytes = fs::read(path).expect("failed reading f32 file");
    assert_eq!(bytes.len() % 4, 0);
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    out
}

#[inline]
fn cmp_f64_desc_id_asc(a: &(u32, f64), b: &(u32, f64)) -> Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}

#[inline]
fn cmp_f32_desc_id_asc(a: &(u32, f32), b: &(u32, f32)) -> Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: task1_rust <data_dir> [label]");
        std::process::exit(1);
    }
    let data_dir = Path::new(&args[1]);
    let label = if args.len() >= 3 { args[2].as_str() } else { "rust-trackA" };

    let t_load = Instant::now();
    let docs_str = fs::read_to_string(data_dir.join("docs.txt")).expect("read docs.txt");
    let docs: Vec<&str> = docs_str.lines().collect();
    let n_docs = docs.len();

    let mut postings: FnvMap<u64, Vec<(u32, u32)>> = FnvMap::default();
    let mut doc_lens: Vec<u32> = Vec::with_capacity(n_docs);
    let mut total_len: u64 = 0;
    let mut tf_map: FnvMap<u64, u32> = FnvMap::default();

    for (doc_id, line) in docs.iter().enumerate() {
        tf_map.clear();
        let mut dl = 0u32;
        for term in line.split(' ') {
            let h = fnv1a_bytes(term.as_bytes());
            *tf_map.entry(h).or_insert(0) += 1;
            dl += 1;
        }
        doc_lens.push(dl);
        total_len += dl as u64;
        for (&th, &tf) in &tf_map {
            postings.entry(th).or_default().push((doc_id as u32, tf));
        }
    }

    let avgdl = (total_len as f64) / (n_docs as f64);
    let mut idf: FnvMap<u64, f64> = FnvMap::default();
    for (&th, plist) in &postings {
        let df = plist.len() as f64;
        let nf = n_docs as f64;
        idf.insert(th, ((nf - df + 0.5) / (df + 0.5) + 1.0).ln());
    }

    let vecs = read_f32_le(&data_dir.join("vecs.f32"));
    assert_eq!(vecs.len(), n_docs * DIM);

    let queries_str = fs::read_to_string(data_dir.join("queries.txt")).expect("read queries.txt");
    let queries: Vec<Vec<u64>> = queries_str
        .lines()
        .map(|l| l.split(' ').map(|t| fnv1a_bytes(t.as_bytes())).collect())
        .collect();
    let qvecs = read_f32_le(&data_dir.join("qvecs.f32"));
    assert_eq!(qvecs.len(), queries.len() * DIM);

    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let (rss_load, _) = read_proc_mem_kb();

    // Pre-allocated scratch buffers (zero per-query heap churn)
    let mut bm25_scores: Vec<f64> = vec![0.0; n_docs];
    let mut bm25_touched: Vec<u32> = Vec::with_capacity(n_docs);
    let mut bm25_pairs: Vec<(u32, f64)> = Vec::with_capacity(n_docs);
    let mut dense_pairs: Vec<(u32, f32)> = Vec::with_capacity(n_docs);
    let mut rrf_map: FnvMap<u32, f64> = FnvMap::default();
    let mut rrf_pairs: Vec<(u32, f64)> = Vec::with_capacity(TOP_CANDIDATES * 2);

    let run_query = |qi: usize,
                     bm25_scores: &mut Vec<f64>,
                     bm25_touched: &mut Vec<u32>,
                     bm25_pairs: &mut Vec<(u32, f64)>,
                     dense_pairs: &mut Vec<(u32, f32)>,
                     rrf_map: &mut FnvMap<u32, f64>,
                     rrf_pairs: &mut Vec<(u32, f64)>|
     -> [u32; TOP_K] {
        // 1) BM25
        bm25_touched.clear();
        let q_hashes = &queries[qi];
        for (idx, &th) in q_hashes.iter().enumerate() {
            if q_hashes[..idx].contains(&th) {
                continue;
            }
            if let (Some(&t_idf), Some(plist)) = (idf.get(&th), postings.get(&th)) {
                for &(doc_id, tf) in plist {
                    let d = doc_id as usize;
                    if bm25_scores[d] == 0.0 {
                        bm25_touched.push(doc_id);
                    }
                    let dl = doc_lens[d] as f64;
                    let tff = tf as f64;
                    let denom = tff + K1 * (1.0 - B + B * (dl / avgdl));
                    bm25_scores[d] += t_idf * (tff * (K1 + 1.0)) / denom;
                }
            }
        }
        bm25_pairs.clear();
        for &doc_id in bm25_touched.iter() {
            let d = doc_id as usize;
            bm25_pairs.push((doc_id, bm25_scores[d]));
            bm25_scores[d] = 0.0;
        }
        let bm25_k = TOP_CANDIDATES.min(bm25_pairs.len());
        if bm25_k > 0 {
            if bm25_pairs.len() > bm25_k {
                bm25_pairs.select_nth_unstable_by(bm25_k, cmp_f64_desc_id_asc);
                bm25_pairs.truncate(bm25_k);
            }
            bm25_pairs.sort_unstable_by(cmp_f64_desc_id_asc);
        }

        // 2) Dense 384d float32 dot product
        let qv = &qvecs[qi * DIM..(qi + 1) * DIM];
        dense_pairs.clear();
        for doc_id in 0..n_docs {
            let dv = &vecs[doc_id * DIM..(doc_id + 1) * DIM];
            let mut acc = 0.0f32;
            for j in 0..DIM {
                acc += dv[j] * qv[j];
            }
            dense_pairs.push((doc_id as u32, acc));
        }
        let dense_k = TOP_CANDIDATES.min(dense_pairs.len());
        if dense_pairs.len() > dense_k {
            dense_pairs.select_nth_unstable_by(dense_k, cmp_f32_desc_id_asc);
            dense_pairs.truncate(dense_k);
        }
        dense_pairs.sort_unstable_by(cmp_f32_desc_id_asc);

        // 3) RRF Top-10
        rrf_map.clear();
        for (rank, &(doc_id, _)) in bm25_pairs.iter().enumerate() {
            *rrf_map.entry(doc_id).or_insert(0.0) += 1.0 / (RRF_K + (rank as f64 + 1.0));
        }
        for (rank, &(doc_id, _)) in dense_pairs.iter().enumerate() {
            *rrf_map.entry(doc_id).or_insert(0.0) += 1.0 / (RRF_K + (rank as f64 + 1.0));
        }
        rrf_pairs.clear();
        for (&doc_id, &score) in rrf_map.iter() {
            rrf_pairs.push((doc_id, score));
        }
        rrf_pairs.sort_unstable_by(cmp_f64_desc_id_asc);

        let mut out = [0u32; TOP_K];
        for i in 0..TOP_K.min(rrf_pairs.len()) {
            out[i] = rrf_pairs[i].0;
        }
        out
    };

    // Warmup
    for qi in 0..WARMUP {
        let r = run_query(
            qi,
            &mut bm25_scores,
            &mut bm25_touched,
            &mut bm25_pairs,
            &mut dense_pairs,
            &mut rrf_map,
            &mut rrf_pairs,
        );
        black_box(r);
    }

    let mut times_ms: Vec<f64> = Vec::with_capacity(queries.len() - WARMUP);
    let mut checksum: u64 = 0;
    let mut samples: Vec<[u32; TOP_K]> = Vec::new();

    for qi in WARMUP..queries.len() {
        let t0 = Instant::now();
        let top10 = run_query(
            qi,
            &mut bm25_scores,
            &mut bm25_touched,
            &mut bm25_pairs,
            &mut dense_pairs,
            &mut rrf_map,
            &mut rrf_pairs,
        );
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        black_box(top10);
        times_ms.push(elapsed_ms);
        for (r_idx, &doc_id) in top10.iter().enumerate() {
            let term = ((doc_id as u64) + 1)
                .wrapping_mul((r_idx as u64) + 17)
                .wrapping_mul((qi as u64) + 1);
            checksum ^= term;
        }
        if samples.len() < 5 {
            samples.push(top10);
        }
    }

    let (rss_query, hwm_peak) = read_proc_mem_kb();
    let total_ms: f64 = times_ms.iter().sum();
    times_ms.sort_by(|a, b| a.total_cmp(b));
    let n_t = times_ms.len();
    let median_ms = if n_t % 2 == 1 {
        times_ms[n_t / 2]
    } else {
        0.5 * (times_ms[n_t / 2 - 1] + times_ms[n_t / 2])
    };
    let p95_ms = times_ms[(0.95 * ((n_t - 1) as f64)) as usize];
    let p99_ms = times_ms[(0.99 * ((n_t - 1) as f64)) as usize];

    let ds_name = data_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown");

    print!(
        "{{\"lang\":\"{}\",\"dataset\":\"{}\",\"n_docs\":{},\"load_index_ms\":{:.3},\"query_median_ms\":{:.4},\"query_p95_ms\":{:.4},\"query_p99_ms\":{:.4},\"query_total_ms\":{:.3},\"rss_post_load_kb\":{},\"rss_post_query_kb\":{},\"hwm_peak_kb\":{},\"checksum\":{},\"top10_sample\":[",
        label, ds_name, n_docs, load_ms, median_ms, p95_ms, p99_ms, total_ms, rss_load, rss_query, hwm_peak, checksum
    );
    for (si, arr) in samples.iter().enumerate() {
        if si > 0 {
            print!(",");
        }
        print!("[");
        for (j, &v) in arr.iter().enumerate() {
            if j > 0 {
                print!(",");
            }
            print!("{}", v);
        }
        print!("]");
    }
    println!("]}}");
}
