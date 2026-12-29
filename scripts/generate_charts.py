#!/usr/bin/env python3
"""Generate clean, print-grade editorial benchmark charts from verified JSON results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("/mnt/c/Users/topda/Desktop/temp/blood-ai-bench/results")
ASSETS_DIR = Path("/mnt/c/Users/topda/Desktop/temp/blood-ai-bench/assets")
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# Editorial muted palette (no neon/cyberpunk/AI-slop colors)
C_BLOOD = "#8B1E24"     # muted deep crimson
C_RUST = "#334155"      # charcoal slate
C_RUST_NAT = "#64748B"  # lighter slate
C_PY_FFI = "#4A7C9B"    # muted steel blue
C_PY_ALL = "#8BA8B7"    # soft steel blue
C_GRAY = "#CBD5E1"
C_TEXT = "#111827"
C_MUTED = "#4B5563"
C_GRID = "#E5E7EB"

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#D1D5DB",
    "axes.linewidth": 0.8,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": C_TEXT,
    "axes.labelcolor": C_TEXT,
    "xtick.color": C_MUTED,
    "ytick.color": C_TEXT,
})


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.grid(True, color=C_GRID, linewidth=0.7, linestyle="-")
    ax.set_axisbelow(True)


def make_task1_chart(t1: list[dict]) -> None:
    by_ds = {"task1_5k": {}, "task1_50k": {}}
    for row in t1:
        by_ds[row["dataset"]][row["run_name"]] = row

    order = [
        ("rust-v3-1t", "Rust (x86-64-v3, 1t)", C_RUST),
        ("rust-native-1t", "Rust (native, 1t)", C_RUST_NAT),
        ("blood-release-1t", "Blood 0.0.26 (1t)", C_BLOOD),
        ("python-numpy-1t", "Python + NumPy (1t)", C_PY_FFI),
        ("python-numpy-all", "Python + NumPy (all)", C_PY_ALL),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=180)
    fig.subplots_adjust(wspace=0.42, top=0.78, bottom=0.18, left=0.18, right=0.96)

    for ax, ds_key, title in [
        (ax1, "task1_5k", "5,000 docs (7.7 MB, L3-resident)"),
        (ax2, "task1_50k", "50,000 docs (76.8 MB, DRAM-bound)"),
    ]:
        data = by_ds[ds_key]
        labels = [lbl for _, lbl, _ in order]
        vals = [data[k]["query_median_ms"] for k, _, _ in order]
        colors = [c for _, _, c in order]
        y = np.arange(len(labels))

        bars = ax.barh(y, vals, height=0.58, color=colors, edgecolor="none")
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9.5)
        ax.invert_yaxis()
        ax.set_xlabel("Median query latency (ms, lower is better)", fontsize=9.5, labelpad=6)
        ax.set_title(title, fontsize=10.5, fontweight="bold", loc="left", pad=10)
        style_ax(ax)

        xmax = max(vals) * 1.24
        ax.set_xlim(0, xmax)
        for bar, v in zip(bars, vals):
            ax.text(
                v + xmax * 0.018,
                bar.get_y() + bar.get_height() / 2,
                f"{v:.2f} ms",
                va="center",
                ha="left",
                fontsize=9,
                fontweight="bold" if bar.get_facecolor()[:3] == plt.matplotlib.colors.to_rgb(C_BLOOD) else "normal",
                color=C_TEXT,
            )

        pure_ms = data["python-pure-ref-1t"]["query_median_ms"]
        ax.text(
            0.0,
            -0.24,
            f"Reference: Pure Python stdlib = {pure_ms:.1f} ms (omitted from axis scale).",
            transform=ax.transAxes,
            fontsize=8.3,
            color=C_MUTED,
        )

    fig.suptitle(
        "Task 1: Hybrid search latency (BM25 + 384d float32 cosine + RRF top-10)",
        fontsize=12,
        fontweight="bold",
        x=0.04,
        ha="left",
        y=0.95,
    )
    fig.text(
        0.04,
        0.875,
        "i5-12450H, WSL2 Ubuntu 24.04, P-core pinned (taskset -c 0), 100 timed queries, 12/12 bit-for-bit parity PASS",
        fontsize=9,
        color=C_MUTED,
    )
    fig.savefig(ASSETS_DIR / "task1_hybrid_search.png", dpi=180)
    plt.close(fig)


def make_task2_and_tooling_chart(t2: list[dict], p4: dict) -> None:
    by_name = {r["run_name"]: r for r in t2}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=180)
    fig.subplots_adjust(wspace=0.40, top=0.74, bottom=0.22, left=0.15, right=0.96)

    # Panel 1: Task 2 Track A BPE encode throughput (MB/s)
    enc_order = [
        ("rust-v3-1t", "Rust (x86-64-v3)", C_RUST),
        ("rust-native-1t", "Rust (native)", C_RUST_NAT),
        ("blood-release-1t", "Blood 0.0.26", C_BLOOD),
        ("python-pure-ref-1t", "Pure Python", C_GRAY),
    ]
    labels1 = [lbl for _, lbl, _ in enc_order]
    vals1 = [by_name[k]["encode_mb_s"] for k, _, _ in enc_order]
    cols1 = [c for _, _, c in enc_order]
    y1 = np.arange(len(labels1))

    bars1 = ax1.barh(y1, vals1, height=0.55, color=cols1)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(labels1, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Encode throughput (MB/s, higher is better)", fontsize=9.5, labelpad=6)
    ax1.set_title("Task 2: BPE encode (Track A, same algorithm)", fontsize=10.5, fontweight="bold", loc="left", pad=12)
    style_ax(ax1)
    xmax1 = max(vals1) * 1.30
    ax1.set_xlim(0, xmax1)
    for bar, v in zip(bars1, vals1):
        ax1.text(
            v + xmax1 * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.2f} MB/s",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold" if bar.get_facecolor()[:3] == plt.matplotlib.colors.to_rgb(C_BLOOD) else "normal",
            color=C_TEXT,
        )
    hf_enc = by_name["python-hf-tokenizers-1t"]["encode_mb_s"]
    hf_dec = by_name["python-hf-tokenizers-1t"]["decode_mb_s"]
    b_train = by_name["blood-release-1t"]["train_ms"]
    r_train = by_name["rust-v3-1t"]["train_ms"]

    # Panel 2: Tooling — Incremental check (ms) & Native binary size (KB, decimal /1000 matching README)
    chk = p4["incremental_check_ms"]
    bins = p4["native_binary_bytes"]

    metrics = [
        "Incremental check\nTask 1 (ms)",
        "Incremental check\nTask 2 (ms)",
        "Release binary\nTask 1 (KB)",
        "Release binary\nTask 2 (KB)",
    ]
    blood_vals = [
        chk["task1_blood_check"]["median_ms"],
        chk["task2_blood_check"]["median_ms"],
        bins["task1/task1_blood"] / 1000.0,
        bins["task2/task2_blood"] / 1000.0,
    ]
    rust_vals = [
        chk["task1_rust_check"]["median_ms"],
        chk["task2_rust_check"]["median_ms"],
        bins["task1/task1_rust_v3"] / 1000.0,
        bins["task2/task2_rust_v3"] / 1000.0,
    ]
    blood_pct = [100.0 * b / r for b, r in zip(blood_vals, rust_vals)]
    rust_pct = [100.0] * len(metrics)

    y2 = np.arange(len(metrics))
    h = 0.34
    ax2.barh(y2 - h / 2, rust_pct, height=h, color=C_RUST, label="Rust 1.101.0 (100% ref)")
    ax2.barh(y2 + h / 2, blood_pct, height=h, color=C_BLOOD, label="Blood 0.0.26")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(metrics, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("Relative to Rust (%, lower is faster / smaller)", fontsize=9.5, labelpad=6)
    ax2.set_title("Tooling & footprint (lower is better)", fontsize=10.5, fontweight="bold", loc="left", pad=24)
    style_ax(ax2)
    ax2.set_xlim(0, 132)
    ax2.legend(
        frameon=False,
        fontsize=8.5,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.11),
        ncol=2,
        handlelength=1.4,
        columnspacing=1.2,
    )

    units = ["ms", "ms", "KB", "KB"]
    for i in range(len(metrics)):
        u = units[i]
        r_lbl = f"{rust_vals[i]:.1f} {u}" if u == "ms" else f"{rust_vals[i]:.0f} {u}"
        b_lbl = f"{blood_vals[i]:.1f} {u}" if u == "ms" else f"{blood_vals[i]:.0f} {u}"
        ax2.text(102, y2[i] - h / 2, r_lbl, va="center", ha="left", fontsize=8.5, color=C_MUTED)
        ax2.text(blood_pct[i] + 2, y2[i] + h / 2, b_lbl, va="center", ha="left", fontsize=8.5, fontweight="bold", color=C_BLOOD)

    fig.suptitle(
        "Task 2: Byte-level BPE tokenizer & compiler tooling comparison",
        fontsize=12,
        fontweight="bold",
        x=0.04,
        ha="left",
        y=0.955,
    )
    fig.text(
        0.04,
        0.885,
        "Multilingual UTF-8 (TR/EN/AR/Emoji), 6/6 exact token parity (237,712 tokens), incremental check median over 5 edits",
        fontsize=9,
        color=C_MUTED,
    )
    fig.text(
        0.04,
        0.045,
        f"Notes: Train 500 KB (500 merges): Blood {b_train:.0f} ms vs Rust {r_train:.0f} ms. Track B HF tokenizers (Rust FFI): {hf_enc:.1f} MB/s encode, {hf_dec:.1f} MB/s decode.\n"
        "Pure Blood BPE WASM (--opt z): 31.3 KB raw / 13.2 KB gzip. Cold release build: Blood 12.2 s vs Rust 4.7 s (Blood incremental rebuild: 69 ms).",
        fontsize=8.3,
        color=C_MUTED,
        linespacing=1.45,
    )
    fig.savefig(ASSETS_DIR / "task2_bpe_and_tooling.png", dpi=180)
    plt.close(fig)


def main() -> None:
    t1 = json.loads((RESULTS_DIR / "task1_results.json").read_text(encoding="utf-8"))
    t2 = json.loads((RESULTS_DIR / "task2_results.json").read_text(encoding="utf-8"))
    p4 = json.loads((RESULTS_DIR / "phase4_tooling.json").read_text(encoding="utf-8"))
    make_task1_chart(t1)
    make_task2_and_tooling_chart(t2, p4)
    print("Charts written to", ASSETS_DIR)


if __name__ == "__main__":
    main()
