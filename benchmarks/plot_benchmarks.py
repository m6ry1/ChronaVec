"""Render dark-mode Recall@10 vs. QPS benchmark chart from live ChronaVec C++20 CSV."""

from __future__ import annotations

import csv
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: plot_benchmarks.py <input.csv> <output.png>")
        sys.exit(1)

    rows = []
    with Path(sys.argv[1]).open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) for k, v in r.items()})

    efs = [int(r["ef_search"]) for r in rows]
    recalls = [r["recall_at_10"] for r in rows]
    qps = [r["qps"] for r in rows]
    bf_qps = rows[0]["bf_qps"]
    n_vecs = int(rows[0]["n_vecs"])
    dim = int(rows[0]["dim"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": "#0D1117",
        "axes.facecolor": "#161B22",
        "axes.edgecolor": "#30363D",
        "axes.labelcolor": "#C9D1D9",
        "text.color": "#F0F6FC",
        "xtick.color": "#8B949E",
        "ytick.color": "#8B949E",
        "grid.color": "#21262D",
        "font.family": "DejaVu Sans",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=180)
    fig.patch.set_facecolor("#0D1117")

    # Left: Recall@10 vs QPS Pareto curve
    ax1.plot(qps, recalls, marker="o", markersize=8, linewidth=2.6, color="#22D3EE", label="ChronaVec HNSW")
    for ef, x, y in zip(efs, qps, recalls):
        ax1.annotate(f"ef={ef}\n({y:.1f}%)", (x, y), textcoords="offset points", xytext=(0, -24 if ef == efs[0] else 10),
                     ha="center", fontsize=7.8, color="#E6EDF3", fontweight="bold")
    ax1.axvline(bf_qps, color="#F59E0B", linestyle="--", linewidth=1.8, label=f"Brute-Force ({bf_qps:,.0f} QPS)")
    ax1.set_xlabel("Query Throughput (QPS)")
    ax1.set_ylabel("Recall@10 vs. Exact Brute-Force (%)")
    ax1.set_title("HNSW Recall@10 vs. Throughput Frontier", fontsize=12, fontweight="bold", pad=12)
    ax1.grid(True, linestyle="--", alpha=0.55)
    ax1.set_ylim(min(recalls) - 10, 104)
    ax1.legend(facecolor="#0D1117", edgecolor="#30363D", fontsize=8.5, loc="lower right")

    # Right: Latency per query (microseconds)
    avg_us = [r["avg_latency_us"] for r in rows]
    bars = ax2.bar([str(e) for e in efs], avg_us, color="#A78BFA", width=0.58, edgecolor="#0D1117")
    ax2.set_xlabel("efSearch Beam Width")
    ax2.set_ylabel("Avg Query Latency (µs)")
    ax2.set_title("Per-Query Latency vs. Beam Width (efSearch)", fontsize=12, fontweight="bold", pad=12)
    ax2.grid(axis="y", linestyle="--", alpha=0.55)
    for bar, v in zip(bars, avg_us):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + max(avg_us) * 0.025, f"{v:.1f} µs",
                 ha="center", va="bottom", fontsize=8.5, color="#F3F4F6", fontweight="bold")

    fig.suptitle(f"ChronaVec Live C++20 HNSW Benchmark  •  {n_vecs:,} Vectors (dim={dim})  •  g++ 12.2 -O3",
                 fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_png = Path(sys.argv[2])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor="#0D1117", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved chart to {out_png}")


if __name__ == "__main__":
    main()
