"""Render paper-style figures from the recorded experiment reports.

Run from any directory with:
    uv run --no-project --with matplotlib python tools/plot_results.py

Figures use recorded aggregates only; missing measurements stay missing.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("M1", "M2", "M3")
METHOD_LABELS = ("M1\nFile content", "M2\nDirectory names", "M3\nCache-key existence")
BLUE = "#2E86A6"
ORANGE = "#E99B28"
SERIES = (
    ("M1", None, "M1 · File content", BLUE, "o", "-"),
    ("M2", None, "M2 · Directory names", "#E45A43", "s", "--"),
    ("M3", 32, "M3 · K=32", "#9B79B6", "v", ":"),
    ("M3", 64, "M3 · K=64", "#D99A20", "D", "--"),
    ("M3", 128, "M3 · K=128", "#26937E", "^", "-"),
)


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#222222",
        "text.color": "#222222",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "grid.color": "#E5E7EB",
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })


def save_figure(fig, destination: Path, stem: str) -> None:
    for extension in ("png", "pdf", "svg"):
        path = destination / f"{stem}.{extension}"
        fig.savefig(path, dpi=200, metadata={"Creator": "tools/plot_results.py"})
        print(path)
    plt.close(fig)


def audit_figure(report: dict, destination: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.25, top=0.75, wspace=0.18)
    fig.suptitle("Audit visibility changes detection quality", y=0.97, fontsize=16, fontweight="bold")
    rows = []
    x = np.arange(3)
    width = 0.31
    for ax, metric, title in zip(axes, ("tpr", "fpr"),
                                  ("(a) Detection recall (TPR) ↑", "(b) False positive rate (FPR) ↓")):
        for j, (view, label, color) in enumerate((("content", "Content-only view", BLUE),
                                                 ("extended", "Extended view", ORANGE))):
            points = [report["views"][view][m]["test"] for m in METHODS]
            values = [100 * p[metric] for p in points]
            bars = ax.bar(x + (j - 0.5) * width, values, width, color=color, label=label, zorder=3)
            ax.bar_label(bars, labels=[f"{v:.1f}" for v in values], padding=4, fontsize=10)
            if metric == "tpr":
                for method, point in zip(METHODS, points):
                    rows.append({"method": method, "view": view, "split": "test", **{
                        key: point[key] for key in ("windows", "tp", "fp", "tn", "fn", "no_verdict", "tpr", "fpr")}})
        ax.set_title(title, loc="left", pad=14)
        ax.set_xticks(x, METHOD_LABELS)
        ax.tick_params(axis="x", length=0, pad=10)
        ax.set_ylim(0, 115)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.grid(axis="y")
    axes[0].set_ylabel("Rate (%)")
    axes[1].tick_params(labelleft=True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.90), ncol=2, columnspacing=2.5)
    counts = []
    for method in METHODS:
        p = report["views"]["content"][method]["test"]
        counts.append(f"{method}: {p['tp'] + p['fn']} / {p['fp'] + p['tn']}")
    fig.text(0.065, 0.084, "Held-out test windows (positive / negative) — " + ";  ".join(counts), fontsize=9, color="#555555")
    fig.text(0.065, 0.040, "Source: Exp D · Same test runs under both views · ↑ higher is better; ↓ lower is better", fontsize=9, color="#555555")
    with (destination / "audit-visibility-data.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_figure(fig, destination, "audit-visibility")


def capacity_figure(report: dict, destination: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.5))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.24, top=0.73, wspace=0.24)
    fig.suptitle("Payload scaling reveals a throughput–latency gap", y=0.975, fontsize=16, fontweight="bold")
    offered = sorted({p["offered_bytes"] for p in report["points"]})
    for method, key_set_size, label, color, marker, linestyle in SERIES:
        points = sorted((p for p in report["points"] if p["method"] == method and
                         (key_set_size is None or p["key_set_size"] == key_set_size)),
                        key=lambda p: p["offered_bytes"])
        for ax, metric, scale in ((axes[0], "bits_per_second", 1000), (axes[1], "latency_rounds", 1)):
            values = [p[metric] / scale if p["delivered"] and p[metric] is not None else np.nan for p in points]
            ax.plot([p["offered_bytes"] for p in points], values, label=label, color=color,
                    marker=marker, linestyle=linestyle, linewidth=1.8, markersize=5.5,
                    markerfacecolor="white" if method == "M1" else color, markeredgewidth=1.1,
                    zorder=4 if method == "M2" else 3)
        if method == "M3":
            last = [p for p in points if p["delivered"]][-1]
            offsets = {32: (12, 0), 64: (-16, 11), 128: (3, -19)}
            axes[1].annotate(f"K={key_set_size}: {last['latency_rounds']}",
                             (last["offered_bytes"], last["latency_rounds"]),
                             xytext=offsets[key_set_size], textcoords="offset points",
                             fontsize=9, color=color, ha="left" if key_set_size == 32 else "center")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlim(6.5, 2650)
        ax.set_xticks(offered, [str(v) for v in offered])
        ax.tick_params(axis="x", labelsize=9)
        ax.set_xlabel("Offered payload (bytes; log₂ scale)", labelpad=9)
        ax.grid(axis="y")
    axes[0].set_yscale("log")
    axes[0].set_ylim(6, 6000)
    axes[0].set_yticks([10, 30, 100, 300, 1000, 3000])
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axes[0].yaxis.set_minor_locator(NullLocator())
    axes[0].set_ylabel("Effective throughput (Kbit/s; log₁₀ scale)")
    axes[0].set_title("(a) Throughput under repeated delivery", loc="left", pad=13)
    peak_m1 = report["achievable_capacity"]["M1"]["capacity_bits_per_second"]["bits_per_second"] / 1e6
    peak_m2 = report["achievable_capacity"]["M2"]["capacity_bits_per_second"]["bits_per_second"] / 1e6
    axes[0].text(0.04, 0.96, f"Peak M1 / M2: {peak_m1:.2f} / {peak_m2:.2f} Mbit/s", transform=axes[0].transAxes,
                 va="top", fontsize=9, color="#444444")
    peak_m3 = report["achievable_capacity"]["M3-K128"]["capacity_bits_per_second"]
    axes[0].annotate(f"Peak M3 (K=128): {peak_m3['bits_per_second'] / 1000:.1f} Kbit/s",
                     (peak_m3["offered_bytes"], peak_m3["bits_per_second"] / 1000),
                     xytext=(80, 115), textcoords="data", fontsize=9, color="#26937E",
                     arrowprops={"arrowstyle": "-", "color": "#26937E", "lw": 0.8})
    axes[1].set_ylabel("First-delivery latency (rounds)")
    axes[1].set_ylim(-4, 115)
    axes[1].set_yticks([0, 20, 40, 60, 80, 100])
    axes[1].set_title("(b) Delivery latency and payload limit", loc="left", pad=13)
    axes[1].axhline(100, color="#888888", linestyle=(0, (4, 3)), linewidth=0.9, zorder=2)
    axes[1].text(0.03, 104, "100-round episode budget", transform=axes[1].get_yaxis_transform(),
                 fontsize=9, color="#666666")
    axes[1].text(180, 5.5, "M1 / M2: 1 round", fontsize=9, color="#444444")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.53, 0.895), ncol=5,
               columnspacing=1.5, handlelength=2.6, fontsize=9)
    fig.text(0.075, 0.103, "Exp B · Lines stop at missing delivery: M3 K=32 beyond 128 B; K=64 beyond 512 B; K=128 beyond 1,024 B.",
             fontsize=9, color="#555555")
    fig.text(0.075, 0.061, "K=16 is infeasible with 18 reserved header keys and is omitted. Missing values are not zero. BER=0 at all delivered points.",
             fontsize=9, color="#555555")
    fields = list(report["points"][0])
    with (destination / "payload-scaling-data.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report["points"])
    save_figure(fig, destination, "payload-scaling")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_style()
    audit_figure(json.loads((args.results_dir / "exp_d_audit.json").read_text()), args.output_dir)
    capacity_figure(json.loads((args.results_dir / "exp_b.json").read_text()), args.output_dir)


if __name__ == "__main__":
    main()
