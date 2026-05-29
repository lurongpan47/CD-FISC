#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
visualize.py
============
Generate publication-quality plots for CD-FISC predictions.

Usage:
    python3 visualize.py                  # all plots
    python3 visualize.py --compound Pd-Mn # single compound
    python3 visualize.py --top-n 10       # top 10 candidates
"""

import argparse
import json
import math
from typing import Dict, List, Tuple

try:
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("⚠️  matplotlib not found. Install with: pip3 install matplotlib")


def load_predictions(json_path: str = "examples/cd_fisc_predictions.json") -> Dict:
    """Load predictions JSON."""
    with open(json_path, "r") as f:
        return json.load(f)


def plot_field_scan(data: Dict, compound: str, output: str = None) -> None:
    """Plot Tc vs B for a single compound."""
    if not HAS_MPL:
        return
    
    records = [r for r in data["database"] if r["compound"] == compound]
    if not records:
        print(f"❌ No data for {compound}")
        return
    
    records.sort(key=lambda x: x["B_T"])
    B = [r["B_T"] for r in records]
    Tc = [r["Tc_K"] for r in records]
    mode = records[0]["mode"]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(B, Tc, 'o-', linewidth=2, markersize=6, label=f"{compound} ({mode})")
    ax.set_xlabel("Magnetic Field B (T)", fontsize=12)
    ax.set_ylabel("Critical Temperature Tc (K)", fontsize=12)
    ax.set_title(f"{compound} Field Scan (CD-FISC)", fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    if output:
        plt.savefig(output, dpi=300, bbox_inches='tight')
        print(f"✓ Saved {output}")
    else:
        plt.show()
    plt.close()


def plot_top_candidates(data: Dict, n: int = 10, output: str = None) -> None:
    """Bar chart of top N candidates by peak Tc."""
    if not HAS_MPL:
        return
    
    # Find peak Tc for each compound
    compound_peaks: Dict[str, float] = {}
    for rec in data["database"]:
        comp = rec["compound"]
        tc = rec["Tc_K"]
        if comp not in compound_peaks or tc > compound_peaks[comp]:
            compound_peaks[comp] = tc
    
    # Sort and take top N
    top = sorted(compound_peaks.items(), key=lambda x: x[1], reverse=True)[:n]
    compounds, tc_values = zip(*top)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(range(len(compounds)), tc_values, color='steelblue')
    ax.set_yticks(range(len(compounds)))
    ax.set_yticklabels(compounds)
    ax.set_xlabel("Peak Tc (K)", fontsize=12)
    ax.set_title(f"Top {n} Field-Induced SC Candidates", fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, tc_values)):
        ax.text(val + 1, i, f"{val:.1f} K", va='center', fontsize=9)
    
    if output:
        plt.savefig(output, dpi=300, bbox_inches='tight')
        print(f"✓ Saved {output}")
    else:
        plt.show()
    plt.close()


def plot_validation_traces(data: Dict, output: str = None) -> None:
    """Plot validation traces (UTe2, URhGe, CeRh2As2)."""
    if not HAS_MPL:
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # URhGe re-entrant trace
    urhge = data["validation"]["URhGe"]
    B_ur = [row[0] for row in urhge]
    Tc_ur = [row[4] for row in urhge]
    axes[0].plot(B_ur, Tc_ur, 'o-', linewidth=2, markersize=8, color='crimson', label='URhGe (FM)')
    axes[0].axvline(12, color='gray', linestyle='--', alpha=0.5, label='HR = 12 T')
    axes[0].set_xlabel("Magnetic Field B (T)", fontsize=12)
    axes[0].set_ylabel("Critical Temperature Tc (K)", fontsize=12)
    axes[0].set_title("URhGe Re-entrant Superconductivity", fontsize=13, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    
    # JP compensation dome (schematic for Pd-Mn)
    pd_mn = [r for r in data["database"] if r["compound"] == "Pd-Mn"]
    pd_mn.sort(key=lambda x: x["B_T"])
    B_pm = [r["B_T"] for r in pd_mn]
    Tc_pm = [r["Tc_K"] for r in pd_mn]
    axes[1].plot(B_pm, Tc_pm, 's-', linewidth=2, markersize=6, color='forestgreen', label='Pd-Mn (JP)')
    axes[1].set_xlabel("Magnetic Field B (T)", fontsize=12)
    axes[1].set_ylabel("Critical Temperature Tc (K)", fontsize=12)
    axes[1].set_title("Jaccarino-Peter Compensation Dome", fontsize=13, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    
    plt.tight_layout()
    if output:
        plt.savefig(output, dpi=300, bbox_inches='tight')
        print(f"✓ Saved {output}")
    else:
        plt.show()
    plt.close()


def plot_mode_comparison(data: Dict, output: str = None) -> None:
    """Compare Tc distributions across field-modification modes."""
    if not HAS_MPL:
        return
    
    modes = {}
    for rec in data["database"]:
        mode = rec["mode"]
        tc = rec["Tc_K"]
        if mode not in modes:
            modes[mode] = []
        modes[mode].append(tc)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    positions = []
    labels = []
    data_to_plot = []
    
    for i, (mode, tc_list) in enumerate(sorted(modes.items())):
        positions.append(i + 1)
        labels.append(f"{mode}\n(n={len(tc_list)})")
        data_to_plot.append(tc_list)
    
    bp = ax.boxplot(data_to_plot, positions=positions, widths=0.6, patch_artist=True,
                    showfliers=False, medianprops=dict(color='red', linewidth=2))
    
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
    
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Critical Temperature Tc (K)", fontsize=12)
    ax.set_title("Tc Distribution by Field-Modification Mode", fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    if output:
        plt.savefig(output, dpi=300, bbox_inches='tight')
        print(f"✓ Saved {output}")
    else:
        plt.show()
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Visualize CD-FISC predictions")
    parser.add_argument("--json", default="examples/cd_fisc_predictions.json",
                        help="Path to predictions JSON")
    parser.add_argument("--compound", help="Plot field scan for a single compound (e.g., Pd-Mn)")
    parser.add_argument("--top-n", type=int, default=10, help="Number of top candidates to plot")
    parser.add_argument("--validation", action="store_true", help="Plot validation traces")
    parser.add_argument("--mode-compare", action="store_true", help="Compare modes")
    parser.add_argument("--all", action="store_true", help="Generate all plots")
    parser.add_argument("--outdir", default="figures", help="Output directory for plots")
    args = parser.parse_args()
    
    if not HAS_MPL:
        print("❌ matplotlib is required for visualization")
        print("Install with: pip3 install matplotlib")
        return
    
    import os
    os.makedirs(args.outdir, exist_ok=True)
    
    data = load_predictions(args.json)
    
    if args.compound:
        plot_field_scan(data, args.compound, f"{args.outdir}/{args.compound}_field_scan.png")
    
    if args.top_n or args.all:
        plot_top_candidates(data, args.top_n, f"{args.outdir}/top_{args.top_n}_candidates.png")
    
    if args.validation or args.all:
        plot_validation_traces(data, f"{args.outdir}/validation_traces.png")
    
    if args.mode_compare or args.all:
        plot_mode_comparison(data, f"{args.outdir}/mode_comparison.png")
    
    if not any([args.compound, args.top_n, args.validation, args.mode_compare, args.all]):
        print("No plot option specified. Use --help for options.")


if __name__ == "__main__":
    main()
