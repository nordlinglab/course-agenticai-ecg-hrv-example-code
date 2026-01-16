#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Visualize ECG signal vs. target condition labels over time.

Creates dual-axis plot with:
- Left y-axis: ECG signal (mV)
- Right y-axis: Condition labels (0-5) with filled circles
                Binary stress/non-stress (1-2) with filled squares

Colors from ColorBrewer2 qualitative scale.

Options:
- Full recording: X-axis in minutes, major ticks every 10 min, minor every 1 min
- Time point mode: Plot 15 sec before/after a specific time, X-axis in seconds

Default figure size: A4 landscape with 0.5 cm margin (11.30 x 7.87 inches)
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.tools.ecg_loader import load_wesad_subject, WESAD_LABELS

# =============================================================================
# Figure size constants
# =============================================================================
# A4 landscape with 0.5 cm margin on each side
# A4: 297 x 210 mm, with 5mm margin: 287 x 200 mm = 11.30 x 7.87 inches
A4_LANDSCAPE_FIGSIZE = (11.30, 7.87)

# =============================================================================
# ColorBrewer2 Qualitative Scale (12 colors)
# =============================================================================
COLORBREWER_QUALITATIVE = [
    '#a6cee3',  # 0 - light blue
    '#1f78b4',  # 1 - blue
    '#b2df8a',  # 2 - light green
    '#33a02c',  # 3 - green
    '#fb9a99',  # 4 - light red/pink
    '#e31a1c',  # 5 - red
    '#fdbf6f',  # 6 - light orange
    '#ff7f00',  # 7 - orange
    '#cab2d6',  # 8 - light purple
    '#6a3d9a',  # 9 - purple
    '#ffff99',  # 10 - yellow
    '#b15928',  # 11 - brown
]

# Condition-specific colors
CONDITION_COLORS = {
    0: COLORBREWER_QUALITATIVE[0],   # undefined - light blue
    1: COLORBREWER_QUALITATIVE[1],   # baseline - blue
    2: COLORBREWER_QUALITATIVE[5],   # stress - red
    3: COLORBREWER_QUALITATIVE[3],   # amusement - green
    4: COLORBREWER_QUALITATIVE[8],   # meditation - light purple
    5: COLORBREWER_QUALITATIVE[11],  # other - brown
}

# Condition labels
CONDITION_NAMES = {
    0: 'Undefined/Transient',
    1: 'Baseline',
    2: 'Stress',
    3: 'Amusement',
    4: 'Meditation',
    5: 'Other (5/6/7)',
}

# Binary stress mapping
# Non-stress: baseline (1), amusement (3), meditation (4) → 1
# Stress: stress (2) → 2
# Undefined/other (0, 5, 6, 7) → needs imputation, default to 1 (non-stress)
BINARY_STRESS_MAP = {
    0: None,  # undefined - needs imputation
    1: 1,     # baseline → non-stress (1)
    2: 2,     # stress → stress (2)
    3: 1,     # amusement → non-stress (1)
    4: 1,     # meditation → non-stress (1)
    5: None,  # other - needs imputation
    6: None,
    7: None,
}


def find_stress_middle(labels: np.ndarray, fs: int) -> float:
    """Find the middle time point of the stress period.

    Args:
        labels: Array of condition labels
        fs: Sampling rate in Hz

    Returns:
        Middle time point of stress period in seconds
    """
    stress_indices = np.where(labels == 2)[0]
    if len(stress_indices) == 0:
        raise ValueError("No stress period found in labels")

    middle_idx = stress_indices[len(stress_indices) // 2]
    return middle_idx / fs


def create_ecg_condition_figure(
    subject_id: str,
    data_dir: str = "../data-group/WESAD",
    downsample: int = 10,
    figsize: tuple = None,
    output_path: str = None,
    time_point: float = None,
    time_window: float = 15.0,
):
    """
    Create visualization of ECG signal vs. condition labels.

    Args:
        subject_id: WESAD subject ID (e.g., 'S11', 'S13')
        data_dir: Path to WESAD data directory
        downsample: Plot every Nth sample (default: 10)
        figsize: Figure size in inches (default: A4 landscape with 0.5cm margin)
        output_path: Optional path to save figure (PDF format for vector graphics)
        time_point: Optional time point in seconds to center plot around
        time_window: Window size in seconds before/after time_point (default: 15.0)

    Returns:
        matplotlib.figure.Figure: The created figure
    """
    # Default to A4 landscape with 0.5 cm margin
    if figsize is None:
        figsize = A4_LANDSCAPE_FIGSIZE

    # Load data
    print(f"Loading {subject_id}...")
    subject_data = load_wesad_subject(data_dir, subject_id)

    ecg = subject_data['signal']
    labels = subject_data['labels']
    fs = subject_data['sampling_rate']

    n_samples = len(ecg)
    duration_sec = n_samples / fs

    print(f"  Duration: {duration_sec/60:.1f} minutes ({n_samples:,} samples at {fs} Hz)")

    # Handle time point mode
    is_time_point_mode = time_point is not None

    if is_time_point_mode:
        # Extract window around time point
        start_sec = max(0, time_point - time_window)
        end_sec = min(duration_sec, time_point + time_window)

        start_idx = int(start_sec * fs)
        end_idx = int(end_sec * fs)

        ecg = ecg[start_idx:end_idx]
        labels = labels[start_idx:end_idx]
        n_samples = len(ecg)

        # Time in seconds relative to start of window
        time_full = np.arange(n_samples) / fs + start_sec
        time_unit = "sec"
        print(f"  Time point mode: {start_sec:.1f}s to {end_sec:.1f}s (center: {time_point:.1f}s)")
    else:
        # Time in minutes for full recording
        time_full = np.arange(n_samples) / fs / 60
        time_unit = "min"

    # Downsample for plotting (less aggressive for time point mode)
    if is_time_point_mode:
        downsample = max(1, downsample // 5)  # Less downsampling for zoomed view

    idx = np.arange(0, n_samples, downsample)
    time_ds = time_full[idx]
    ecg_ds = ecg[idx]
    labels_ds = labels[idx]

    print(f"  Downsampled to {len(idx):,} points (every {downsample}th sample)")

    # Map labels to 0-5 range (cap at 5)
    labels_capped = np.clip(labels_ds, 0, 5)

    # Create binary stress labels on scale 1-2
    # 1 = non-stress, 2 = stress, NaN = undefined/needs imputation
    binary_stress = np.full(len(labels_ds), np.nan)
    for i, lbl in enumerate(labels_ds):
        mapped = BINARY_STRESS_MAP.get(int(lbl), None)
        if mapped is not None:
            binary_stress[i] = mapped

    # Identify imputed regions (where binary mapping is None)
    imputed_mask = np.isnan(binary_stress)

    # Imputation: Use column mean approach (matching comprehensive_comparison.py)
    binary_stress_imputed = binary_stress.copy()
    binary_stress_imputed[imputed_mask] = 1  # Impute as non-stress (1)

    # Print statistics
    unique_labels, counts = np.unique(labels_ds, return_counts=True)
    print(f"  Condition distribution: {dict(zip(unique_labels.astype(int), counts))}")
    print(f"  Imputed regions: {imputed_mask.sum()} samples ({100*imputed_mask.sum()/len(labels_ds):.1f}%)")

    # ==========================================================================
    # Create figure
    # ==========================================================================
    fig, ax1 = plt.subplots(figsize=figsize)

    # --- Left y-axis: ECG signal ---
    ecg_color = COLORBREWER_QUALITATIVE[9]  # purple for ECG
    ax1.plot(time_ds, ecg_ds, color=ecg_color, linewidth=0.3 if not is_time_point_mode else 0.8, alpha=0.8, label='ECG')
    ax1.set_xlabel(f'Time ({time_unit})', fontsize=11)
    ax1.set_ylabel('ECG Amplitude (mV)', fontsize=11, color=ecg_color)
    ax1.tick_params(axis='y', labelcolor=ecg_color)
    ax1.set_xlim(time_ds[0], time_ds[-1])

    # --- X-axis tick configuration ---
    if is_time_point_mode:
        # Time point mode: major ticks every 5 sec, minor every 0.5 sec
        ax1.xaxis.set_major_locator(MultipleLocator(5))
        ax1.xaxis.set_minor_locator(MultipleLocator(0.5))
    else:
        # Full recording: major ticks every 10 min, minor every 1 min
        ax1.xaxis.set_major_locator(MultipleLocator(10))
        ax1.xaxis.set_minor_locator(MultipleLocator(1))

    ax1.tick_params(axis='x', which='minor', length=4)
    ax1.tick_params(axis='x', which='major', length=8)

    # --- Right y-axis: Condition labels ---
    ax2 = ax1.twinx()

    # Marker density based on mode
    marker_skip = 10 if is_time_point_mode else 50

    # Plot Condition ID (0-5) with filled circles
    for cond_id in range(6):
        mask = labels_capped == cond_id
        if mask.sum() > 0:
            marker_idx = np.where(mask)[0][::marker_skip]
            ax2.scatter(
                time_ds[marker_idx],
                labels_capped[marker_idx],
                c=CONDITION_COLORS[cond_id],
                marker='o',
                s=20 if not is_time_point_mode else 40,
                alpha=0.8,
                zorder=3,
            )

    # Plot binary stress/non-stress with filled squares on scale 1-2
    non_imputed_mask = ~imputed_mask
    stress_mask = (binary_stress == 2) & non_imputed_mask
    non_stress_mask = (binary_stress == 1) & non_imputed_mask
    binary_marker_skip = marker_skip * 2

    # Plot stress (value 2) with red squares
    if stress_mask.sum() > 0:
        marker_idx = np.where(stress_mask)[0][::binary_marker_skip]
        ax2.scatter(
            time_ds[marker_idx],
            np.full(len(marker_idx), 2),
            c=COLORBREWER_QUALITATIVE[5],  # red
            marker='s',
            s=15 if not is_time_point_mode else 30,
            alpha=0.6,
            zorder=2,
        )

    # Plot non-stress (value 1) with blue squares (only where condition is NOT baseline)
    if non_stress_mask.sum() > 0:
        non_stress_non_baseline = non_stress_mask & (labels_ds != 1)
        if non_stress_non_baseline.sum() > 0:
            marker_idx = np.where(non_stress_non_baseline)[0][::binary_marker_skip]
            ax2.scatter(
                time_ds[marker_idx],
                np.full(len(marker_idx), 1),
                c=COLORBREWER_QUALITATIVE[1],  # blue
                marker='s',
                s=15 if not is_time_point_mode else 30,
                alpha=0.6,
                zorder=2,
            )

    # Plot imputed values with filled squares
    if imputed_mask.sum() > 0:
        marker_idx = np.where(imputed_mask)[0][::binary_marker_skip]
        ax2.scatter(
            time_ds[marker_idx],
            binary_stress_imputed[marker_idx],
            c=COLORBREWER_QUALITATIVE[6],  # light orange (imputed)
            marker='s',
            s=15 if not is_time_point_mode else 30,
            alpha=0.7,
            edgecolors=COLORBREWER_QUALITATIVE[7],  # orange edge
            linewidths=0.5,
            zorder=2,
        )

    ax2.set_ylabel('Condition ID / Binary Stress', fontsize=11)
    ax2.set_ylim(-0.5, 5.5)
    ax2.set_yticks([0, 1, 2, 3, 4, 5])
    ax2.set_yticklabels(['0', '1', '2', '3', '4', '5'])

    # --- Title ---
    if is_time_point_mode:
        title = (
            f'ECG Signal and Condition Labels - Subject {subject_id}\n'
            f'Time: {time_point:.1f}s ± {time_window:.1f}s, Sampling: {fs} Hz'
        )
    else:
        title = (
            f'ECG Signal and Condition Labels - Subject {subject_id}\n'
            f'Duration: {duration_sec/60:.1f} min, Sampling: {fs} Hz (plotted every {downsample}th sample)'
        )
    ax1.set_title(title, fontsize=12)

    # --- Legend ---
    legend_handles = [
        Line2D([0], [0], color=ecg_color, linewidth=2, label='ECG Signal'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=CONDITION_COLORS[0],
               markersize=7, label='0: Undefined'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=CONDITION_COLORS[1],
               markersize=7, label='1: Baseline'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=CONDITION_COLORS[2],
               markersize=7, label='2: Stress'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=CONDITION_COLORS[3],
               markersize=7, label='3: Amusement'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=CONDITION_COLORS[4],
               markersize=7, label='4: Meditation'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor=COLORBREWER_QUALITATIVE[5],
               markersize=7, label='Binary: Stress (2)'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor=COLORBREWER_QUALITATIVE[1],
               markersize=7, label='Binary: Non-stress (1)'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor=COLORBREWER_QUALITATIVE[6],
               markeredgecolor=COLORBREWER_QUALITATIVE[7], markersize=7,
               label='Imputed (default: 1)'),
    ]

    # Place legend with gap from right axis (~0.5cm gap)
    ax1.legend(handles=legend_handles, loc='upper left', bbox_to_anchor=(1.03, 1.0),
               fontsize=8, framealpha=0.9)

    plt.tight_layout()

    # Adjust right margin for legend with proper spacing from axis
    plt.subplots_adjust(right=0.82)

    # Save figure as PDF (vector graphics)
    if output_path:
        output_path = str(output_path)
        if not output_path.lower().endswith('.pdf'):
            output_path = output_path.rsplit('.', 1)[0] + '.pdf'

        fig.savefig(output_path, format='pdf', bbox_inches='tight', facecolor='white')
        print(f"  Saved to: {output_path}")

    return fig


def main():
    """Generate ECG condition plots for specified subjects."""
    import argparse

    parser = argparse.ArgumentParser(description="Visualize ECG vs condition labels")
    parser.add_argument("--data-dir", "-d", default="../data-group/WESAD",
                        help="Path to WESAD data directory")
    parser.add_argument("--subjects", "-s", nargs='+', default=['S11', 'S13'],
                        help="Subject IDs to plot")
    parser.add_argument("--output-dir", "-o", default="reports",
                        help="Output directory for figures")
    parser.add_argument("--downsample", type=int, default=10,
                        help="Plot every Nth sample")
    parser.add_argument("--time-point", "-t", type=float, default=None,
                        help="Time point in seconds to center plot (plots ±15s window)")
    parser.add_argument("--time-window", "-w", type=float, default=15.0,
                        help="Window size in seconds before/after time point (default: 15)")
    parser.add_argument("--stress-middle", action="store_true",
                        help="Automatically center on middle of stress period")
    parser.add_argument("--figsize", type=float, nargs=2, default=None,
                        help="Figure size in inches (width height). Default: A4 landscape")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    figsize = tuple(args.figsize) if args.figsize else None

    for subject_id in args.subjects:
        # Determine time point
        time_point = args.time_point

        if args.stress_middle:
            print(f"Finding stress period middle for {subject_id}...")
            subject_data = load_wesad_subject(args.data_dir, subject_id)
            time_point = find_stress_middle(subject_data['labels'], subject_data['sampling_rate'])
            print(f"  Stress middle: {time_point:.1f}s")

        # Generate output filename
        if time_point is not None:
            output_path = output_dir / f"ecg_conditions_{subject_id}_t{int(time_point)}s.pdf"
        else:
            output_path = output_dir / f"ecg_conditions_{subject_id}.pdf"

        fig = create_ecg_condition_figure(
            subject_id=subject_id,
            data_dir=args.data_dir,
            downsample=args.downsample,
            figsize=figsize,
            output_path=str(output_path),
            time_point=time_point,
            time_window=args.time_window,
        )
        plt.close(fig)

    print("\nDone!")


if __name__ == "__main__":
    main()
