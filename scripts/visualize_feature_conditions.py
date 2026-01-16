#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Visualize HRV features vs. target condition labels over time for subject pairs.

Creates dual-axis plot with:
- Left y-axis: Two HRV features (different colors)
- Right y-axis: Condition labels for both subjects (2nd subject shifted +0.5)
               Binary stress/non-stress with filled squares
               Imputed values with orange squares

Colors from ColorBrewer2 qualitative scale.

Options:
- Full recording: X-axis in minutes, major ticks every 10 min, minor every 1 min
- Time point mode: Plot 15 sec before/after a specific time, X-axis in seconds
- Subject pair: One solid line, one dashed line (same markers)
- Feature pair: Two different HRV features with different colors

Default figure size: A4 landscape with 0.5 cm margin (11.30 x 7.87 inches)
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.tools.ecg_loader import load_wesad_subject, WESAD_LABELS
from src.tools.signal_processor import process_signal
from src.tools.extended_features import extract_extended_features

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

# Feature colors (for left axis)
FEATURE_COLORS = [
    COLORBREWER_QUALITATIVE[9],   # purple - feature 1
    COLORBREWER_QUALITATIVE[7],   # orange - feature 2
]

# Binary stress mapping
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

# Available features
AVAILABLE_FEATURES = [
    'mean_rr', 'sdnn', 'rmssd', 'pnn50', 'mean_hr', 'std_hr',
    'cv_rr', 'range_rr', 'median_rr', 'iqr_rr',
    'vlf_power', 'lf_power', 'hf_power', 'lf_hf_ratio', 'lf_nu', 'hf_nu',
    'sd1', 'sd2', 'sd_ratio', 'sample_entropy'
]


def find_stress_middle(labels: np.ndarray, fs: int) -> float:
    """Find the middle time point of the stress period."""
    stress_indices = np.where(labels == 2)[0]
    if len(stress_indices) == 0:
        raise ValueError("No stress period found in labels")
    middle_idx = stress_indices[len(stress_indices) // 2]
    return middle_idx / fs


def extract_features_windowed(
    ecg: np.ndarray,
    labels: np.ndarray,
    fs: int,
    window_sec: float = 30.0,
    stride_sec: float = 15.0,
) -> tuple:
    """
    Extract HRV features using sliding windows.

    Args:
        ecg: ECG signal array
        labels: Condition labels array
        fs: Sampling rate
        window_sec: Window size in seconds
        stride_sec: Stride between windows in seconds

    Returns:
        tuple: (times, features_dict, labels_at_window_center, binary_stress, imputed_mask)
    """
    n_samples = len(ecg)
    window_samples = int(window_sec * fs)
    stride_samples = int(stride_sec * fs)

    times = []
    all_features = {f: [] for f in AVAILABLE_FEATURES}
    window_labels = []
    binary_stress = []
    imputed_mask = []

    for start in range(0, n_samples - window_samples + 1, stride_samples):
        end = start + window_samples
        center = start + window_samples // 2

        # Extract window
        ecg_window = ecg[start:end]
        center_label = labels[center]

        # Binary stress mapping
        mapped = BINARY_STRESS_MAP.get(int(center_label), None)
        if mapped is not None:
            binary_stress.append(mapped)
            imputed_mask.append(False)
        else:
            binary_stress.append(1)  # Impute as non-stress
            imputed_mask.append(True)

        # Process signal to get RR intervals
        ecg_data = {'signal': ecg_window, 'sampling_rate': fs}
        try:
            processed = process_signal(ecg_data)
            rr_intervals = processed.get('rr_intervals', np.array([]))

            if len(rr_intervals) >= 10:
                features = extract_extended_features(rr_intervals, fs=fs)
            else:
                features = {f: np.nan for f in AVAILABLE_FEATURES}
        except Exception:
            features = {f: np.nan for f in AVAILABLE_FEATURES}

        times.append(center / fs)  # Time in seconds

        for f in AVAILABLE_FEATURES:
            all_features[f].append(features.get(f, np.nan))

        window_labels.append(center_label)

    # Convert to arrays
    times = np.array(times)
    for f in AVAILABLE_FEATURES:
        all_features[f] = np.array(all_features[f])
    window_labels = np.array(window_labels)
    binary_stress = np.array(binary_stress)
    imputed_mask = np.array(imputed_mask)

    return times, all_features, window_labels, binary_stress, imputed_mask


def create_feature_condition_figure(
    subject_ids: list,
    feature_names: list,
    data_dir: str = "../data-group/WESAD",
    figsize: tuple = None,
    output_path: str = None,
    time_point: float = None,
    time_window: float = 15.0,
    window_sec: float = 30.0,
    stride_sec: float = 15.0,
):
    """
    Create visualization of HRV features vs. condition labels for subject pairs.

    Args:
        subject_ids: List of 1-2 subject IDs (e.g., ['S7', 'S13'])
        feature_names: List of 1-2 feature names (e.g., ['sdnn', 'rmssd'])
        data_dir: Path to WESAD data directory
        figsize: Figure size in inches (default: A4 landscape with 0.5cm margin)
        output_path: Optional path to save figure (PDF format)
        time_point: Optional time point in seconds to center plot around
        time_window: Window size in seconds before/after time_point
        window_sec: Window size for feature extraction in seconds
        stride_sec: Stride for feature extraction in seconds

    Returns:
        matplotlib.figure.Figure: The created figure
    """
    # Default to A4 landscape with 0.5 cm margin
    if figsize is None:
        figsize = A4_LANDSCAPE_FIGSIZE

    # Validate inputs
    if len(subject_ids) < 1 or len(subject_ids) > 2:
        raise ValueError("Provide 1 or 2 subject IDs")
    if len(feature_names) < 1 or len(feature_names) > 2:
        raise ValueError("Provide 1 or 2 feature names")

    for f in feature_names:
        if f not in AVAILABLE_FEATURES:
            raise ValueError(f"Unknown feature: {f}. Available: {AVAILABLE_FEATURES}")

    is_time_point_mode = time_point is not None

    # Load and process data for each subject
    subject_data_list = []

    for subject_id in subject_ids:
        print(f"Loading {subject_id}...")
        subject_data = load_wesad_subject(data_dir, subject_id)

        ecg = subject_data['signal']
        labels = subject_data['labels']
        fs = subject_data['sampling_rate']

        n_samples = len(ecg)
        duration_sec = n_samples / fs

        print(f"  Duration: {duration_sec/60:.1f} minutes")

        # Handle time point mode - extract window first
        if is_time_point_mode:
            start_sec = max(0, time_point - time_window)
            end_sec = min(duration_sec, time_point + time_window)
            start_idx = int(start_sec * fs)
            end_idx = int(end_sec * fs)

            ecg = ecg[start_idx:end_idx]
            labels = labels[start_idx:end_idx]
            time_offset = start_sec
        else:
            time_offset = 0

        # Extract features with sliding windows
        print(f"  Extracting features (window={window_sec}s, stride={stride_sec}s)...")
        times, features_dict, window_labels, binary_stress, imputed_mask = extract_features_windowed(
            ecg, labels, fs, window_sec, stride_sec
        )

        # Adjust times with offset
        times = times + time_offset

        subject_data_list.append({
            'subject_id': subject_id,
            'times': times,
            'features': features_dict,
            'labels': window_labels,
            'binary_stress': binary_stress,
            'imputed_mask': imputed_mask,
            'fs': fs,
        })

        print(f"  Extracted {len(times)} feature windows")

    # ==========================================================================
    # Create figure
    # ==========================================================================
    fig, ax1 = plt.subplots(figsize=figsize)

    # --- Time unit ---
    if is_time_point_mode:
        time_unit = "sec"
    else:
        time_unit = "min"
        for sd in subject_data_list:
            sd['times'] = sd['times'] / 60

    # --- Left y-axis: Features ---
    line_styles = ['-', '--']  # Solid for first subject, dashed for second

    for subj_idx, sd in enumerate(subject_data_list):
        subject_id = sd['subject_id']
        times = sd['times']
        line_style = line_styles[subj_idx]

        for feat_idx, feat_name in enumerate(feature_names):
            feat_values = sd['features'][feat_name]
            color = FEATURE_COLORS[feat_idx]

            label = f"{feat_name} ({subject_id})"
            ax1.plot(times, feat_values, color=color, linestyle=line_style,
                     linewidth=1.5, alpha=0.8, label=label)

    ax1.set_xlabel(f'Time ({time_unit})', fontsize=11)

    # Y-axis label based on features
    if len(feature_names) == 1:
        ax1.set_ylabel(feature_names[0], fontsize=11, color=FEATURE_COLORS[0])
        ax1.tick_params(axis='y', labelcolor=FEATURE_COLORS[0])
    else:
        ax1.set_ylabel(f'{feature_names[0]} / {feature_names[1]}', fontsize=11)

    # Set x limits
    all_times = np.concatenate([sd['times'] for sd in subject_data_list])
    ax1.set_xlim(np.min(all_times), np.max(all_times))

    # --- X-axis tick configuration ---
    if is_time_point_mode:
        ax1.xaxis.set_major_locator(MultipleLocator(5))
        ax1.xaxis.set_minor_locator(MultipleLocator(0.5))
    else:
        ax1.xaxis.set_major_locator(MultipleLocator(10))
        ax1.xaxis.set_minor_locator(MultipleLocator(1))

    ax1.tick_params(axis='x', which='minor', length=4)
    ax1.tick_params(axis='x', which='major', length=8)

    # --- Right y-axis: Condition labels ---
    ax2 = ax1.twinx()

    n_subjects = len(subject_ids)

    # Plot condition labels with vertical offset for second subject
    # Use circles for condition IDs (same marker for both subjects)
    for subj_idx, sd in enumerate(subject_data_list):
        subject_id = sd['subject_id']
        times = sd['times']
        labels = sd['labels']
        binary_stress = sd['binary_stress']
        imputed_mask = sd['imputed_mask']
        y_offset = subj_idx * 0.5  # 0 for first subject, 0.5 for second

        # Cap labels at 5
        labels_capped = np.clip(labels, 0, 5)

        # Plot each condition with circles (same marker for both subjects)
        for cond_id in range(6):
            mask = labels_capped == cond_id
            if mask.sum() > 0:
                y_values = labels_capped[mask] + y_offset
                ax2.scatter(
                    times[mask],
                    y_values,
                    c=CONDITION_COLORS[cond_id],
                    marker='o',
                    s=25,
                    alpha=0.7,
                    zorder=3,
                )

        # Plot binary stress/non-stress with filled squares
        non_imputed = ~imputed_mask
        stress_mask = (binary_stress == 2) & non_imputed
        non_stress_mask = (binary_stress == 1) & non_imputed & (labels_capped != 1)

        # Stress squares (at y=2)
        if stress_mask.sum() > 0:
            ax2.scatter(
                times[stress_mask],
                np.full(stress_mask.sum(), 2 + y_offset),
                c=COLORBREWER_QUALITATIVE[5],  # red
                marker='s',
                s=20,
                alpha=0.6,
                zorder=2,
            )

        # Non-stress squares (at y=1, only where not baseline)
        if non_stress_mask.sum() > 0:
            ax2.scatter(
                times[non_stress_mask],
                np.full(non_stress_mask.sum(), 1 + y_offset),
                c=COLORBREWER_QUALITATIVE[1],  # blue
                marker='s',
                s=20,
                alpha=0.6,
                zorder=2,
            )

        # Imputed values with orange squares
        if imputed_mask.sum() > 0:
            ax2.scatter(
                times[imputed_mask],
                binary_stress[imputed_mask] + y_offset,
                c=COLORBREWER_QUALITATIVE[6],  # light orange
                marker='s',
                s=20,
                alpha=0.7,
                edgecolors=COLORBREWER_QUALITATIVE[7],
                linewidths=0.5,
                zorder=2,
            )

    ax2.set_ylabel('Condition ID / Binary Stress', fontsize=11)

    # Adjust y-axis for offset labels
    if n_subjects == 2:
        ax2.set_ylim(-0.5, 6.0)
        # Labels in order: 0 S7, 0 S13, 1 S7, 1 S13, ...
        y_ticks = []
        y_labels = []
        for cond_id in range(6):
            for subj_idx, subject_id in enumerate(subject_ids):
                y_val = cond_id + subj_idx * 0.5
                y_ticks.append(y_val)
                y_labels.append(f'{cond_id} {subject_id}')

        ax2.set_yticks(y_ticks)
        ax2.set_yticklabels(y_labels, fontsize=7)
    else:
        ax2.set_ylim(-0.5, 5.5)
        ax2.set_yticks([0, 1, 2, 3, 4, 5])
        ax2.set_yticklabels(['0', '1', '2', '3', '4', '5'])

    # --- Title ---
    subj_str = ' vs '.join(subject_ids)
    feat_str = ' & '.join(feature_names)
    if is_time_point_mode:
        title = (
            f'HRV Features ({feat_str}) - {subj_str}\n'
            f'Time: {time_point:.1f}s ± {time_window:.1f}s, Window: {window_sec}s'
        )
    else:
        title = (
            f'HRV Features ({feat_str}) - {subj_str}\n'
            f'Window: {window_sec}s, Stride: {stride_sec}s'
        )
    ax1.set_title(title, fontsize=12)

    # --- Legend ---
    legend_handles = []

    # Feature lines
    for feat_idx, feat_name in enumerate(feature_names):
        for subj_idx, subject_id in enumerate(subject_ids):
            line_style = line_styles[subj_idx]
            legend_handles.append(
                Line2D([0], [0], color=FEATURE_COLORS[feat_idx],
                       linestyle=line_style, linewidth=2,
                       label=f'{feat_name} ({subject_id})')
            )

    # Condition markers
    for cond_id in range(6):
        legend_handles.append(
            Line2D([0], [0], marker='o', color='w',
                   markerfacecolor=CONDITION_COLORS[cond_id],
                   markersize=7, label=f'{cond_id}: {CONDITION_NAMES[cond_id]}')
        )

    # Binary stress markers
    legend_handles.append(
        Line2D([0], [0], marker='s', color='w',
               markerfacecolor=COLORBREWER_QUALITATIVE[5],
               markersize=7, label='Binary: Stress (2)')
    )
    legend_handles.append(
        Line2D([0], [0], marker='s', color='w',
               markerfacecolor=COLORBREWER_QUALITATIVE[1],
               markersize=7, label='Binary: Non-stress (1)')
    )
    legend_handles.append(
        Line2D([0], [0], marker='s', color='w',
               markerfacecolor=COLORBREWER_QUALITATIVE[6],
               markeredgecolor=COLORBREWER_QUALITATIVE[7],
               markersize=7, label='Imputed (default: 1)')
    )

    # Place legend with gap from right axis (~0.5cm gap)
    # Right axis has 12 tick labels (6 conditions × 2 subjects), need extra offset
    ax1.legend(handles=legend_handles, loc='upper left', bbox_to_anchor=(1.12, 1.0),
               fontsize=7, framealpha=0.9)

    plt.tight_layout()
    plt.subplots_adjust(right=0.72)

    # Save figure as PDF
    if output_path:
        output_path = str(output_path)
        if not output_path.lower().endswith('.pdf'):
            output_path = output_path.rsplit('.', 1)[0] + '.pdf'

        fig.savefig(output_path, format='pdf', bbox_inches='tight', facecolor='white')
        print(f"  Saved to: {output_path}")

    return fig


def main():
    """Generate HRV feature condition plots."""
    import argparse
    from itertools import combinations

    parser = argparse.ArgumentParser(
        description="Visualize HRV features vs condition labels for subject pairs",
        epilog=f"Available features: {', '.join(AVAILABLE_FEATURES)}"
    )
    parser.add_argument("--data-dir", "-d", default="../data-group/WESAD",
                        help="Path to WESAD data directory")
    parser.add_argument("--subjects", "-s", nargs='+', default=['S7', 'S13'],
                        help="Subject IDs to plot (1-2 subjects)")
    parser.add_argument("--features", "-f", nargs='+', default=['sdnn', 'rmssd'],
                        help="Feature names to plot (1-2 features)")
    parser.add_argument("--output-dir", "-o", default="reports",
                        help="Output directory for figures")
    parser.add_argument("--time-point", "-t", type=float, default=None,
                        help="Time point in seconds to center plot (plots ±15s window)")
    parser.add_argument("--time-window", "-w", type=float, default=15.0,
                        help="Window size in seconds before/after time point (default: 15)")
    parser.add_argument("--stress-middle", action="store_true",
                        help="Automatically center on middle of stress period (uses first subject)")
    parser.add_argument("--window-sec", type=float, default=30.0,
                        help="Feature extraction window size in seconds (default: 30)")
    parser.add_argument("--stride-sec", type=float, default=15.0,
                        help="Feature extraction stride in seconds (default: 15)")
    parser.add_argument("--figsize", type=float, nargs=2, default=None,
                        help="Figure size in inches (width height). Default: A4 landscape")
    parser.add_argument("--all-pairs", action="store_true",
                        help="Generate plots for all pairwise feature combinations")
    args = parser.parse_args()

    # Validate
    if len(args.subjects) > 2:
        print("Error: Maximum 2 subjects supported")
        sys.exit(1)
    if len(args.features) > 2 and not args.all_pairs:
        print("Error: Maximum 2 features supported (use --all-pairs for pairwise)")
        sys.exit(1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    figsize = tuple(args.figsize) if args.figsize else None

    # Determine time point
    time_point = args.time_point

    if args.stress_middle:
        print(f"Finding stress period middle for {args.subjects[0]}...")
        subject_data = load_wesad_subject(args.data_dir, args.subjects[0])
        time_point = find_stress_middle(subject_data['labels'], subject_data['sampling_rate'])
        print(f"  Stress middle: {time_point:.1f}s")

    # Generate feature pairs
    if args.all_pairs:
        feature_pairs = list(combinations(AVAILABLE_FEATURES, 2))
        print(f"Generating {len(feature_pairs)} pairwise feature combinations...")
    else:
        feature_pairs = [tuple(args.features[:2])]

    for feature_names in feature_pairs:
        feature_names = list(feature_names)

        # Generate output filename
        subj_str = '_'.join(args.subjects)
        feat_str = '_'.join(feature_names)
        if time_point is not None:
            output_path = output_dir / f"features_{feat_str}_{subj_str}_t{int(time_point)}s.pdf"
        else:
            output_path = output_dir / f"features_{feat_str}_{subj_str}.pdf"

        fig = create_feature_condition_figure(
            subject_ids=args.subjects,
            feature_names=feature_names,
            data_dir=args.data_dir,
            figsize=figsize,
            output_path=str(output_path),
            time_point=time_point,
            time_window=args.time_window,
            window_sec=args.window_sec,
            stride_sec=args.stride_sec,
        )
        plt.close(fig)

    print("\nDone!")


if __name__ == "__main__":
    main()
