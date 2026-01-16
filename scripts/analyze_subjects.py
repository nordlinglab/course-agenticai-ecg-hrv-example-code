#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Analyze test subjects to find the two most different subjects.

This script:
1. Loads extracted features per subject
2. Computes per-subject statistics and classification accuracy
3. Identifies the two most different test subjects
4. Generates detailed comparison
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import euclidean, cosine
from scipy.stats import ttest_ind
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.tools.extended_features import FEATURE_NAMES, FEATURE_DESCRIPTIONS, FEATURE_CATEGORIES


def analyze_subjects():
    """Analyze test subjects and find the two most different."""

    # Load features
    features_path = Path("reports/extended_features.csv")
    if not features_path.exists():
        print("Error: extended_features.csv not found. Run comprehensive_comparison.py first.")
        return None

    df = pd.read_csv(features_path)

    # Define test subjects
    test_subjects = ['S11', 'S13', 'S14', 'S15', 'S16', 'S17']
    train_subjects = ['S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'S9', 'S10']

    # Filter to test subjects
    test_df = df[df['subject_id'].isin(test_subjects)]
    train_df = df[df['subject_id'].isin(train_subjects)]

    print("=" * 70)
    print("TEST SUBJECT ANALYSIS")
    print("=" * 70)

    # =========================================================================
    # 1. Per-subject statistics
    # =========================================================================
    print("\n1. PER-SUBJECT FEATURE STATISTICS")
    print("-" * 70)

    subject_stats = {}
    for subject in test_subjects:
        subj_df = test_df[test_df['subject_id'] == subject]
        stats = {
            'n_windows': len(subj_df),
            'n_baseline': (subj_df['stress_label'] == 0).sum(),
            'n_stress': (subj_df['stress_label'] == 1).sum(),
            'stress_ratio': (subj_df['stress_label'] == 1).mean(),
        }

        # Feature means
        for feat in FEATURE_NAMES:
            if feat in subj_df.columns:
                stats[f'{feat}_mean'] = subj_df[feat].mean()
                stats[f'{feat}_std'] = subj_df[feat].std()

        subject_stats[subject] = stats

        print(f"\n{subject}:")
        print(f"  Windows: {stats['n_windows']} (Baseline: {stats['n_baseline']}, Stress: {stats['n_stress']})")
        print(f"  Mean HR: {stats.get('mean_hr_mean', 0):.1f} bpm")
        print(f"  Mean SDNN: {stats.get('sdnn_mean', 0):.1f} ms")
        print(f"  Mean RMSSD: {stats.get('rmssd_mean', 0):.1f} ms")
        print(f"  Mean LF/HF: {stats.get('lf_hf_ratio_mean', 0):.2f}")

    # =========================================================================
    # 2. Per-subject classification accuracy
    # =========================================================================
    print("\n\n2. PER-SUBJECT CLASSIFICATION ACCURACY")
    print("-" * 70)

    # Train classifier on training data
    X_train = train_df[FEATURE_NAMES].values
    y_train = train_df['stress_label'].values

    # Handle NaN
    for i in range(X_train.shape[1]):
        col_mean = np.nanmean(X_train[:, i])
        if np.isnan(col_mean):
            col_mean = 0
        X_train[np.isnan(X_train[:, i]), i] = col_mean

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train_scaled, y_train)

    subject_accuracy = {}
    for subject in test_subjects:
        subj_df = test_df[test_df['subject_id'] == subject]
        X_subj = subj_df[FEATURE_NAMES].values
        y_subj = subj_df['stress_label'].values

        # Handle NaN
        for i in range(X_subj.shape[1]):
            col_mean = np.nanmean(X_train[:, i])
            X_subj[np.isnan(X_subj[:, i]), i] = col_mean

        X_subj_scaled = scaler.transform(X_subj)
        y_pred = clf.predict(X_subj_scaled)
        y_proba = clf.predict_proba(X_subj_scaled)[:, 1]

        accuracy = (y_pred == y_subj).mean()

        # Per-class accuracy
        baseline_mask = y_subj == 0
        stress_mask = y_subj == 1
        baseline_acc = (y_pred[baseline_mask] == y_subj[baseline_mask]).mean() if baseline_mask.sum() > 0 else np.nan
        stress_acc = (y_pred[stress_mask] == y_subj[stress_mask]).mean() if stress_mask.sum() > 0 else np.nan

        subject_accuracy[subject] = {
            'accuracy': accuracy,
            'baseline_accuracy': baseline_acc,
            'stress_accuracy': stress_acc,
            'mean_stress_prob': y_proba.mean(),
            'predictions': y_pred,
            'true_labels': y_subj,
            'probabilities': y_proba,
        }

        print(f"\n{subject}:")
        print(f"  Overall Accuracy: {accuracy:.1%}")
        print(f"  Baseline Accuracy: {baseline_acc:.1%}" if not np.isnan(baseline_acc) else "  Baseline Accuracy: N/A")
        print(f"  Stress Accuracy: {stress_acc:.1%}" if not np.isnan(stress_acc) else "  Stress Accuracy: N/A")
        print(f"  Mean Stress Probability: {y_proba.mean():.3f}")

    # =========================================================================
    # 3. Find the two most different subjects
    # =========================================================================
    print("\n\n3. SUBJECT SIMILARITY ANALYSIS")
    print("-" * 70)

    # Create feature vectors for each subject (mean of all features)
    subject_vectors = {}
    for subject in test_subjects:
        subj_df = test_df[test_df['subject_id'] == subject]
        vec = subj_df[FEATURE_NAMES].mean().values
        # Handle NaN
        vec = np.nan_to_num(vec, nan=0)
        subject_vectors[subject] = vec

    # Compute pairwise distances
    distances = {}
    for i, s1 in enumerate(test_subjects):
        for s2 in test_subjects[i+1:]:
            v1, v2 = subject_vectors[s1], subject_vectors[s2]
            # Normalize before computing distance
            v1_norm = (v1 - v1.mean()) / (v1.std() + 1e-8)
            v2_norm = (v2 - v2.mean()) / (v2.std() + 1e-8)
            dist = euclidean(v1_norm, v2_norm)
            distances[(s1, s2)] = dist

    # Find most different pair
    most_different = max(distances, key=distances.get)
    max_dist = distances[most_different]

    # Also consider accuracy difference
    acc_differences = {}
    for i, s1 in enumerate(test_subjects):
        for s2 in test_subjects[i+1:]:
            acc_diff = abs(subject_accuracy[s1]['accuracy'] - subject_accuracy[s2]['accuracy'])
            acc_differences[(s1, s2)] = acc_diff

    most_different_acc = max(acc_differences, key=acc_differences.get)

    print(f"\nMost different by feature distance: {most_different[0]} vs {most_different[1]}")
    print(f"  Euclidean distance: {max_dist:.2f}")

    print(f"\nMost different by classification accuracy: {most_different_acc[0]} vs {most_different_acc[1]}")
    print(f"  Accuracy difference: {acc_differences[most_different_acc]:.1%}")

    # Use the pair that differs most by accuracy (more interpretable)
    subj1, subj2 = most_different_acc

    # =========================================================================
    # 4. Detailed comparison of the two most different subjects
    # =========================================================================
    print("\n\n" + "=" * 70)
    print(f"DETAILED COMPARISON: {subj1} vs {subj2}")
    print("=" * 70)

    subj1_df = test_df[test_df['subject_id'] == subj1]
    subj2_df = test_df[test_df['subject_id'] == subj2]

    comparison = {
        'subject1': subj1,
        'subject2': subj2,
        'features': {},
    }

    print(f"\n{'Feature':<20} {'':>12} {subj1:>12} {subj2:>12} {'Diff':>12} {'p-value':>10}")
    print("-" * 78)

    for feat in FEATURE_NAMES:
        if feat in subj1_df.columns:
            v1 = subj1_df[feat].dropna()
            v2 = subj2_df[feat].dropna()

            mean1, std1 = v1.mean(), v1.std()
            mean2, std2 = v2.mean(), v2.std()
            diff = mean1 - mean2
            diff_pct = (diff / mean2 * 100) if mean2 != 0 else 0

            # Statistical test
            if len(v1) > 1 and len(v2) > 1:
                _, p_val = ttest_ind(v1, v2, equal_var=False)
            else:
                p_val = np.nan

            comparison['features'][feat] = {
                'subj1_mean': mean1,
                'subj1_std': std1,
                'subj2_mean': mean2,
                'subj2_std': std2,
                'difference': diff,
                'diff_pct': diff_pct,
                'p_value': p_val,
            }

            sig = "*" if p_val < 0.05 else " " if not np.isnan(p_val) else " "
            print(f"{feat:<20} {sig:>1} {mean1:>12.2f} {mean2:>12.2f} {diff_pct:>11.1f}% {p_val:>10.4f}")

    print("\n* indicates statistically significant difference (p < 0.05)")

    # =========================================================================
    # 5. Classification comparison
    # =========================================================================
    print(f"\n\nCLASSIFICATION COMPARISON")
    print("-" * 70)

    acc1 = subject_accuracy[subj1]
    acc2 = subject_accuracy[subj2]

    print(f"\n{'Metric':<30} {subj1:>15} {subj2:>15}")
    print("-" * 60)
    print(f"{'Overall Accuracy':<30} {acc1['accuracy']:>14.1%} {acc2['accuracy']:>14.1%}")
    print(f"{'Baseline Accuracy':<30} {acc1['baseline_accuracy']:>14.1%} {acc2['baseline_accuracy']:>14.1%}")
    print(f"{'Stress Accuracy':<30} {acc1['stress_accuracy']:>14.1%} {acc2['stress_accuracy']:>14.1%}")
    print(f"{'Mean Stress Probability':<30} {acc1['mean_stress_prob']:>15.3f} {acc2['mean_stress_prob']:>15.3f}")

    comparison['classification'] = {
        'subj1_accuracy': acc1['accuracy'],
        'subj2_accuracy': acc2['accuracy'],
        'subj1_baseline_acc': acc1['baseline_accuracy'],
        'subj2_baseline_acc': acc2['baseline_accuracy'],
        'subj1_stress_acc': acc1['stress_accuracy'],
        'subj2_stress_acc': acc2['stress_accuracy'],
    }

    # =========================================================================
    # 6. Physiological interpretation
    # =========================================================================
    print(f"\n\nPHYSIOLOGICAL INTERPRETATION")
    print("-" * 70)

    stats1 = subject_stats[subj1]
    stats2 = subject_stats[subj2]

    # Determine which subject has higher HRV (generally indicates lower stress)
    hrv_higher = subj1 if stats1.get('sdnn_mean', 0) > stats2.get('sdnn_mean', 0) else subj2
    hrv_lower = subj2 if hrv_higher == subj1 else subj1

    # LF/HF ratio interpretation (higher = more sympathetic, stress)
    lf_hf_higher = subj1 if stats1.get('lf_hf_ratio_mean', 0) > stats2.get('lf_hf_ratio_mean', 0) else subj2

    print(f"""
{subj1} Physiological Profile:
  - Mean Heart Rate: {stats1.get('mean_hr_mean', 0):.1f} bpm
  - HRV (SDNN): {stats1.get('sdnn_mean', 0):.1f} ms {'(Higher - more relaxed)' if hrv_higher == subj1 else '(Lower - more stressed)'}
  - Parasympathetic (RMSSD): {stats1.get('rmssd_mean', 0):.1f} ms
  - Sympathetic/Parasympathetic (LF/HF): {stats1.get('lf_hf_ratio_mean', 0):.2f}
  - Classification Accuracy: {acc1['accuracy']:.1%}

{subj2} Physiological Profile:
  - Mean Heart Rate: {stats2.get('mean_hr_mean', 0):.1f} bpm
  - HRV (SDNN): {stats2.get('sdnn_mean', 0):.1f} ms {'(Higher - more relaxed)' if hrv_higher == subj2 else '(Lower - more stressed)'}
  - Parasympathetic (RMSSD): {stats2.get('rmssd_mean', 0):.1f} ms
  - Sympathetic/Parasympathetic (LF/HF): {stats2.get('lf_hf_ratio_mean', 0):.2f}
  - Classification Accuracy: {acc2['accuracy']:.1%}

Key Differences:
  - {hrv_higher} shows higher overall HRV, suggesting better autonomic regulation
  - {lf_hf_higher} shows higher LF/HF ratio, indicating more sympathetic activation
  - The classifier performs {'better' if acc1['accuracy'] > acc2['accuracy'] else 'worse'} on {subj1} than {subj2}
""")

    return {
        'subject1': subj1,
        'subject2': subj2,
        'stats1': stats1,
        'stats2': stats2,
        'accuracy1': acc1,
        'accuracy2': acc2,
        'comparison': comparison,
        'all_subject_stats': subject_stats,
        'all_subject_accuracy': subject_accuracy,
    }


if __name__ == "__main__":
    result = analyze_subjects()
