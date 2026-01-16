#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Train all 20 stress classifiers on WESAD dataset.

This script extracts HRV features from the WESAD dataset and trains all 20
available classifiers, saving each model to the models/ directory.

Usage:
    python train_classifier.py --data-dir path/to/WESAD
    python train_classifier.py --data-dir path/to/WESAD --classifier logistic_regression
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.tools.ecg_loader import (
    load_wesad_subject,
    extract_condition_segments,
    WESAD_SUBJECTS,
    WESAD_SAMPLING_RATE,
)
from src.tools.signal_processor import process_signal
from src.tools.extended_features import extract_extended_features, FEATURE_NAMES
from src.tools.classifier import (
    train_classifier,
    save_classifier,
    list_classifiers,
    get_classifier_info,
    CLASSIFIER_REGISTRY,
)
from src.utils import setup_logging


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train stress classifiers on WESAD dataset"
    )

    parser.add_argument(
        "--data-dir", "-d",
        required=True,
        help="Path to WESAD data directory (containing S2/, S3/, etc.)"
    )

    parser.add_argument(
        "--output-dir", "-o",
        default="models",
        help="Output directory for trained models (default: models)"
    )

    parser.add_argument(
        "--classifier", "-c",
        default=None,
        help="Train a specific classifier (default: train all 20)"
    )

    parser.add_argument(
        "--window-size",
        type=int,
        default=180,
        help="HRV analysis window size in seconds (default: 180)"
    )

    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output"
    )

    return parser.parse_args()


def extract_features_from_segment(segment: dict, window_size_sec: int = 180) -> list[dict]:
    """
    Extract extended HRV features from an ECG segment using sliding windows.

    Args:
        segment: Dictionary with 'signal', 'sampling_rate', etc.
        window_size_sec: Window size in seconds

    Returns:
        list: List of feature dictionaries (20 features each)
    """
    fs = segment["sampling_rate"]
    window_samples = window_size_sec * fs
    stride_samples = window_samples // 2  # 50% overlap

    signal = segment["signal"]
    features_list = []

    for start in range(0, len(signal) - window_samples, stride_samples):
        end = start + window_samples
        window_signal = signal[start:end]

        # Create ECG data dict for processing
        ecg_data = {
            "signal": window_signal,
            "sampling_rate": fs,
        }

        try:
            # Process signal
            processed = process_signal(ecg_data)

            # Check if we have enough beats
            if processed["n_beats"] < 30:
                continue

            # Extract 20 HRV features
            features = extract_extended_features(
                processed["rr_intervals"],
                r_peaks=processed.get("r_peaks"),
                filtered_signal=processed.get("filtered_signal"),
                fs=fs
            )

            # Add metadata
            features["subject_id"] = segment.get("subject_id")
            features["condition"] = segment.get("condition")
            features["condition_name"] = segment.get("condition_name")

            features_list.append(features)

        except Exception:
            # Skip windows that fail processing
            continue

    return features_list


def extract_all_features(data_dir: Path, window_size: int, logger) -> pd.DataFrame:
    """
    Extract features from all WESAD subjects.

    Args:
        data_dir: Path to WESAD data directory
        window_size: Window size in seconds
        logger: Logger instance

    Returns:
        DataFrame with all extracted features
    """
    # Find available subjects
    available_subjects = []
    for s in WESAD_SUBJECTS:
        subject_path = data_dir / s / f"{s}.pkl"
        if subject_path.exists():
            available_subjects.append(s)

    if not available_subjects:
        logger.error(f"No WESAD subjects found in {data_dir}")
        logger.info("Expected structure: WESAD/S2/S2.pkl, WESAD/S3/S3.pkl, etc.")
        sys.exit(1)

    logger.info(f"Found {len(available_subjects)} subjects: {available_subjects}")

    # Extract features from all subjects
    all_features = []

    for subject_id in available_subjects:
        logger.info(f"Processing {subject_id}...")

        try:
            # Load subject data
            subject_data = load_wesad_subject(data_dir, subject_id)

            # Extract baseline segments (condition 1)
            baseline_segments = extract_condition_segments(
                subject_data, condition=1, min_duration_sec=60.0
            )

            # Extract stress segments (condition 2)
            stress_segments = extract_condition_segments(
                subject_data, condition=2, min_duration_sec=60.0
            )

            logger.info(f"  Found {len(baseline_segments)} baseline, {len(stress_segments)} stress segments")

            # Extract HRV features from each segment
            for segment in baseline_segments:
                features = extract_features_from_segment(segment, window_size)
                for f in features:
                    f["stress_label"] = 0  # Baseline = not stressed
                all_features.extend(features)

            for segment in stress_segments:
                features = extract_features_from_segment(segment, window_size)
                for f in features:
                    f["stress_label"] = 1  # Stress = stressed
                all_features.extend(features)

        except Exception as e:
            logger.warning(f"  Failed to process {subject_id}: {e}")
            continue

    if not all_features:
        logger.error("No features extracted from any subject")
        sys.exit(1)

    return pd.DataFrame(all_features)


def train_and_evaluate_classifier(
    clf_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: Path,
    logger
) -> dict:
    """
    Train a single classifier and evaluate it.

    Args:
        clf_name: Name of the classifier
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        output_dir: Directory to save the model
        logger: Logger instance

    Returns:
        dict: Evaluation metrics
    """
    info = get_classifier_info(clf_name)
    logger.info(f"\n{'='*60}")
    logger.info(f"Training: {clf_name} ({info['category']})")
    logger.info(f"Description: {info['description']}")

    try:
        # Train classifier
        clf, scaler, feature_names = train_classifier(
            X_train, y_train,
            classifier_name=clf_name,
            feature_names=FEATURE_NAMES
        )

        # Evaluate on test data
        X_test_scaled = scaler.transform(X_test)
        y_pred = clf.predict(X_test_scaled)

        test_acc = accuracy_score(y_test, y_pred)
        test_f1 = f1_score(y_test, y_pred)

        # Get AUC-ROC if probability estimates available
        if hasattr(clf, 'predict_proba'):
            test_auc = roc_auc_score(y_test, clf.predict_proba(X_test_scaled)[:, 1])
        elif hasattr(clf, 'decision_function'):
            test_auc = roc_auc_score(y_test, clf.decision_function(X_test_scaled))
        else:
            test_auc = np.nan

        logger.info(f"Test Accuracy: {test_acc:.4f}")
        logger.info(f"Test F1 Score: {test_f1:.4f}")
        if not np.isnan(test_auc):
            logger.info(f"Test AUC-ROC:  {test_auc:.4f}")

        # Save model
        model_path = output_dir / f"{clf_name}.joblib"
        save_classifier(clf, scaler, model_path, clf_name, feature_names)
        logger.info(f"Model saved: {model_path}")

        return {
            "classifier": clf_name,
            "category": info['category'],
            "accuracy": test_acc,
            "f1_score": test_f1,
            "auc_roc": test_auc,
            "model_path": str(model_path),
            "status": "success"
        }

    except Exception as e:
        logger.error(f"Failed to train {clf_name}: {e}")
        return {
            "classifier": clf_name,
            "category": info['category'],
            "accuracy": np.nan,
            "f1_score": np.nan,
            "auc_roc": np.nan,
            "model_path": None,
            "status": f"error: {e}"
        }


def main():
    """Main entry point."""
    args = parse_args()

    # Setup logging
    import logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logger = setup_logging(level=log_level)

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        logger.error(f"Data directory not found: {data_dir}")
        sys.exit(1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Define train/test split (subject-wise)
    train_subjects = ['S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'S9', 'S10']
    test_subjects = ['S11', 'S13', 'S14', 'S15', 'S16', 'S17']

    # Extract features
    logger.info("Extracting HRV features from WESAD dataset...")
    data = extract_all_features(data_dir, args.window_size, logger)

    logger.info(f"\nExtracted {len(data)} total feature windows")
    logger.info(f"Class distribution: {data['stress_label'].value_counts().to_dict()}")

    # Split data by subject
    train_data = data[data['subject_id'].isin(train_subjects)]
    test_data = data[data['subject_id'].isin(test_subjects)]

    logger.info(f"\nTrain samples: {len(train_data)} from {len(train_subjects)} subjects")
    logger.info(f"Test samples: {len(test_data)} from {len(test_subjects)} subjects")

    if len(train_data) == 0:
        logger.error("No training data available")
        sys.exit(1)

    # Prepare features and labels
    X_train = train_data[FEATURE_NAMES].values
    y_train = train_data['stress_label'].values
    X_test = test_data[FEATURE_NAMES].values
    y_test = test_data['stress_label'].values

    # Handle missing values
    for X in [X_train, X_test]:
        if np.any(np.isnan(X)):
            col_means = np.nanmean(X, axis=0)
            for i in range(X.shape[1]):
                mask = np.isnan(X[:, i])
                X[mask, i] = col_means[i]

    # Determine which classifiers to train
    if args.classifier:
        if args.classifier not in CLASSIFIER_REGISTRY:
            logger.error(f"Unknown classifier: {args.classifier}")
            logger.info(f"Available classifiers: {list_classifiers()}")
            sys.exit(1)
        classifiers_to_train = [args.classifier]
    else:
        classifiers_to_train = list_classifiers()

    logger.info(f"\nTraining {len(classifiers_to_train)} classifier(s)...")

    # Train each classifier
    results = []
    for clf_name in classifiers_to_train:
        result = train_and_evaluate_classifier(
            clf_name, X_train, y_train, X_test, y_test, output_dir, logger
        )
        results.append(result)

    # Save results summary
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('accuracy', ascending=False)

    results_path = Path("reports") / "classifier_results.csv"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(results_path, index=False)
    logger.info(f"\nResults summary saved: {results_path}")

    # Save extracted features to reports/
    features_path = Path("reports") / "wesad_hrv_features.csv"
    data.to_csv(features_path, index=False)
    logger.info(f"Features saved: {features_path}")

    # Print summary
    logger.info("\n" + "="*60)
    logger.info("TRAINING SUMMARY")
    logger.info("="*60)

    successful = results_df[results_df['status'] == 'success']
    if len(successful) > 0:
        logger.info(f"\nSuccessfully trained {len(successful)} classifier(s)")
        logger.info("\nTop 5 by accuracy:")
        for i, row in successful.head(5).iterrows():
            logger.info(f"  {row['classifier']:25s} {row['accuracy']:.4f} acc, {row['f1_score']:.4f} F1")

        # Identify best classifier
        best = successful.iloc[0]
        logger.info(f"\nBest classifier: {best['classifier']} (accuracy: {best['accuracy']:.4f})")
        logger.info(f"Model path: {best['model_path']}")

    failed = results_df[results_df['status'] != 'success']
    if len(failed) > 0:
        logger.warning(f"\nFailed to train {len(failed)} classifier(s): {failed['classifier'].tolist()}")


if __name__ == "__main__":
    main()
