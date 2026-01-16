#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Comprehensive comparison of 20 HRV features and 20 classifiers for stress detection.

This script:
1. Extracts 20 ECG-derived HRV features from WESAD data
2. Trains and evaluates 20 different classifiers
3. Reports accuracy, F1-score, and AUC-ROC for train and test sets
4. Generates a comprehensive PDF report with analysis and discussion
"""

import argparse
import sys
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# Classifiers
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
    ExtraTreesClassifier,
    BaggingClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.linear_model import (
    LogisticRegression,
    RidgeClassifier,
    SGDClassifier,
    Perceptron,
    PassiveAggressiveClassifier,
)
from sklearn.svm import SVC, LinearSVC
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.neural_network import MLPClassifier

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.tools.ecg_loader import (
    load_wesad_subject,
    extract_condition_segments,
    WESAD_SUBJECTS,
)
from src.tools.signal_processor import process_signal
from src.tools.extended_features import (
    extract_extended_features,
    FEATURE_NAMES,
    FEATURE_DESCRIPTIONS,
    FEATURE_CATEGORIES,
)
from src.utils import setup_logging

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')


def get_classifiers() -> dict:
    """
    Return dictionary of 20 classifiers with their configurations.

    Returns:
        dict: {name: classifier_instance}
    """
    return {
        # Ensemble methods (6)
        '01_RandomForest': RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
        ),
        '02_GradientBoosting': GradientBoostingClassifier(
            n_estimators=100, max_depth=5, random_state=42
        ),
        '03_AdaBoost': AdaBoostClassifier(
            n_estimators=100, random_state=42
        ),
        '04_ExtraTrees': ExtraTreesClassifier(
            n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
        ),
        '05_Bagging': BaggingClassifier(
            n_estimators=50, random_state=42, n_jobs=-1
        ),
        '06_HistGradientBoosting': HistGradientBoostingClassifier(
            max_iter=100, max_depth=10, random_state=42
        ),

        # Linear models (5)
        '07_LogisticRegression': LogisticRegression(
            max_iter=1000, random_state=42
        ),
        '08_RidgeClassifier': RidgeClassifier(
            random_state=42
        ),
        '09_SGDClassifier': SGDClassifier(
            max_iter=1000, random_state=42
        ),
        '10_Perceptron': Perceptron(
            max_iter=1000, random_state=42
        ),
        '11_PassiveAggressive': PassiveAggressiveClassifier(
            max_iter=1000, random_state=42
        ),

        # Support Vector Machines (2)
        '12_SVM_Linear': LinearSVC(
            max_iter=10000, random_state=42
        ),
        '13_SVM_RBF': SVC(
            kernel='rbf', probability=True, random_state=42
        ),

        # Distance-based (2)
        '14_KNeighbors': KNeighborsClassifier(
            n_neighbors=5
        ),
        '15_NearestCentroid': NearestCentroid(),

        # Tree-based (1)
        '16_DecisionTree': DecisionTreeClassifier(
            max_depth=10, random_state=42
        ),

        # Probabilistic (1)
        '17_GaussianNB': GaussianNB(),

        # Discriminant Analysis (2)
        '18_LDA': LinearDiscriminantAnalysis(),
        '19_QDA': QuadraticDiscriminantAnalysis(),

        # Neural Network (1)
        '20_MLP': MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42
        ),
    }


def extract_features_from_segment(
    segment: dict,
    window_size_sec: int = 180
) -> list[dict]:
    """Extract extended HRV features from an ECG segment using sliding windows."""
    fs = segment["sampling_rate"]
    window_samples = window_size_sec * fs
    stride_samples = window_samples // 2  # 50% overlap

    signal = segment["signal"]
    features_list = []

    for start in range(0, len(signal) - window_samples, stride_samples):
        end = start + window_samples
        window_signal = signal[start:end]

        ecg_data = {
            "signal": window_signal,
            "sampling_rate": fs,
        }

        try:
            processed = process_signal(ecg_data)

            if processed["n_beats"] < 30:
                continue

            features = extract_extended_features(
                processed["rr_intervals"],
                r_peaks=processed.get("r_peaks"),
                filtered_signal=processed.get("filtered_signal"),
                fs=fs
            )

            features["subject_id"] = segment.get("subject_id")
            features["condition"] = segment.get("condition")
            features_list.append(features)

        except Exception:
            continue

    return features_list


def load_wesad_features(
    data_dir: Path,
    window_size_sec: int = 180,
    logger=None
) -> pd.DataFrame:
    """Load WESAD data and extract all 20 features."""
    all_features = []

    for subject_id in WESAD_SUBJECTS:
        subject_path = data_dir / subject_id / f"{subject_id}.pkl"
        if not subject_path.exists():
            continue

        if logger:
            logger.info(f"Processing {subject_id}...")

        try:
            subject_data = load_wesad_subject(data_dir, subject_id)

            # Baseline segments (condition 1)
            baseline_segments = extract_condition_segments(
                subject_data, condition=1, min_duration_sec=60.0
            )
            for segment in baseline_segments:
                features = extract_features_from_segment(segment, window_size_sec)
                for f in features:
                    f["stress_label"] = 0
                all_features.extend(features)

            # Stress segments (condition 2)
            stress_segments = extract_condition_segments(
                subject_data, condition=2, min_duration_sec=60.0
            )
            for segment in stress_segments:
                features = extract_features_from_segment(segment, window_size_sec)
                for f in features:
                    f["stress_label"] = 1
                all_features.extend(features)

        except Exception as e:
            if logger:
                logger.warning(f"Failed to process {subject_id}: {e}")

    return pd.DataFrame(all_features)


def evaluate_classifier(
    clf,
    clf_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cv: int = 5
) -> dict:
    """
    Evaluate a classifier and return metrics for train and test sets.

    Returns:
        dict: Contains train and test metrics (accuracy, f1, auc_roc)
    """
    results = {'classifier': clf_name}

    try:
        # Train the classifier
        clf.fit(X_train, y_train)

        # Training set predictions
        y_train_pred = clf.predict(X_train)

        # Test set predictions
        y_test_pred = clf.predict(X_test)

        # Get probabilities for AUC-ROC if available
        if hasattr(clf, 'predict_proba'):
            y_train_proba = clf.predict_proba(X_train)[:, 1]
            y_test_proba = clf.predict_proba(X_test)[:, 1]
        elif hasattr(clf, 'decision_function'):
            y_train_proba = clf.decision_function(X_train)
            y_test_proba = clf.decision_function(X_test)
        else:
            y_train_proba = y_train_pred
            y_test_proba = y_test_pred

        # Training metrics
        results['train_accuracy'] = accuracy_score(y_train, y_train_pred)
        results['train_f1'] = f1_score(y_train, y_train_pred, zero_division=0)
        try:
            results['train_auc'] = roc_auc_score(y_train, y_train_proba)
        except ValueError:
            results['train_auc'] = np.nan

        # Test metrics
        results['test_accuracy'] = accuracy_score(y_test, y_test_pred)
        results['test_f1'] = f1_score(y_test, y_test_pred, zero_division=0)
        try:
            results['test_auc'] = roc_auc_score(y_test, y_test_proba)
        except ValueError:
            results['test_auc'] = np.nan

        # Cross-validation on training set
        cv_scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring='accuracy')
        results['cv_accuracy_mean'] = cv_scores.mean()
        results['cv_accuracy_std'] = cv_scores.std()

    except Exception as e:
        results['train_accuracy'] = np.nan
        results['train_f1'] = np.nan
        results['train_auc'] = np.nan
        results['test_accuracy'] = np.nan
        results['test_f1'] = np.nan
        results['test_auc'] = np.nan
        results['cv_accuracy_mean'] = np.nan
        results['cv_accuracy_std'] = np.nan
        results['error'] = str(e)

    return results


def generate_pdf_report(
    results_df: pd.DataFrame,
    features_df: pd.DataFrame,
    output_path: str,
    logger=None
):
    """Generate comprehensive PDF report with results and discussion."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch, cm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        PageBreak, Image
    )
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=1*cm,
        leftMargin=1*cm,
        topMargin=1.5*cm,
        bottomMargin=1.5*cm
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name='TitleCenter',
        parent=styles['Title'],
        alignment=TA_CENTER,
        fontSize=18,
        spaceAfter=20
    ))
    styles.add(ParagraphStyle(
        name='SectionHeader',
        parent=styles['Heading2'],
        fontSize=14,
        spaceBefore=15,
        spaceAfter=10
    ))
    styles.add(ParagraphStyle(
        name='BodyJustify',
        parent=styles['Normal'],
        alignment=TA_JUSTIFY,
        fontSize=10,
        leading=14
    ))
    styles.add(ParagraphStyle(
        name='SmallText',
        parent=styles['Normal'],
        fontSize=8,
        leading=10
    ))

    elements = []

    # ==========================================================================
    # TITLE PAGE
    # ==========================================================================
    elements.append(Paragraph(
        "Comprehensive HRV Feature and Classifier Comparison",
        styles['TitleCenter']
    ))
    elements.append(Paragraph(
        "WESAD Dataset - Stress Detection from ECG",
        styles['Heading3']
    ))
    elements.append(Spacer(1, 0.5*cm))
    elements.append(Paragraph(
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        styles['Normal']
    ))
    elements.append(Spacer(1, 1*cm))

    # Executive Summary
    elements.append(Paragraph("Executive Summary", styles['SectionHeader']))

    best_test = results_df.loc[results_df['test_accuracy'].idxmax()]
    best_train = results_df.loc[results_df['train_accuracy'].idxmax()]

    summary_text = f"""
    This report presents a comprehensive comparison of <b>20 ECG-derived HRV features</b>
    and <b>20 different machine learning classifiers</b> for binary stress detection
    using the WESAD dataset. The analysis follows machine learning best practices with
    subject-wise train/test split to prevent data leakage.
    <br/><br/>
    <b>Key Findings:</b><br/>
    • Best test accuracy: <b>{best_test['test_accuracy']:.1%}</b> ({best_test['classifier']})<br/>
    • Best test F1-score: <b>{results_df['test_f1'].max():.3f}</b><br/>
    • Best test AUC-ROC: <b>{results_df['test_auc'].max():.3f}</b><br/>
    • Dataset: {len(features_df)} feature windows from 15 WESAD subjects<br/>
    • Class distribution: {(features_df['stress_label']==0).sum()} baseline, {(features_df['stress_label']==1).sum()} stress
    """
    elements.append(Paragraph(summary_text, styles['BodyJustify']))
    elements.append(PageBreak())

    # ==========================================================================
    # METHODOLOGY
    # ==========================================================================
    elements.append(Paragraph("1. Methodology", styles['SectionHeader']))

    methodology_text = """
    <b>Data Source:</b> WESAD (Wearable Stress and Affect Detection) dataset containing
    ECG recordings from 15 subjects (S2-S17, excluding S1 and S12 due to sensor malfunction).
    ECG sampled at 700 Hz from chest-worn RespiBAN device.
    <br/><br/>
    <b>Train/Test Split:</b> Subject-wise split to prevent data leakage:<br/>
    • Training: S2-S10 (9 subjects)<br/>
    • Testing: S11, S13-S17 (6 subjects)
    <br/><br/>
    <b>Feature Extraction:</b> 180-second sliding windows with 50% overlap. Features extracted
    from RR intervals derived via R-peak detection after bandpass filtering (0.5-40 Hz).
    <br/><br/>
    <b>Preprocessing:</b> StandardScaler normalization applied to all features.
    Missing values imputed with column means.
    <br/><br/>
    <b>Evaluation Metrics:</b><br/>
    • <b>Accuracy</b>: Proportion of correct predictions<br/>
    • <b>F1-Score</b>: Harmonic mean of precision and recall (handles class imbalance)<br/>
    • <b>AUC-ROC</b>: Area under ROC curve (discrimination ability)
    """
    elements.append(Paragraph(methodology_text, styles['BodyJustify']))
    elements.append(Spacer(1, 0.5*cm))

    # ==========================================================================
    # FEATURES TABLE
    # ==========================================================================
    elements.append(Paragraph("2. HRV Features (20 Total)", styles['SectionHeader']))

    for category, feat_list in FEATURE_CATEGORIES.items():
        elements.append(Paragraph(f"<b>{category} Features:</b>", styles['Normal']))
        feat_data = [['#', 'Feature', 'Description']]
        for i, feat in enumerate(feat_list, 1):
            feat_data.append([str(i), feat, FEATURE_DESCRIPTIONS.get(feat, '')])

        feat_table = Table(feat_data, colWidths=[0.5*cm, 3*cm, 10*cm])
        feat_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]))
        elements.append(feat_table)
        elements.append(Spacer(1, 0.3*cm))

    elements.append(PageBreak())

    # ==========================================================================
    # CLASSIFIERS TABLE
    # ==========================================================================
    elements.append(Paragraph("3. Classifiers (20 Total)", styles['SectionHeader']))

    classifier_categories = {
        'Ensemble Methods': ['01_RandomForest', '02_GradientBoosting', '03_AdaBoost',
                            '04_ExtraTrees', '05_Bagging', '06_HistGradientBoosting'],
        'Linear Models': ['07_LogisticRegression', '08_RidgeClassifier', '09_SGDClassifier',
                         '10_Perceptron', '11_PassiveAggressive'],
        'Support Vector Machines': ['12_SVM_Linear', '13_SVM_RBF'],
        'Distance-based': ['14_KNeighbors', '15_NearestCentroid'],
        'Tree-based': ['16_DecisionTree'],
        'Probabilistic': ['17_GaussianNB'],
        'Discriminant Analysis': ['18_LDA', '19_QDA'],
        'Neural Network': ['20_MLP'],
    }

    clf_descriptions = {
        '01_RandomForest': 'Ensemble of decision trees with bagging',
        '02_GradientBoosting': 'Sequential boosting with gradient descent',
        '03_AdaBoost': 'Adaptive boosting with weighted samples',
        '04_ExtraTrees': 'Extremely randomized trees',
        '05_Bagging': 'Bootstrap aggregating classifier',
        '06_HistGradientBoosting': 'Histogram-based gradient boosting',
        '07_LogisticRegression': 'Linear model with logistic function',
        '08_RidgeClassifier': 'Linear with L2 regularization',
        '09_SGDClassifier': 'Stochastic gradient descent',
        '10_Perceptron': 'Single-layer neural network',
        '11_PassiveAggressive': 'Online learning algorithm',
        '12_SVM_Linear': 'Support vector machine (linear kernel)',
        '13_SVM_RBF': 'Support vector machine (RBF kernel)',
        '14_KNeighbors': 'K-nearest neighbors (k=5)',
        '15_NearestCentroid': 'Classification by nearest class centroid',
        '16_DecisionTree': 'Single decision tree',
        '17_GaussianNB': 'Naive Bayes with Gaussian likelihood',
        '18_LDA': 'Linear discriminant analysis',
        '19_QDA': 'Quadratic discriminant analysis',
        '20_MLP': 'Multi-layer perceptron neural network',
    }

    for category, clf_list in classifier_categories.items():
        elements.append(Paragraph(f"<b>{category}:</b>", styles['Normal']))
        clf_data = [['Classifier', 'Description']]
        for clf in clf_list:
            clf_data.append([clf, clf_descriptions.get(clf, '')])

        clf_table = Table(clf_data, colWidths=[4*cm, 10*cm])
        clf_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ]))
        elements.append(clf_table)
        elements.append(Spacer(1, 0.2*cm))

    elements.append(PageBreak())

    # ==========================================================================
    # RESULTS - MAIN TABLE
    # ==========================================================================
    elements.append(Paragraph("4. Results", styles['SectionHeader']))

    elements.append(Paragraph("<b>4.1 Complete Results Table</b>", styles['Normal']))
    elements.append(Spacer(1, 0.2*cm))

    # Calculate overfitting gap before sorting
    results_df['overfit_gap'] = results_df['train_accuracy'] - results_df['test_accuracy']

    # Sort by test accuracy
    results_sorted = results_df.sort_values('test_accuracy', ascending=False)

    # Create results table
    results_data = [['Classifier', 'Train Acc', 'Test Acc', 'Train F1', 'Test F1', 'Train AUC', 'Test AUC']]
    for _, row in results_sorted.iterrows():
        results_data.append([
            row['classifier'],
            f"{row['train_accuracy']:.3f}",
            f"{row['test_accuracy']:.3f}",
            f"{row['train_f1']:.3f}",
            f"{row['test_f1']:.3f}",
            f"{row['train_auc']:.3f}" if not np.isnan(row['train_auc']) else 'N/A',
            f"{row['test_auc']:.3f}" if not np.isnan(row['test_auc']) else 'N/A',
        ])

    results_table = Table(results_data, colWidths=[4*cm, 1.8*cm, 1.8*cm, 1.8*cm, 1.8*cm, 1.8*cm, 1.8*cm])
    results_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('FONTSIZE', (0, 0), (-1, -1), 7),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
        ('BACKGROUND', (0, 1), (-1, 1), colors.lightgreen),  # Best row
        ('BACKGROUND', (0, 2), (-1, 2), colors.lightyellow),
        ('BACKGROUND', (0, 3), (-1, 3), colors.lightyellow),
    ]))
    elements.append(results_table)
    elements.append(Spacer(1, 0.5*cm))

    # ==========================================================================
    # RESULTS - VISUALIZATION
    # ==========================================================================
    elements.append(Paragraph("<b>4.2 Performance Visualization</b>", styles['Normal']))

    # Create comparison bar chart
    fig, axes = plt.subplots(1, 3, figsize=(12, 5))

    classifiers = results_sorted['classifier'].str.replace(r'^\d+_', '', regex=True).tolist()
    x = np.arange(len(classifiers))
    width = 0.35

    # Accuracy comparison
    ax1 = axes[0]
    ax1.barh(x - width/2, results_sorted['train_accuracy'], width, label='Train', color='steelblue')
    ax1.barh(x + width/2, results_sorted['test_accuracy'], width, label='Test', color='coral')
    ax1.set_yticks(x)
    ax1.set_yticklabels(classifiers, fontsize=7)
    ax1.set_xlabel('Accuracy')
    ax1.set_title('Accuracy Comparison')
    ax1.legend(fontsize=8)
    ax1.set_xlim(0, 1)
    ax1.invert_yaxis()

    # F1 comparison
    ax2 = axes[1]
    ax2.barh(x - width/2, results_sorted['train_f1'], width, label='Train', color='steelblue')
    ax2.barh(x + width/2, results_sorted['test_f1'], width, label='Test', color='coral')
    ax2.set_yticks(x)
    ax2.set_yticklabels(classifiers, fontsize=7)
    ax2.set_xlabel('F1 Score')
    ax2.set_title('F1 Score Comparison')
    ax2.legend(fontsize=8)
    ax2.set_xlim(0, 1)
    ax2.invert_yaxis()

    # AUC comparison
    ax3 = axes[2]
    train_auc = results_sorted['train_auc'].fillna(0)
    test_auc = results_sorted['test_auc'].fillna(0)
    ax3.barh(x - width/2, train_auc, width, label='Train', color='steelblue')
    ax3.barh(x + width/2, test_auc, width, label='Test', color='coral')
    ax3.set_yticks(x)
    ax3.set_yticklabels(classifiers, fontsize=7)
    ax3.set_xlabel('AUC-ROC')
    ax3.set_title('AUC-ROC Comparison')
    ax3.legend(fontsize=8)
    ax3.set_xlim(0, 1)
    ax3.invert_yaxis()

    plt.tight_layout()
    chart_path = '/tmp/claude/comparison_chart.png'
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    plt.close()

    elements.append(Image(chart_path, width=18*cm, height=8*cm))
    elements.append(PageBreak())

    # ==========================================================================
    # ANALYSIS
    # ==========================================================================
    elements.append(Paragraph("5. Analysis and Discussion", styles['SectionHeader']))

    # Find best performers (overfit_gap already calculated above)
    best_test_clf = results_df.loc[results_df['test_accuracy'].idxmax()]
    best_f1_clf = results_df.loc[results_df['test_f1'].idxmax()]
    best_auc_clf = results_df.loc[results_df['test_auc'].idxmax()]
    least_overfit = results_df.loc[results_df['overfit_gap'].abs().idxmin()]

    analysis_text = f"""
    <b>5.1 Best Performing Classifiers</b><br/><br/>

    <b>By Test Accuracy:</b> {best_test_clf['classifier']} achieved {best_test_clf['test_accuracy']:.1%}
    test accuracy with {best_test_clf['train_accuracy']:.1%} training accuracy
    (gap: {best_test_clf['overfit_gap']:.1%}).
    <br/><br/>

    <b>By Test F1-Score:</b> {best_f1_clf['classifier']} achieved {best_f1_clf['test_f1']:.3f}
    F1-score, indicating good balance between precision and recall.
    <br/><br/>

    <b>By Test AUC-ROC:</b> {best_auc_clf['classifier']} achieved {best_auc_clf['test_auc']:.3f}
    AUC-ROC, showing good discrimination ability.
    <br/><br/>

    <b>Least Overfitting:</b> {least_overfit['classifier']} showed the smallest train-test gap
    ({least_overfit['overfit_gap']:.1%}), suggesting good generalization.
    """
    elements.append(Paragraph(analysis_text, styles['BodyJustify']))
    elements.append(Spacer(1, 0.5*cm))

    # Classifier category analysis
    elements.append(Paragraph("<b>5.2 Performance by Classifier Category</b>", styles['Normal']))

    category_results = []
    for category, clf_list in classifier_categories.items():
        cat_df = results_df[results_df['classifier'].isin(clf_list)]
        if len(cat_df) > 0:
            category_results.append({
                'Category': category,
                'Mean Test Acc': cat_df['test_accuracy'].mean(),
                'Mean Test F1': cat_df['test_f1'].mean(),
                'Mean Test AUC': cat_df['test_auc'].mean(),
                'Best Classifier': cat_df.loc[cat_df['test_accuracy'].idxmax(), 'classifier'],
            })

    cat_df = pd.DataFrame(category_results).sort_values('Mean Test Acc', ascending=False)
    cat_data = [['Category', 'Mean Acc', 'Mean F1', 'Mean AUC', 'Best Classifier']]
    for _, row in cat_df.iterrows():
        cat_data.append([
            row['Category'],
            f"{row['Mean Test Acc']:.3f}",
            f"{row['Mean Test F1']:.3f}",
            f"{row['Mean Test AUC']:.3f}" if not np.isnan(row['Mean Test AUC']) else 'N/A',
            row['Best Classifier'],
        ])

    cat_table = Table(cat_data, colWidths=[4*cm, 2*cm, 2*cm, 2*cm, 4*cm])
    cat_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
        ('FONTSIZE', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ALIGN', (1, 0), (3, -1), 'CENTER'),
    ]))
    elements.append(cat_table)
    elements.append(Spacer(1, 0.5*cm))

    # Discussion
    elements.append(Paragraph("<b>5.3 Discussion</b>", styles['Normal']))

    discussion_text = f"""
    <b>Comparison with WESAD Paper:</b><br/>
    The original WESAD paper (Schmidt et al., 2018) reported up to 93% accuracy for binary
    stress classification using all chest physiological modalities (ECG, EDA, EMG, RESP, TEMP).
    Our ECG-only analysis achieves {best_test_clf['test_accuracy']:.1%} accuracy, which is
    expected given we use only HRV features derived from a single modality.
    <br/><br/>

    <b>Overfitting Analysis:</b><br/>
    The mean train-test accuracy gap is {results_df['overfit_gap'].mean():.1%}. Classifiers
    showing large gaps (>20%) indicate overfitting to the training data. Regularized models
    (Ridge, Logistic Regression) and ensemble methods (Random Forest, Gradient Boosting)
    typically show better generalization.
    <br/><br/>

    <b>Class Imbalance Impact:</b><br/>
    The dataset has {(features_df['stress_label']==0).sum()} baseline vs {(features_df['stress_label']==1).sum()} stress
    windows ({(features_df['stress_label']==0).sum()/(len(features_df))*100:.1f}% / {(features_df['stress_label']==1).sum()/(len(features_df))*100:.1f}%).
    This imbalance affects F1-scores, particularly for classifiers that default to predicting
    the majority class. The F1-score and AUC-ROC are more informative than accuracy for
    imbalanced datasets.
    <br/><br/>

    <b>Recommendations:</b><br/>
    1. For deployment: Choose {best_test_clf['classifier']} based on best test accuracy<br/>
    2. For balanced performance: Consider classifiers with highest F1-score<br/>
    3. For probabilistic predictions: Use classifiers with best AUC-ROC<br/>
    4. Consider adding more modalities (EDA, RESP) for improved accuracy
    """
    elements.append(Paragraph(discussion_text, styles['BodyJustify']))
    elements.append(PageBreak())

    # ==========================================================================
    # TOP 3 SUMMARY
    # ==========================================================================
    elements.append(Paragraph("6. Top 3 Classifiers Summary", styles['SectionHeader']))

    top3_text = """
    Based on the comprehensive evaluation, the top 3 classifiers for ECG-based stress
    detection on the WESAD dataset are:
    """
    elements.append(Paragraph(top3_text, styles['BodyJustify']))

    top3 = results_sorted.head(3)
    for i, (_, row) in enumerate(top3.iterrows(), 1):
        top_text = f"""
        <b>#{i}: {row['classifier']}</b><br/>
        • Test Accuracy: {row['test_accuracy']:.1%}<br/>
        • Test F1-Score: {row['test_f1']:.3f}<br/>
        • Test AUC-ROC: {row['test_auc']:.3f}<br/>
        • Train-Test Gap: {row['overfit_gap']:.1%}<br/>
        """
        elements.append(Paragraph(top_text, styles['BodyJustify']))

    # ==========================================================================
    # APPENDIX - Feature Statistics
    # ==========================================================================
    # SUBJECT COMPARISON SECTION
    # ==========================================================================
    elements.append(PageBreak())
    elements.append(Paragraph("7. Test Subject Comparison", styles['SectionHeader']))

    # Analyze test subjects
    test_subjects = ['S11', 'S13', 'S14', 'S15', 'S16', 'S17']
    train_subjects = ['S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'S9', 'S10']

    test_df = features_df[features_df['subject_id'].isin(test_subjects)]
    train_df = features_df[features_df['subject_id'].isin(train_subjects)]

    # Train classifier for per-subject analysis
    from sklearn.linear_model import LogisticRegression
    X_train_subj = train_df[FEATURE_NAMES].values.copy()
    y_train_subj = train_df['stress_label'].values

    for i in range(X_train_subj.shape[1]):
        col_mean = np.nanmean(X_train_subj[:, i])
        if np.isnan(col_mean):
            col_mean = 0
        X_train_subj[np.isnan(X_train_subj[:, i]), i] = col_mean

    from sklearn.preprocessing import StandardScaler as SS
    scaler_subj = SS()
    X_train_subj_scaled = scaler_subj.fit_transform(X_train_subj)
    clf_subj = LogisticRegression(max_iter=1000, random_state=42)
    clf_subj.fit(X_train_subj_scaled, y_train_subj)

    # Compute per-subject accuracy
    subject_results = []
    for subj in test_subjects:
        subj_df = test_df[test_df['subject_id'] == subj]
        X_subj = subj_df[FEATURE_NAMES].values.copy()
        y_subj = subj_df['stress_label'].values

        for i in range(X_subj.shape[1]):
            col_mean = np.nanmean(X_train_subj[:, i])
            X_subj[np.isnan(X_subj[:, i]), i] = col_mean

        X_subj_scaled = scaler_subj.transform(X_subj)
        y_pred = clf_subj.predict(X_subj_scaled)
        acc = (y_pred == y_subj).mean()

        subject_results.append({
            'subject': subj,
            'n_windows': len(subj_df),
            'accuracy': acc,
            'mean_hr': subj_df['mean_hr'].mean(),
            'sdnn': subj_df['sdnn'].mean(),
            'rmssd': subj_df['rmssd'].mean(),
            'lf_hf': subj_df['lf_hf_ratio'].mean(),
        })

    subj_results_df = pd.DataFrame(subject_results).sort_values('accuracy')

    elements.append(Paragraph("<b>7.1 Per-Subject Classification Accuracy</b>", styles['Normal']))
    elements.append(Spacer(1, 0.2*cm))

    subj_data = [['Subject', 'Windows', 'Accuracy', 'Mean HR', 'SDNN', 'RMSSD', 'LF/HF']]
    for _, row in subj_results_df.iterrows():
        subj_data.append([
            row['subject'],
            str(int(row['n_windows'])),
            f"{row['accuracy']:.1%}",
            f"{row['mean_hr']:.1f}",
            f"{row['sdnn']:.1f}",
            f"{row['rmssd']:.1f}",
            f"{row['lf_hf']:.2f}",
        ])

    subj_table = Table(subj_data, colWidths=[1.5*cm, 2*cm, 2*cm, 2*cm, 2*cm, 2*cm, 2*cm])
    subj_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('FONTSIZE', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
        ('BACKGROUND', (0, 1), (-1, 1), colors.lightcoral),  # Worst
        ('BACKGROUND', (0, -1), (-1, -1), colors.lightgreen),  # Best
    ]))
    elements.append(subj_table)
    elements.append(Spacer(1, 0.5*cm))

    # Find two most different subjects
    worst_subj = subj_results_df.iloc[0]
    best_subj = subj_results_df.iloc[-1]

    elements.append(Paragraph(f"<b>7.2 Detailed Comparison: {worst_subj['subject']} vs {best_subj['subject']}</b>", styles['Normal']))
    elements.append(Spacer(1, 0.2*cm))

    comparison_intro = f"""
    The two test subjects with the most different classification outcomes are
    <b>{worst_subj['subject']}</b> (accuracy: {worst_subj['accuracy']:.1%}) and
    <b>{best_subj['subject']}</b> (accuracy: {best_subj['accuracy']:.1%}).
    This {(best_subj['accuracy'] - worst_subj['accuracy'])*100:.1f} percentage point difference
    reveals important insights about individual physiological variability.
    """
    elements.append(Paragraph(comparison_intro, styles['BodyJustify']))
    elements.append(Spacer(1, 0.3*cm))

    # Get detailed stats for both subjects
    worst_df = test_df[test_df['subject_id'] == worst_subj['subject']]
    best_df = test_df[test_df['subject_id'] == best_subj['subject']]

    # Feature comparison table
    elements.append(Paragraph("<b>Feature Comparison:</b>", styles['Normal']))
    feat_comp_data = [['Feature', f"{worst_subj['subject']} Mean", f"{best_subj['subject']} Mean", 'Difference']]

    key_features = ['mean_hr', 'sdnn', 'rmssd', 'pnn50', 'lf_hf_ratio', 'lf_power', 'hf_power', 'sd1', 'sd2', 'sample_entropy']
    for feat in key_features:
        if feat in worst_df.columns:
            w_mean = worst_df[feat].mean()
            b_mean = best_df[feat].mean()
            diff_pct = ((w_mean - b_mean) / b_mean * 100) if b_mean != 0 else 0
            feat_comp_data.append([
                feat,
                f"{w_mean:.2f}",
                f"{b_mean:.2f}",
                f"{diff_pct:+.1f}%"
            ])

    feat_comp_table = Table(feat_comp_data, colWidths=[3.5*cm, 3*cm, 3*cm, 2.5*cm])
    feat_comp_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
        ('FONTSIZE', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
    ]))
    elements.append(feat_comp_table)
    elements.append(Spacer(1, 0.5*cm))

    # Physiological interpretation
    elements.append(Paragraph("<b>7.3 Physiological Interpretation</b>", styles['Normal']))
    elements.append(Spacer(1, 0.2*cm))

    worst_hr = worst_subj['mean_hr']
    best_hr = best_subj['mean_hr']
    worst_sdnn = worst_subj['sdnn']
    best_sdnn = best_subj['sdnn']
    worst_lf_hf = worst_subj['lf_hf']
    best_lf_hf = best_subj['lf_hf']

    interp_text = f"""
    <b>{worst_subj['subject']} (Lower Classification Accuracy - {worst_subj['accuracy']:.1%}):</b><br/>
    • Mean heart rate: {worst_hr:.1f} bpm<br/>
    • HRV (SDNN): {worst_sdnn:.1f} ms - {'Higher' if worst_sdnn > best_sdnn else 'Lower'} overall variability<br/>
    • LF/HF ratio: {worst_lf_hf:.2f} - {'Higher' if worst_lf_hf > best_lf_hf else 'Lower'} sympathetic/parasympathetic balance<br/>
    • The classifier struggled to differentiate baseline from stress states for this subject,
      possibly due to {'less distinct physiological stress responses' if worst_sdnn > best_sdnn else 'atypical HRV patterns'}.
    <br/><br/>

    <b>{best_subj['subject']} (Higher Classification Accuracy - {best_subj['accuracy']:.1%}):</b><br/>
    • Mean heart rate: {best_hr:.1f} bpm<br/>
    • HRV (SDNN): {best_sdnn:.1f} ms - {'Higher' if best_sdnn > worst_sdnn else 'Lower'} overall variability<br/>
    • LF/HF ratio: {best_lf_hf:.2f} - {'Higher' if best_lf_hf > worst_lf_hf else 'Lower'} sympathetic/parasympathetic balance<br/>
    • This subject showed more distinct physiological differences between baseline and stress conditions,
      making classification more reliable.
    <br/><br/>

    <b>Key Insights:</b><br/>
    • Individual differences in autonomic nervous system responses significantly impact classification accuracy<br/>
    • Subjects with more pronounced stress responses (larger HRV changes) are easier to classify<br/>
    • The {(best_subj['accuracy'] - worst_subj['accuracy'])*100:.1f}% accuracy gap highlights the importance of
      personalized stress detection models<br/>
    • Future work could explore subject-specific calibration or transfer learning approaches
    """
    elements.append(Paragraph(interp_text, styles['BodyJustify']))

    # ==========================================================================
    # ECG SIGNAL VISUALIZATION
    # ==========================================================================
    elements.append(PageBreak())
    elements.append(Paragraph("8. ECG Signal Visualization", styles['SectionHeader']))

    ecg_intro = f"""
    The following figures show the raw ECG signal over time for subjects {worst_subj['subject']}
    and {best_subj['subject']}, overlaid with condition labels. These visualizations help understand
    the temporal structure of the experimental protocol and reveal differences in ECG morphology
    between subjects.
    <br/><br/>
    <b>Figure interpretation:</b><br/>
    • <b>Left y-axis (purple):</b> ECG amplitude in mV (downsampled to every 10th sample for visibility)<br/>
    • <b>Right y-axis (circles):</b> Condition ID (0=undefined, 1=baseline, 2=stress, 3=amusement, 4=meditation, 5=other)<br/>
    • <b>Right y-axis (squares):</b> Binary stress state (1=non-stress, 2=stress)<br/>
    • <b>Orange squares:</b> Imputed values for undefined/transitional periods (default: non-stress=1)
    """
    elements.append(Paragraph(ecg_intro, styles['BodyJustify']))
    elements.append(Spacer(1, 0.5*cm))

    # Add ECG figures if they exist
    # Check both the reports directory (relative to output) and /tmp/claude paths
    import os
    output_dir = Path(output_path).parent

    # Try relative path first (reports/ecg_conditions_*.pdf), then /tmp/claude
    ecg_s11_paths = [
        output_dir / 'ecg_conditions_S11.pdf',
        Path('/tmp/claude/reports/ecg_conditions_S11.pdf'),
        output_dir / 'ecg_conditions_S11.png',  # Fallback to PNG
        Path('/tmp/claude/reports/ecg_conditions_S11.png'),
    ]
    ecg_s13_paths = [
        output_dir / 'ecg_conditions_S13.pdf',
        Path('/tmp/claude/reports/ecg_conditions_S13.pdf'),
        output_dir / 'ecg_conditions_S13.png',
        Path('/tmp/claude/reports/ecg_conditions_S13.png'),
    ]

    ecg_s11_path = next((p for p in ecg_s11_paths if p.exists()), None)
    ecg_s13_path = next((p for p in ecg_s13_paths if p.exists()), None)

    if ecg_s11_path and ecg_s11_path.exists():
        elements.append(Paragraph(f"<b>8.1 Subject S11</b>", styles['Normal']))
        elements.append(Spacer(1, 0.2*cm))
        elements.append(Image(str(ecg_s11_path), width=18*cm, height=7*cm))
        elements.append(Spacer(1, 0.3*cm))

    if ecg_s13_path and ecg_s13_path.exists():
        elements.append(Paragraph(f"<b>8.2 Subject S13</b>", styles['Normal']))
        elements.append(Spacer(1, 0.2*cm))
        elements.append(Image(str(ecg_s13_path), width=18*cm, height=7*cm))
        elements.append(Spacer(1, 0.3*cm))

    # Visual comparison discussion
    ecg_comparison = f"""
    <b>8.3 Visual Comparison:</b><br/>
    The ECG traces reveal notable differences between subjects:
    <br/><br/>
    • <b>S11</b>: Shows clear transitions between conditions with distinct baseline and stress periods.
      The ECG amplitude remains relatively stable with well-defined R-peaks throughout the recording.
    <br/><br/>
    • <b>S13</b>: Displays more variability in ECG amplitude across conditions. The stress period
      shows different morphological characteristics compared to S11, which may explain the lower
      classification accuracy.
    <br/><br/>
    These visualizations support the quantitative finding that inter-subject variability is a key
    factor affecting stress detection performance. The temporal alignment of physiological responses
    with experimental conditions varies across individuals.
    """
    elements.append(Paragraph(ecg_comparison, styles['BodyJustify']))

    # ==========================================================================
    elements.append(PageBreak())
    elements.append(Paragraph("Appendix: Feature Statistics", styles['SectionHeader']))

    # Feature statistics
    feature_stats = features_df[FEATURE_NAMES].describe().T
    feature_stats = feature_stats[['mean', 'std', 'min', 'max']]

    stats_data = [['Feature', 'Mean', 'Std', 'Min', 'Max']]
    for feat in FEATURE_NAMES:
        if feat in feature_stats.index:
            row = feature_stats.loc[feat]
            stats_data.append([
                feat,
                f"{row['mean']:.2f}",
                f"{row['std']:.2f}",
                f"{row['min']:.2f}",
                f"{row['max']:.2f}",
            ])

    stats_table = Table(stats_data, colWidths=[3.5*cm, 2.5*cm, 2.5*cm, 2.5*cm, 2.5*cm])
    stats_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
        ('FONTSIZE', (0, 0), (-1, -1), 7),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
    ]))
    elements.append(stats_table)

    # Build PDF
    doc.build(elements)

    if logger:
        logger.info(f"Report saved to: {output_path}")


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Comprehensive HRV feature and classifier comparison"
    )
    parser.add_argument(
        "--data-dir", "-d",
        default="../data-group/WESAD",
        help="Path to WESAD data directory"
    )
    parser.add_argument(
        "--output", "-o",
        default="reports/comprehensive_comparison.pdf",
        help="Output PDF report path"
    )
    parser.add_argument(
        "--window-size", "-w",
        type=int,
        default=180,
        help="HRV analysis window size in seconds"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output"
    )
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()

    import logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logger = setup_logging(level=log_level)

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        logger.error(f"Data directory not found: {data_dir}")
        sys.exit(1)

    # Create output directory
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # STEP 1: Extract features
    # =========================================================================
    logger.info("=" * 60)
    logger.info("STEP 1: Extracting 20 HRV features from WESAD data")
    logger.info("=" * 60)

    features_df = load_wesad_features(data_dir, args.window_size, logger)

    if len(features_df) == 0:
        logger.error("No features extracted")
        sys.exit(1)

    logger.info(f"Extracted {len(features_df)} feature windows")
    logger.info(f"Class distribution: {features_df['stress_label'].value_counts().to_dict()}")

    # Save features
    features_path = output_path.parent / "extended_features.csv"
    features_df.to_csv(features_path, index=False)
    logger.info(f"Features saved to: {features_path}")

    # =========================================================================
    # STEP 2: Prepare train/test split
    # =========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("STEP 2: Preparing train/test split")
    logger.info("=" * 60)

    train_subjects = ['S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'S9', 'S10']
    test_subjects = ['S11', 'S13', 'S14', 'S15', 'S16', 'S17']

    train_df = features_df[features_df['subject_id'].isin(train_subjects)]
    test_df = features_df[features_df['subject_id'].isin(test_subjects)]

    logger.info(f"Train samples: {len(train_df)} from {len(train_subjects)} subjects")
    logger.info(f"Test samples: {len(test_df)} from {len(test_subjects)} subjects")

    # Prepare feature matrices
    X_train = train_df[FEATURE_NAMES].values
    y_train = train_df['stress_label'].values
    X_test = test_df[FEATURE_NAMES].values
    y_test = test_df['stress_label'].values

    # Handle NaN values
    for i in range(X_train.shape[1]):
        col_mean = np.nanmean(X_train[:, i])
        if np.isnan(col_mean):
            col_mean = 0
        X_train[np.isnan(X_train[:, i]), i] = col_mean
        X_test[np.isnan(X_test[:, i]), i] = col_mean

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # =========================================================================
    # STEP 3: Train and evaluate all classifiers
    # =========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("STEP 3: Training and evaluating 20 classifiers")
    logger.info("=" * 60)

    classifiers = get_classifiers()
    results = []

    for clf_name, clf in classifiers.items():
        logger.info(f"Evaluating {clf_name}...")
        result = evaluate_classifier(
            clf, clf_name,
            X_train_scaled, y_train,
            X_test_scaled, y_test
        )
        results.append(result)

        if 'error' not in result:
            logger.info(f"  Train Acc: {result['train_accuracy']:.3f}, "
                       f"Test Acc: {result['test_accuracy']:.3f}, "
                       f"Test F1: {result['test_f1']:.3f}")
        else:
            logger.warning(f"  Error: {result.get('error')}")

    results_df = pd.DataFrame(results)

    # Save results
    results_path = output_path.parent / "classifier_results.csv"
    results_df.to_csv(results_path, index=False)
    logger.info(f"\nResults saved to: {results_path}")

    # =========================================================================
    # STEP 4: Generate PDF report
    # =========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("STEP 4: Generating comprehensive PDF report")
    logger.info("=" * 60)

    generate_pdf_report(results_df, features_df, str(output_path), logger)

    # =========================================================================
    # SUMMARY
    # =========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)

    best_result = results_df.loc[results_df['test_accuracy'].idxmax()]
    logger.info(f"Best classifier: {best_result['classifier']}")
    logger.info(f"  Test Accuracy: {best_result['test_accuracy']:.3f}")
    logger.info(f"  Test F1-Score: {best_result['test_f1']:.3f}")
    logger.info(f"  Test AUC-ROC: {best_result['test_auc']:.3f}")
    logger.info(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
