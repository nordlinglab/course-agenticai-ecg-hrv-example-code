# HRV-based Stress Classifier using ECG Input Data

An **HRV-based stress classifier** that extracts Heart Rate Variability features from raw ECG signals and classifies stress vs baseline states.

**Group:** 2026-Chen-Lin-Wang

**Authors:** Chen Wei, Lin MeiLing, Wang XiaoMing

**License:** Apache-2.0

   Copyright 2026 Chen Wei, Lin MeiLing, and Wang XiaoMing

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.

---

## Quick Start (5 minutes)

```bash
# 1. Setup
cd project-code-group/2026-Chen-Lin-Wang-code
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Train all 20 classifiers (requires WESAD data)
python scripts/train_classifier.py -d ../../data-group/2026-Chen-Lin-Wang-data/WESAD -v

# 3. Analyze a subject (uses best classifier: logistic_regression)
python scripts/run_analysis.py -i ../../data-group/2026-Chen-Lin-Wang-data/WESAD/S11/S11.pkl -o reports/S11.pdf --no-ai
```

---

## Learning Objectives

After studying this example, students will understand:

1. **AI Agent Architecture** - How to build an agent using LLM tool-calling to orchestrate a pipeline
2. **ECG Signal Processing** - Bandpass filtering and R-peak detection from raw signals
3. **HRV Feature Extraction** - Time-domain, frequency-domain, and non-linear metrics
4. **Binary Classification** - Train/test methodology with proper subject-wise splits
5. **Data/Code Separation** - Why ML projects separate data repositories from code

---

## What Makes This an "AI Agent"?

Unlike a traditional script with hardcoded steps, this system uses Claude as an **orchestrator** that dynamically coordinates the analysis pipeline.

### Traditional Script vs AI Agent

| Aspect | Traditional Script | AI Agent (This Project) |
|--------|-------------------|------------------------|
| Flow control | Hardcoded sequence | LLM decides dynamically |
| Tool selection | Fixed pipeline | Orchestrator selects tools |
| Classifier choice | Single model | **Orchestrator selects which classifier to use** |
| Error handling | Predefined exceptions | Adaptive reasoning |
| Output | Fixed format | Context-aware interpretation |

### How the Orchestrator Works

```
┌─────────────────────────────────────────────────────────────┐
│                    USER REQUEST                              │
│         "Analyze this ECG file for stress"                  │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                 CLAUDE ORCHESTRATOR                          │
│                                                              │
│  1. Understands the task                                    │
│  2. Selects appropriate tools to call                       │
│  3. Lists available classifiers (20 options)                │
│  4. Recommends classifier based on priority (accuracy/speed)│
│  5. Selects and uses the recommended classifier             │
│  6. Interprets results and generates report                 │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌──────────┬──────────┬──────────┬──────────┬──────────┬──────┐
│  TOOLS   │          │          │          │          │      │
├──────────┼──────────┼──────────┼──────────┼──────────┼──────┤
│  Loader  │ Process  │ Extract  │  List    │ Classify │Report│
│          │  Signal  │ 20 feats │ 20 clfs  │          │      │
└──────────┴──────────┴──────────┴──────────┴──────────┴──────┘
```

The **agent pattern**: LLM + Tools = Flexible, explainable automation

**Orchestrator Tools:**

| Tool | Description |
|------|-------------|
| `load_ecg` | Load ECG data from WESAD pickle or text files |
| `process_signal` | Bandpass filtering and R-peak detection |
| `extract_features` | Extract 6 basic or 20 extended HRV features |
| `list_classifiers` | List all 20 available classifiers |
| `get_classifier_info` | Get details about a specific classifier |
| `recommend_classifier` | Get recommendation based on priority |
| `select_classifier` | Choose which classifier to use |
| `classify_stress` | Run prediction with selected classifier |
| `generate_report` | Create PDF report with interpretation |

The orchestrator dynamically:
- Loads ECG data from different formats (WESAD pickle, text files)
- Applies signal processing with configurable parameters
- Extracts 20 HRV features across three domains
- **Lists available classifiers** and gets recommendations
- **Selects the optimal classifier** based on accuracy, speed, or interpretability
- Generates human-readable reports with clinical interpretation

---

## Description

This system is an **HRV-based stress classifier using ECG input data**:

- **Input**: Raw ECG signals (e.g., WESAD dataset at 700 Hz)
- **Features**: **20 HRV metrics** extracted from RR intervals (time-domain, frequency-domain, non-linear)
- **Classifiers**: **20 classifiers** available (ensemble, linear, SVM, neural network, etc.)
- **Output**: Binary classification (Stressed vs Baseline) with confidence scores
- **Windowing**: 180-second windows with 50% overlap for signals > 180s

Uses Claude Opus 4.5 as an orchestrator to coordinate the analysis pipeline:

1. **ECG Loading** - Load raw ECG from WESAD pickle files (700 Hz)
2. **Signal Processing** - Bandpass filtering and R-peak detection
3. **Feature Extraction** - 20 time-domain, frequency-domain, and non-linear HRV metrics
4. **Classifier Selection** - Choose from 20 classifiers based on data characteristics
5. **Classification** - Predict stress state with selected classifier
6. **Report Generation** - PDF report with AI-generated interpretation

```
┌─────────────────┐
│   Orchestrator  │ ← Claude Opus 4.5
│  (coordinates)  │
└────────┬────────┘
         │
    ┌────┴────┬──────────┬──────────┬────────────┬─────────┐
    ▼         ▼          ▼          ▼            ▼         ▼
┌───────┐ ┌───────┐ ┌─────────┐ ┌────────┐ ┌────────┐ ┌───────┐
│Loader │→│Process│→│Extract  │→│ Select │→│Classify│→│Report │
│       │ │       │ │20 feats │ │20 clfs │ │        │ │       │
└───────┘ └───────┘ └─────────┘ └────────┘ └────────┘ └───────┘
```

---

## Requirements

- Python 3.11+
- WESAD dataset (~2.25 GB download) - [Download from UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/WESAD+%28Wearable+Stress+and+Affect+Detection%29)
- Anthropic API key (optional - only for AI interpretation in `run_analysis.py`)

---

## Installation

### Option 1: Using Standard `venv` + `pip`

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # Linux/macOS

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
```

### Option 2: Using `uv` (Recommended - Faster but less established)

[uv](https://github.com/astral-sh/uv) is a fast Python package manager. Install it first:

```bash
# Install uv (macOS/Linux)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Or with Homebrew (macOS)
brew install uv
```

Then set up the project:

```bash
# Create virtual environment with uv
uv venv venv

# Activate it
source venv/bin/activate  # Linux/macOS
# or: venv\Scripts\activate  # Windows

# Install dependencies with uv (much faster than pip)
uv pip install -r requirements.txt

# Configure environment
cp env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
```

---

## WESAD Dataset Setup

1. Download WESAD from: https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx/download/WESAD.zip
2. Extract to `../../data-group/2026-Chen-Lin-Wang-data/`
3. Expected structure:
```
data-group/2026-Chen-Lin-Wang-data/WESAD/
├── S2/
│   └── S2.pkl
├── S3/
│   └── S3.pkl
...
└── S17/
    └── S17.pkl
```

Note: Subjects S1 and S12 are excluded due to sensor malfunction.

For further details see `../../data-group/2026-Chen-Lin-Wang-data/README.md`

---

## Usage

### Quick Reference: uv vs. venv

| Scenario | Recommendation |
|----------|----------------|
| One-off run / testing | `uv run --with` (ephemeral, no setup) |
| Repeated development | Persistent venv (faster subsequent runs) |
| CI/CD pipelines | `uv run` or lockfile-based venv |

**All scripts require these dependencies** (via `src.tools` package imports):
`numpy`, `scipy`, `pandas`, `scikit-learn`, `joblib`, `matplotlib`, `reportlab`

**Additional dependencies by script:**
| Script | Extra Dependencies | Needs API Key |
|--------|-------------------|---------------|
| `train_classifier.py` | — | No |
| `analyze_subjects.py` | — | No |
| `visualize_ecg_conditions.py` | — | No |
| `comprehensive_comparison.py` | — | No |
| `run_analysis.py` | `anthropic`, `pyyaml`, `python-dotenv` | Optional |

Note: All scripts import from `src.tools`, which loads all tool modules including those requiring `matplotlib` and `reportlab`.

---

### Tool Package (src/tools/)

The `src/tools/` directory contains the core HRV analysis pipeline used by the orchestrator:

| Module | Purpose |
|--------|---------|
| `ecg_loader.py` | Load WESAD pickle or text ECG files |
| `signal_processor.py` | Bandpass filtering, R-peak detection |
| `feature_extractor.py` | Basic HRV features (SDNN, RMSSD, LF/HF) |
| `extended_features.py` | 20 comprehensive HRV features |
| `classifier.py` | **20 classifiers** with selection API (see below) |
| `report_generator.py` | PDF report with visualizations |

#### HRV Features Explained (20 Features)

Heart Rate Variability (HRV) reflects autonomic nervous system activity. Stress activates the sympathetic ("fight-or-flight") system, which reduces HRV. The system extracts **20 features** across three domains:

**Time-Domain Features (10)**

| # | Feature | Description | Under Stress |
|---|---------|-------------|--------------|
| 1 | `mean_rr` | Mean RR interval (ms) | ↓ Decreases |
| 2 | `sdnn` | Standard deviation of RR intervals (ms) - overall HRV | ↓ Decreases |
| 3 | `rmssd` | Root mean square of successive differences (ms) - vagal tone | ↓ Decreases |
| 4 | `pnn50` | Percentage of successive RR differences > 50ms | ↓ Decreases |
| 5 | `mean_hr` | Mean heart rate (bpm) | ↑ Increases |
| 6 | `std_hr` | Standard deviation of heart rate (bpm) | ↓ Decreases |
| 7 | `cv_rr` | Coefficient of variation (SDNN/meanRR) | ↓ Decreases |
| 8 | `range_rr` | Range of RR intervals (max - min) (ms) | ↓ Decreases |
| 9 | `median_rr` | Median RR interval (ms) | ↓ Decreases |
| 10 | `iqr_rr` | Interquartile range of RR intervals (ms) | ↓ Decreases |

**Frequency-Domain Features (6)**

| # | Feature | Description | Under Stress |
|---|---------|-------------|--------------|
| 11 | `vlf_power` | Very low frequency power (0.003-0.04 Hz) (ms²) | Variable |
| 12 | `lf_power` | Low frequency power (0.04-0.15 Hz) (ms²) - mixed SNS/PNS | Variable |
| 13 | `hf_power` | High frequency power (0.15-0.4 Hz) (ms²) - parasympathetic | ↓ Decreases |
| 14 | `lf_hf_ratio` | LF/HF ratio - sympatho-vagal balance | ↑ Increases |
| 15 | `lf_nu` | LF normalized units (%) | ↑ Increases |
| 16 | `hf_nu` | HF normalized units (%) | ↓ Decreases |

**Non-Linear Features (4)**

| # | Feature | Description | Under Stress |
|---|---------|-------------|--------------|
| 17 | `sd1` | Poincaré plot SD1 (ms) - short-term variability | ↓ Decreases |
| 18 | `sd2` | Poincaré plot SD2 (ms) - long-term variability | ↓ Decreases |
| 19 | `sd_ratio` | SD1/SD2 ratio | Variable |
| 20 | `sample_entropy` | Sample entropy - signal complexity/regularity | ↓ Decreases |

The classifier uses these 20 features to distinguish stressed from baseline states.

#### Available Classifiers (20 Classifiers)

The orchestrator can select from **20 different classifiers** based on data characteristics and priority (accuracy, speed, or interpretability):

**Ensemble Methods (6)**

| Classifier | Description |
|------------|-------------|
| `random_forest` | Ensemble of decision trees with bagging - good balance |
| `gradient_boosting` | Sequential boosting with gradient descent - high accuracy |
| `adaboost` | Adaptive boosting with weighted samples |
| `extra_trees` | Extremely randomized trees - faster than random forest |
| `bagging` | Bootstrap aggregating classifier |
| `hist_gradient_boosting` | Histogram-based gradient boosting - fast for large datasets |

**Linear Models (5)**

| Classifier | Description |
|------------|-------------|
| `logistic_regression` | Linear model with logistic function - interpretable probabilities |
| `ridge` | Linear classifier with L2 regularization |
| `sgd` | Stochastic gradient descent - good for large datasets |
| `perceptron` | Single-layer neural network - simple and fast |
| `passive_aggressive` | Online learning algorithm - good for streaming data |

**Support Vector Machines (2)**

| Classifier | Description |
|------------|-------------|
| `svm_linear` | SVM with linear kernel - fast |
| `svm_rbf` | SVM with RBF kernel - captures non-linear patterns |

**Distance-Based (2)**

| Classifier | Description |
|------------|-------------|
| `knn` | K-nearest neighbors (k=5) - simple, no training required |
| `nearest_centroid` | Classification by nearest class centroid - very fast |

**Other (5)**

| Classifier | Description |
|------------|-------------|
| `decision_tree` | Single decision tree - interpretable but prone to overfitting |
| `gaussian_nb` | Naive Bayes with Gaussian likelihood - fast, works well with small data |
| `lda` | Linear discriminant analysis - dimensionality reduction + classification |
| `qda` | Quadratic discriminant analysis - captures non-linear boundaries |
| `mlp` | Multi-layer perceptron neural network - learns complex patterns |

**Usage**: Import as a package (requires venv with all dependencies):
```python
from src.tools import (
    # Data loading
    load_wesad_subject, extract_condition_segments,
    # Signal processing
    process_signal, extract_hrv_features, extract_extended_features,
    # Classifier selection (20 classifiers)
    list_classifiers, get_classifier_info, create_classifier,
    train_classifier, load_classifier, predict_stress,
    recommend_classifier,
    # Report generation
    generate_report,
)

# List all available classifiers
print(list_classifiers())
# ['random_forest', 'gradient_boosting', 'adaboost', 'extra_trees', ...]

# Get recommendation based on data size and priority
recommended = recommend_classifier(n_samples=267, n_features=20, priority='accuracy')
print(f"Recommended: {recommended}")  # e.g., 'gradient_boosting'

# Train a specific classifier
clf, scaler, features = train_classifier(X_train, y_train, classifier_name='logistic_regression')
```

---

### 1. Train Classifiers (`scripts/train_classifier.py`)

Trains stress classifiers on WESAD ECG data. By default, trains **all 20 classifiers** and saves each to `models/{classifier_name}.joblib`.

**Dependencies**: `numpy`, `scipy`, `pandas`, `scikit-learn`, `joblib`
**API Key**: Not required

#### Using venv (recommended for development)
```bash
source venv/bin/activate

# Train ALL 20 classifiers (saves to models/*.joblib)
python scripts/train_classifier.py -d ../../data-group/2026-Chen-Lin-Wang-data/WESAD -v

# Train a SPECIFIC classifier
python scripts/train_classifier.py -d ../../data-group/2026-Chen-Lin-Wang-data/WESAD -c logistic_regression -v
```

#### Using uv run (one-off)
```bash
uv run --with numpy,scipy,pandas,scikit-learn,joblib,matplotlib,reportlab \
    scripts/train_classifier.py -d ../../data-group/2026-Chen-Lin-Wang-data/WESAD -v
```

#### Output Files
After training, the following files are created:
- `models/{classifier_name}.joblib` - 20 trained model files
- `reports/classifier_results.csv` - Accuracy comparison of all classifiers
- `reports/wesad_hrv_features.csv` - Extracted HRV features for analysis

#### Examples
```bash
# Train all classifiers
python scripts/train_classifier.py --data-dir ../../data-group/2026-Chen-Lin-Wang-data/WESAD

# Train only logistic regression (fastest, highest accuracy)
python scripts/train_classifier.py -d ../../data-group/2026-Chen-Lin-Wang-data/WESAD -c logistic_regression

# Custom window size
python scripts/train_classifier.py -d ../../data-group/2026-Chen-Lin-Wang-data/WESAD --window-size 120 -v
```

---

### 2. Analyze Subjects (`scripts/analyze_subjects.py`)

Compares test subjects and identifies the two most physiologically different.

**Dependencies**: `numpy`, `scipy`, `pandas`, `scikit-learn`
**API Key**: Not required

#### Using venv
```bash
source venv/bin/activate
python scripts/analyze_subjects.py
```

#### Using uv run
```bash
uv run --with numpy,scipy,pandas,scikit-learn,joblib,matplotlib,reportlab \
    scripts/analyze_subjects.py
```

#### Examples
```bash
# Run analysis (uses default paths from reports/extended_features.csv)
python scripts/analyze_subjects.py

# The script outputs:
# - Per-subject statistics
# - Classification accuracy per subject
# - Pairwise similarity analysis
# - Detailed comparison of the two most different subjects
```

---

### 3. Visualize ECG Conditions (`scripts/visualize_ecg_conditions.py`)

Generates PDF plots of ECG signals with condition labels over time.

**Dependencies**: `numpy`, `scipy`, `matplotlib`
**API Key**: Not required

**Options:**
- `--time-point`, `-t`: Time point in seconds to center plot (plots ±15s window)
- `--time-window`, `-w`: Window size in seconds (default: 15)
- `--stress-middle`: Automatically center on middle of stress period

**Axis configuration:**
- Full recording: X-axis in minutes, major ticks every 10 min, minor every 1 min
- Time point mode: X-axis in seconds, major ticks every 5 sec, minor every 0.5 sec
- Right axis: Numbers only (0-5), legend has explanations

#### Using venv
```bash
source venv/bin/activate
export MPLCONFIGDIR=/tmp/matplotlib  # Avoid permission issues
python scripts/visualize_ecg_conditions.py -d ../../data-group/2026-Chen-Lin-Wang-data/WESAD -s S11 S13 -o reports/
```

#### Examples
```bash
# Generate plots for specific subjects (full recording)
python scripts/visualize_ecg_conditions.py -d ../../data-group/2026-Chen-Lin-Wang-data/WESAD -s S11 S13 -o reports/

# Plot 30 seconds centered on middle of stress period
python scripts/visualize_ecg_conditions.py -d ../../data-group/2026-Chen-Lin-Wang-data/WESAD \
    -s S13 --stress-middle -o reports/

# Plot 30 seconds centered on specific time point (e.g., 3600s = 60 min)
python scripts/visualize_ecg_conditions.py -d ../../data-group/2026-Chen-Lin-Wang-data/WESAD \
    -s S13 -t 3600 -o reports/

# Output: reports/ecg_conditions_S13_t3592s.pdf (for stress middle)
```

---

### 4. Visualize Feature Conditions (`scripts/visualize_feature_conditions.py`)

Compares HRV features between subjects with condition labels over time.

**Dependencies**: `numpy`, `scipy`, `matplotlib`
**API Key**: Not required

**Features:**
- Compare 1-2 subjects (solid line vs dashed line)
- Plot 1-2 HRV features (different colors)
- Right axis shows conditions for both subjects (2nd subject shifted +0.5)
- Labels format: S7 0, S13 0, S7 1, S13 1, ...

**Available features:** `mean_rr`, `sdnn`, `rmssd`, `pnn50`, `mean_hr`, `std_hr`, `cv_rr`, `range_rr`, `median_rr`, `iqr_rr`, `vlf_power`, `lf_power`, `hf_power`, `lf_hf_ratio`, `lf_nu`, `hf_nu`, `sd1`, `sd2`, `sd_ratio`, `sample_entropy`

#### Examples
```bash
# Compare SDNN and RMSSD between S7 and S13 (full recording)
python scripts/visualize_feature_conditions.py -d ../../data-group/2026-Chen-Lin-Wang-data/WESAD \
    -s S7 S13 -f sdnn rmssd -o reports/

# Compare LF/HF ratio at stress middle
python scripts/visualize_feature_conditions.py -d ../../data-group/2026-Chen-Lin-Wang-data/WESAD \
    -s S7 S13 -f lf_hf_ratio --stress-middle -o reports/

# Single subject, single feature
python scripts/visualize_feature_conditions.py -d ../../data-group/2026-Chen-Lin-Wang-data/WESAD \
    -s S13 -f mean_hr -o reports/

# Custom window and stride for feature extraction
python scripts/visualize_feature_conditions.py -d ../../data-group/2026-Chen-Lin-Wang-data/WESAD \
    -s S7 S13 -f sdnn --window-sec 60 --stride-sec 30 -o reports/
```

---

### 5. Comprehensive Comparison (`scripts/comprehensive_comparison.py`)

Evaluates 20 HRV features × 20 classifiers and generates a detailed PDF report.

**Dependencies**: `numpy`, `scipy`, `pandas`, `scikit-learn`, `matplotlib`, `reportlab`
**API Key**: Not required

#### Using venv (recommended - long runtime)
```bash
source venv/bin/activate
export MPLCONFIGDIR=/tmp/matplotlib
python scripts/comprehensive_comparison.py -d ../../data-group/2026-Chen-Lin-Wang-data/WESAD -o reports/comprehensive_comparison.pdf -v
```

#### Using uv run
```bash
MPLCONFIGDIR=/tmp/matplotlib uv run \
    --with numpy,scipy,pandas,scikit-learn,joblib,matplotlib,reportlab \
    scripts/comprehensive_comparison.py -d ../../data-group/2026-Chen-Lin-Wang-data/WESAD -o reports/comprehensive_comparison.pdf -v
```

#### Examples
```bash
# Full analysis with verbose output
python scripts/comprehensive_comparison.py -d ../../data-group/2026-Chen-Lin-Wang-data/WESAD \
    -o reports/comprehensive_comparison.pdf -v

# Custom window size
python scripts/comprehensive_comparison.py -d ../../data-group/2026-Chen-Lin-Wang-data/WESAD \
    -o reports/comparison_120s.pdf --window-size 120 -v
```

---

### 5. Run Analysis / Orchestrator (`scripts/run_analysis.py`)

Analyzes ECG files and generates PDF reports with optional AI interpretation.

**Dependencies**: `numpy`, `scipy`, `pandas`, `scikit-learn`, `matplotlib`, `reportlab`, `pyyaml`, `python-dotenv`
**Optional**: `anthropic` (for AI interpretation)
**API Key**: Optional (set `ANTHROPIC_API_KEY` for AI features, or use `--no-ai`)

#### Option A: Using the Orchestrator Script (venv required)

```bash
source venv/bin/activate

# With AI interpretation (requires ANTHROPIC_API_KEY in .env)
python scripts/run_analysis.py -i ../../data-group/2026-Chen-Lin-Wang-data/WESAD/S2/S2.pkl -o reports/S2_analysis.pdf

# Without AI (no API key needed)
python scripts/run_analysis.py -i ../../data-group/2026-Chen-Lin-Wang-data/WESAD/S2/S2.pkl -o reports/S2_analysis.pdf --no-ai

# Text file input with custom sampling rate
python scripts/run_analysis.py -i data/ecg_sample.txt -o reports/report.pdf --sampling-rate 700 --no-ai
```

#### Option B: Using Claude Code as the Orchestrator

Instead of running the script, you can use Claude Code directly with this prompt:

```
Analyze the ECG file at ../../data-group/2026-Chen-Lin-Wang-data/WESAD/S11/S11.pkl for stress.

Follow these steps:
1. Load the ECG data using src/tools/ecg_loader.py (load_wesad_subject or load_ecg)
2. Process the signal using src/tools/signal_processor.py (process_signal)
3. Extract HRV features using src/tools/feature_extractor.py (extract_hrv_features)
4. Select suitable classifier for the case using src/tools/classifier.py (recommend_classifier)
5. Load the classifier from models/classifier.joblib using src/tools/classifier.py
6. Make predictions using predict_stress()
7. Generate a PDF report to reports/S11_analysis.pdf using src/tools/report_generator.py
8. Add interpretation and discussion of the results to the report

For signals > 180 seconds, use sliding windows (180s window, 90s stride) and aggregate predictions.

Report the key findings: SDNN, RMSSD, LF/HF ratio, and stress classification with confidence and interpretation.
```

This approach lets Claude Code:
- Execute the same pipeline as the orchestrator
- Provide interactive explanations
- Handle errors with more context
- Skip PDF generation if only numerical results are needed

---

### Python API

```python
from src.tools import (
    load_wesad_subject,
    extract_condition_segments,
    process_signal,
    extract_hrv_features,
    WESAD_SUBJECTS,
)

# Load WESAD subject
subject_data = load_wesad_subject("../../data-group/2026-Chen-Lin-Wang-data/WESAD", "S2")
print(f"Duration: {subject_data['duration_sec']:.1f} seconds")

# Extract stress condition segments
stress_segments = extract_condition_segments(subject_data, condition=2)
print(f"Found {len(stress_segments)} stress segments")

# Process first segment
segment = stress_segments[0]
ecg_data = {"signal": segment["signal"], "sampling_rate": segment["sampling_rate"]}
processed = process_signal(ecg_data)
print(f"Detected {processed['n_beats']} beats")

# Extract HRV features
features = extract_hrv_features(processed["rr_intervals"])
print(f"SDNN: {features['sdnn']:.2f} ms")
print(f"LF/HF: {features['lf_hf_ratio']:.2f}")
```

---

## WESAD Conditions

| Label | Condition | Duration | Used For |
|-------|-----------|----------|----------|
| 0 | Undefined | - | Excluded |
| 1 | Baseline | 20 min | Training (class 0) |
| 2 | Stress (TSST) | ~10 min | Training (class 1) |
| 3 | Amusement | ~6.5 min | Excluded |
| 4 | Meditation | 7 min | Excluded |

---

## Train/Test Split

Subject-wise split to prevent data leakage:

| Split | Subjects | Count |
|-------|----------|-------|
| Train | S2-S10 | 9 subjects |
| Test | S11, S13-S17 | 6 subjects |

---

## Feature Extraction Windowing

Both training and inference use the **same windowing approach**:

| Parameter | Value |
|-----------|-------|
| Window size | 180 seconds |
| Overlap | 50% (90-second stride) |
| Min beats | 30 per window |

### Why 180 Seconds Instead of 60 Seconds (WESAD Paper)?

The WESAD paper (Schmidt et al. 2018) used 60-second windows with 0.25s shift. We use 180-second windows because:

1. **Frequency-domain HRV requirements** (Task Force ESC/NASPE 1996 guidelines):
   - LF band (0.04-0.15 Hz): One cycle at 0.04 Hz = 25 seconds
   - 60s barely captures one LF cycle; 180s provides 3+ cycles for stable spectral estimates
   - VLF band requires ~5 minutes for reliable estimation

2. **Different classification approach**:
   - WESAD paper: 0.25s shift → many overlapping samples, 3-class problem
   - Our approach: 50% overlap (90s stride), binary classification

3. **Statistical reliability**: More RR intervals per window → more stable SDNN, RMSSD, pNN50

**Trained model**: 267 samples with mean window duration of 169.8 seconds.

### Behavior Based on Signal Duration

| Signal Duration | Behavior |
|-----------------|----------|
| <= 180 seconds | Single prediction for entire signal |
| > 180 seconds | Sliding window predictions with aggregation |

### For Signals > 180 Seconds

- Features extracted every **90 seconds**, each using **180 seconds** of ECG data
- Each window produces one feature vector and one prediction
- Windows with <30 detected heartbeats are skipped
- **Aggregation**: Majority vote for final prediction, averaging for features
- Returns both per-window predictions and aggregated result

---

## Running Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run with coverage
python -m pytest tests/ --cov=src --cov-report=html

# Run comprehensive tests only (85 tests covering all parameters/classifiers)
python -m pytest tests/test_comprehensive.py -v

# Generate test report (runs pytest and creates markdown report)
python tests/generate_test_report.py
```

### Test Files

| File | Tests | Description |
|------|-------|-------------|
| `test_tools.py` | ~20 | Unit tests for core tool modules |
| `test_classifier.py` | ~30 | Tests for all 20 classifiers (training + save/load) |
| `test_extended_features.py` | ~15 | Tests for HRV feature extraction functions |
| `test_orchestrator.py` | ~10 | Tests for orchestrator pipeline |
| `test_comprehensive.py` | **85** | All parameter variations, all classifiers, signal processor |
| `test_helpers.py` | ~30 | Tests for utility functions (logging, config, validation) |
| `test_report_generator.py` | ~12 | Tests for report generator non-visual functions |

### Test Report Generation

The `generate_test_report.py` script:
- Runs pytest and collects results
- Generates documented test cases
- Creates markdown report following the required format
- Output: `reports/2026-Chen-Lin-Wang.md`

```bash
# Generate the test report
python tests/generate_test_report.py

# View the report
cat reports/2026-Chen-Lin-Wang.md
```

---

## Project Structure

```
2026-Chen-Lin-Wang-code/
├── README.md
├── TROUBLESHOOTING.md           # Solutions to common issues
├── requirements.txt
├── env.example
├── debug_pipeline.py            # Diagnostic script for HRV pipeline
├── config/
│   └── config.yaml              # WESAD configuration (700 Hz)
├── src/
│   ├── __init__.py
│   ├── orchestrator.py          # Claude tool-calling orchestrator
│   ├── tools/
│   │   ├── __init__.py          # Exports all tool functions
│   │   ├── ecg_loader.py        # WESAD pickle + text file loading
│   │   ├── signal_processor.py  # Bandpass filter, R-peak detection
│   │   ├── feature_extractor.py # Basic HRV features
│   │   ├── extended_features.py # 20 comprehensive HRV features
│   │   ├── classifier.py        # 20 classifiers with selection API
│   │   └── report_generator.py  # PDF report with AI interpretation
│   └── utils/
│       ├── __init__.py
│       └── helpers.py           # Logging, config, validation utilities
├── scripts/
│   ├── run_analysis.py          # CLI for single-file analysis
│   ├── train_classifier.py      # Train on WESAD raw ECG
│   ├── comprehensive_comparison.py  # 20 features x 20 classifiers
│   ├── visualize_ecg_conditions.py  # ECG + condition label plots
│   ├── visualize_feature_conditions.py  # HRV features comparison
│   └── analyze_subjects.py      # Test subject comparison
├── models/                          # Trained models (after training)
│   ├── logistic_regression.joblib   # Best accuracy (92.66%)
│   ├── random_forest.joblib
│   ├── gradient_boosting.joblib
│   └── ...                          # 20 classifier models total
├── reports/                     # Generated reports and figures (not tracked in git)
│   └── ...                          # Output files from analysis scripts
└── tests/
    ├── __init__.py
    ├── test_tools.py            # Unit tests for tool modules
    ├── test_classifier.py       # Tests for 20 classifiers
    ├── test_extended_features.py    # Tests for HRV feature extraction
    ├── test_orchestrator.py     # Tests for orchestrator
    ├── test_comprehensive.py    # 85 additional tests (all parameters/classifiers)
    ├── test_helpers.py          # Tests for utility functions
    ├── test_report_generator.py # Tests for report generator
    └── generate_test_report.py  # Generates markdown test report
```

---

## Known Issues

The system may not work correctly in these situations:

| Issue | Impact | Workaround |
|-------|--------|------------|
| **ECG < 60 seconds** | Not enough RR intervals for reliable HRV features | Use recordings ≥ 60s (180s recommended for frequency-domain) |
| **Very noisy ECG** | R-peak detection fails, incorrect RR intervals | Pre-filter signal or use cleaner recording |
| **Flat/saturated signal** | Zero variance, division by zero in normalization | Verify ECG equipment is working properly |
| **Network unavailable** | AI interpretation fails (Claude API) | Use `--no-ai` flag to skip AI features |
| **Memory (>1 hour recordings)** | May exceed available RAM during processing | Split into smaller segments |
| **Non-ECG signals** | Classifier trained only on chest ECG | Use only ECG data from chest lead |

**Minimum requirements:**
- ECG recording: ≥ 60 seconds (preferably 180s for full HRV analysis)
- Sampling rate: 100 Hz – 1000 Hz (700 Hz for WESAD)
- Signal quality: Identifiable R-peaks (QRS complexes)

---

## Troubleshooting

See [TROUBLESHOOTING.md](TROUBLESHOOTING.md) for solutions to common issues:
- `externally-managed-environment` errors
- Matplotlib permission issues
- Missing module errors
- NumPy deprecation warnings

---

## Classification Results

### Our Results (ECG-only, Binary: Stress vs Baseline)

Using 180-second windows with 90-second stride, train/test split (9/6 subjects):

| Classifier | Test Accuracy | Test F1 | Test AUC |
|------------|---------------|---------|----------|
| **Logistic Regression** | **92.66%** | 0.902 | 0.987 |
| Ridge Classifier | 87.16% | 0.794 | 0.955 |
| Nearest Centroid | 84.40% | 0.795 | 0.961 |
| Gaussian NB | 78.90% | 0.667 | 0.878 |
| LDA | 78.90% | 0.596 | 0.633 |
| Gradient Boosting | 76.15% | 0.581 | 0.573 |
| Random Forest | 72.48% | 0.545 | 0.803 |

### Comparison with Original WESAD Paper (Schmidt et al. 2018)

The original paper used ECG-only binary classification (stress vs non-stress) with:
- **LOSO cross-validation** (Leave-One-Subject-Out)
- **60-second windows** with 0.25s shift (~133,000 samples)
- All 15 subjects used for both training and testing via LOSO

| Classifier | WESAD Paper (ECG-only) | Our Implementation |
|------------|------------------------|-------------------|
| Random Forest | 82.78% | 72.48% |
| LDA | 85.44% | 78.90% |
| Logistic Regression | — | **92.66%** |

**Key Differences:**
1. **Evaluation**: LOSO (all subjects in both train/test) vs fixed train/test split (subject leakage prevention)
2. **Window size**: 60s (many overlapping samples) vs 180s (better frequency-domain estimation)
3. **Best result**: Our Logistic Regression (92.66%) exceeds their best ECG-only result (85.44% LDA)

**Note**: Direct comparison is limited due to different evaluation methodologies. LOSO typically yields higher accuracy than held-out test sets because each subject's patterns contribute to training.

---

## References

1. Schmidt P, Reiss A, Duerichen R, Marberger C, Van Laerhoven K (2018). Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection. *ICMI '18: Proceedings of the 20th ACM International Conference on Multimodal interaction*. DOI: 10.1145/3242969.3242985

2. Task Force of the European Society of Cardiology and the North American Society of Pacing and Electrophysiology (1996). Heart rate variability: Standards of measurement, physiological interpretation and clinical use. *Circulation*, 93(5), 1043-1065. PMID: 8598068

3. Shaffer F, Ginsberg JP (2017). An Overview of Heart Rate Variability Metrics and Norms. *Frontiers in Public Health*. 5:258. DOI: 10.3389/fpubh.2017.00258
