# SPDX-License-Identifier: Apache-2.0
"""
HRV-based Stress Classifier using ECG Input Data.

This module implements an orchestrator that coordinates an HRV (Heart Rate Variability)
analysis pipeline for stress detection from ECG signals. It uses Claude Opus 4.5
for AI-powered orchestration and report interpretation.

The orchestrator can:
- Load and process raw ECG signals (e.g., from WESAD dataset at 700 Hz)
- Extract 20 HRV features from RR intervals
- Select from 20 different classifiers based on data characteristics
- Classify stress vs baseline states
- Generate PDF reports with AI interpretation

For signals longer than 180 seconds, the classifier uses sliding windows
(180s window, 90s stride) to make multiple predictions, then aggregates them.
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .tools import (
    load_ecg,
    process_signal,
    extract_hrv_features,
    extract_extended_features,
    load_classifier,
    predict_stress,
    generate_report,
    # Classifier selection functions
    get_available_classifiers,
    list_classifiers,
    get_classifier_info,
    create_classifier,
    recommend_classifier,
    train_classifier,
    CLASSIFIER_REGISTRY,
)

# Optional import for Claude API
try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False


# Windowing constants (same as training)
WINDOW_SIZE_SEC = 180  # 3 minutes per window
WINDOW_OVERLAP = 0.5   # 50% overlap
MIN_BEATS_PER_WINDOW = 30


class HRVAnalysisOrchestrator:
    """
    HRV-based stress classifier using ECG input data.

    This orchestrator manages the complete pipeline from raw ECG data to
    stress/baseline classification and PDF report generation.

    Key capabilities:
    - 20 HRV features (time-domain, frequency-domain, non-linear)
    - 20 classifiers to choose from (ensemble, linear, SVM, neural network, etc.)
    - AI-powered classifier selection based on data characteristics
    - Windowed analysis for long recordings

    Windowing behavior:
    - Signals <= 180 seconds: Single prediction for entire signal
    - Signals > 180 seconds: Sliding window predictions (180s windows, 90s stride)
      with majority vote aggregation

    The orchestrator can run in two modes:
    1. With Claude API: Uses Claude to orchestrate tool calls and select classifiers
    2. Without Claude API: Runs the pipeline directly with default/specified classifier
    """

    def __init__(
        self,
        model: str = "claude-opus-4-5-20251101",
        model_path: Optional[str] = None,
        models_dir: Optional[str] = None,
        classifier_name: Optional[str] = None
    ):
        """
        Initialize the HRV stress classifier orchestrator.

        Args:
            model: Claude model to use for orchestration
            model_path: Path to a specific pre-trained classifier model (.joblib)
            models_dir: Directory containing trained models (e.g., 'models/')
            classifier_name: Name of classifier to use (default: 'logistic_regression')
        """
        self.model = model
        self.model_path = model_path
        self.models_dir = Path(models_dir) if models_dir else Path("models")
        self.classifier_name = classifier_name or 'logistic_regression'
        self.state = {}
        self.execution_log = []

        # Initialize Claude client if available
        if ANTHROPIC_AVAILABLE:
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if api_key:
                self.client = anthropic.Anthropic()
            else:
                self.client = None
        else:
            self.client = None

        # Load classifier
        self.classifier = None
        self.scaler = None
        self.feature_names = None
        self._load_classifier_model(model_path or self.classifier_name)

        # Define available tools
        self.tools = self._define_tools()

    def _load_classifier_model(self, classifier_or_path: str) -> bool:
        """
        Load a classifier model from file.

        Args:
            classifier_or_path: Either a classifier name (e.g., 'logistic_regression')
                               or a full path to a .joblib file

        Returns:
            bool: True if loaded successfully, False otherwise
        """
        path = Path(classifier_or_path)

        # Check if it's a direct path to a file
        if path.suffix == '.joblib' and path.exists():
            model_path = path
        # Otherwise, look in models_dir for {classifier_name}.joblib
        elif (self.models_dir / f"{classifier_or_path}.joblib").exists():
            model_path = self.models_dir / f"{classifier_or_path}.joblib"
            self.classifier_name = classifier_or_path
        # Also check for legacy classifier.joblib
        elif (self.models_dir / "classifier.joblib").exists() and classifier_or_path == 'random_forest':
            model_path = self.models_dir / "classifier.joblib"
        else:
            return False

        try:
            self.classifier, self.scaler, self.feature_names = load_classifier(model_path)
            self.model_path = str(model_path)
            return True
        except Exception:
            return False

    def _define_tools(self) -> list[dict]:
        """Define the tools available to the agent."""
        return [
            {
                "name": "load_ecg",
                "description": "Load ECG data from a file. Returns signal array and metadata.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "Path to the ECG data file (.pkl or .txt)"
                        },
                        "sampling_rate": {
                            "type": "integer",
                            "description": "Sampling rate in Hz (default: 500, auto-detected for .pkl)",
                            "default": 500
                        }
                    },
                    "required": ["file_path"]
                }
            },
            {
                "name": "process_signal",
                "description": "Process ECG signal: apply bandpass filter and detect R-peaks.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "filter_low": {
                            "type": "number",
                            "description": "Low cutoff frequency in Hz (default: 0.5)",
                            "default": 0.5
                        },
                        "filter_high": {
                            "type": "number",
                            "description": "High cutoff frequency in Hz (default: 40.0)",
                            "default": 40.0
                        }
                    },
                    "required": []
                }
            },
            {
                "name": "extract_features",
                "description": "Extract HRV features from RR intervals. Can extract 6 basic or 20 extended features.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "extended": {
                            "type": "boolean",
                            "description": "If true, extract all 20 HRV features. If false, extract 6 basic features.",
                            "default": True
                        }
                    },
                    "required": []
                }
            },
            {
                "name": "list_classifiers",
                "description": "List all 20 available classifiers with their categories and descriptions.",
                "input_schema": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            },
            {
                "name": "get_classifier_info",
                "description": "Get detailed information about a specific classifier.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "classifier_name": {
                            "type": "string",
                            "description": "Name of the classifier (e.g., 'random_forest', 'logistic_regression')"
                        }
                    },
                    "required": ["classifier_name"]
                }
            },
            {
                "name": "recommend_classifier",
                "description": "Get a classifier recommendation based on data characteristics and priority.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "priority": {
                            "type": "string",
                            "enum": ["accuracy", "speed", "interpretability"],
                            "description": "What to optimize for",
                            "default": "accuracy"
                        }
                    },
                    "required": []
                }
            },
            {
                "name": "select_classifier",
                "description": "Select which classifier to use for stress prediction.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "classifier_name": {
                            "type": "string",
                            "description": "Name of the classifier to use (e.g., 'random_forest', 'logistic_regression', 'svm_rbf')"
                        }
                    },
                    "required": ["classifier_name"]
                }
            },
            {
                "name": "classify_stress",
                "description": "Classify stress state based on HRV features using the selected classifier.",
                "input_schema": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            },
            {
                "name": "generate_report",
                "description": "Generate PDF report with HRV analysis results and AI interpretation.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "output_path": {
                            "type": "string",
                            "description": "Path for the output PDF report"
                        },
                        "include_ai_interpretation": {
                            "type": "boolean",
                            "description": "Include Claude-generated interpretation (default: true)",
                            "default": True
                        }
                    },
                    "required": ["output_path"]
                }
            }
        ]

    def _execute_tool(self, name: str, inputs: dict) -> dict:
        """
        Execute a tool and store results in state.

        Args:
            name: Tool name
            inputs: Tool input parameters

        Returns:
            dict: Tool execution result
        """
        timestamp = datetime.now().isoformat()

        try:
            if name == "load_ecg":
                result = load_ecg(
                    file_path=inputs["file_path"],
                    sampling_rate=inputs.get("sampling_rate", 500)
                )
                self.state["ecg_data"] = result
                return {
                    "status": "success",
                    "duration_sec": result["duration_sec"],
                    "n_samples": result["n_samples"],
                    "sampling_rate": result["sampling_rate"]
                }

            elif name == "process_signal":
                if "ecg_data" not in self.state:
                    return {"status": "error", "message": "No ECG data loaded. Call load_ecg first."}

                result = process_signal(
                    self.state["ecg_data"],
                    filter_low=inputs.get("filter_low", 0.5),
                    filter_high=inputs.get("filter_high", 40.0)
                )
                self.state["processed"] = result
                return {
                    "status": "success",
                    "n_beats": result["n_beats"],
                    "mean_hr_bpm": result["mean_hr_bpm"],
                    "n_rr_intervals": len(result["rr_intervals"])
                }

            elif name == "extract_features":
                if "processed" not in self.state:
                    return {"status": "error", "message": "No processed signal. Call process_signal first."}

                extended = inputs.get("extended", True)
                if extended:
                    result = extract_extended_features(
                        self.state["processed"]["rr_intervals"],
                        r_peaks=self.state["processed"].get("r_peaks"),
                        filtered_signal=self.state["processed"].get("filtered_signal"),
                        fs=self.state["ecg_data"]["sampling_rate"]
                    )
                else:
                    result = extract_hrv_features(self.state["processed"]["rr_intervals"])

                self.state["features"] = result
                return {
                    "status": "success",
                    "n_features": len(result),
                    "sdnn": result.get("sdnn"),
                    "rmssd": result.get("rmssd"),
                    "lf_hf_ratio": result.get("lf_hf_ratio")
                }

            elif name == "list_classifiers":
                classifiers = get_available_classifiers()
                return {
                    "status": "success",
                    "n_classifiers": len(classifiers),
                    "classifiers": classifiers
                }

            elif name == "get_classifier_info":
                try:
                    info = get_classifier_info(inputs["classifier_name"])
                    return {"status": "success", **info}
                except ValueError as e:
                    return {"status": "error", "message": str(e)}

            elif name == "recommend_classifier":
                # Use data characteristics from state if available
                n_samples = 100  # Default
                if "features" in self.state:
                    n_samples = 1  # Single sample prediction

                priority = inputs.get("priority", "accuracy")
                recommended = recommend_classifier(
                    n_samples=n_samples,
                    n_features=20,
                    priority=priority
                )
                info = get_classifier_info(recommended)
                return {
                    "status": "success",
                    "recommended": recommended,
                    "reason": f"Best for {priority} with current data",
                    **info
                }

            elif name == "select_classifier":
                classifier_name = inputs["classifier_name"]
                if classifier_name not in CLASSIFIER_REGISTRY:
                    available = list_classifiers()
                    return {
                        "status": "error",
                        "message": f"Unknown classifier '{classifier_name}'. Available: {available}"
                    }

                # Try to load the trained model for this classifier
                if self._load_classifier_model(classifier_name):
                    self.state["selected_classifier"] = classifier_name
                    info = get_classifier_info(classifier_name)
                    return {
                        "status": "success",
                        "message": f"Selected and loaded classifier: {classifier_name}",
                        "model_path": self.model_path,
                        **info
                    }
                else:
                    # Classifier exists but no trained model available
                    self.classifier_name = classifier_name
                    self.state["selected_classifier"] = classifier_name
                    info = get_classifier_info(classifier_name)
                    return {
                        "status": "warning",
                        "message": f"Selected classifier: {classifier_name} (no trained model found at models/{classifier_name}.joblib)",
                        **info
                    }

            elif name == "classify_stress":
                if "features" not in self.state:
                    return {"status": "error", "message": "No features extracted. Call extract_features first."}

                if self.classifier is None or self.scaler is None:
                    return {"status": "error", "message": "No trained classifier loaded. Provide model_path."}

                result = predict_stress(
                    self.classifier,
                    self.scaler,
                    self.state["features"],
                    self.feature_names
                )
                self.state["prediction"] = result
                return {
                    "status": "success",
                    "prediction": result["prediction"],
                    "confidence": result["confidence"],
                    "stress_probability": result["stress_probability"]
                }

            elif name == "generate_report":
                required = ["ecg_data", "processed", "features", "prediction"]
                missing = [r for r in required if r not in self.state]
                if missing:
                    return {"status": "error", "message": f"Missing data: {missing}"}

                output_path = generate_report(
                    ecg_data=self.state["ecg_data"],
                    processed=self.state["processed"],
                    features=self.state["features"],
                    prediction=self.state["prediction"],
                    output_path=inputs["output_path"],
                    include_ai_interpretation=inputs.get("include_ai_interpretation", True)
                )
                self.state["report_path"] = output_path
                return {
                    "status": "success",
                    "report_path": output_path
                }

            else:
                return {"status": "error", "message": f"Unknown tool: {name}"}

        except Exception as e:
            return {"status": "error", "message": str(e)}

        finally:
            self.execution_log.append({
                "timestamp": timestamp,
                "tool": name,
                "inputs": inputs
            })

    def _process_window(
        self,
        signal: np.ndarray,
        fs: int,
        filter_low: float = 0.5,
        filter_high: float = 40.0,
        extended_features: bool = True
    ) -> Optional[dict]:
        """
        Process a single window of ECG signal and extract features.

        Args:
            signal: ECG signal array for this window
            fs: Sampling rate in Hz
            filter_low: Low cutoff frequency for bandpass filter
            filter_high: High cutoff frequency for bandpass filter
            extended_features: If True, extract all 20 features

        Returns:
            dict with features and prediction, or None if processing fails
        """
        ecg_data = {"signal": signal, "sampling_rate": fs}

        try:
            # Process signal
            processed = process_signal(ecg_data, filter_low, filter_high)

            # Check minimum beats
            if processed["n_beats"] < MIN_BEATS_PER_WINDOW:
                return None

            # Extract features
            if extended_features:
                features = extract_extended_features(
                    processed["rr_intervals"],
                    r_peaks=processed.get("r_peaks"),
                    filtered_signal=processed.get("filtered_signal"),
                    fs=fs
                )
            else:
                features = extract_hrv_features(processed["rr_intervals"])

            # Classify if model available
            if self.classifier is not None and self.scaler is not None:
                prediction = predict_stress(
                    self.classifier,
                    self.scaler,
                    features,
                    self.feature_names
                )
            else:
                prediction = None

            return {
                "processed": processed,
                "features": features,
                "prediction": prediction
            }

        except Exception:
            return None

    def _aggregate_predictions(self, window_results: list[dict]) -> dict:
        """
        Aggregate predictions from multiple windows using majority vote.

        Args:
            window_results: List of window results with predictions

        Returns:
            dict: Aggregated prediction with confidence
        """
        if not window_results:
            return {
                "prediction": "Unknown",
                "confidence": 0.0,
                "stress_probability": 0.5,
                "baseline_probability": 0.5,
                "n_windows": 0,
                "window_predictions": []
            }

        # Collect predictions
        stress_probs = []
        predictions = []

        for result in window_results:
            pred = result.get("prediction")
            if pred:
                stress_probs.append(pred["stress_probability"])
                predictions.append(1 if pred["prediction"] == "Stressed" else 0)

        if not predictions:
            return {
                "prediction": "Unknown (no classifier)",
                "confidence": 0.0,
                "stress_probability": 0.5,
                "baseline_probability": 0.5,
                "n_windows": len(window_results),
                "window_predictions": []
            }

        # Majority vote
        stress_count = sum(predictions)
        total = len(predictions)
        stress_ratio = stress_count / total

        # Average probability
        avg_stress_prob = np.mean(stress_probs)

        # Determine final prediction
        if stress_ratio > 0.5:
            final_prediction = "Stressed"
            confidence = stress_ratio
        elif stress_ratio < 0.5:
            final_prediction = "Baseline"
            confidence = 1 - stress_ratio
        else:
            # Tie - use probability
            if avg_stress_prob > 0.5:
                final_prediction = "Stressed"
                confidence = avg_stress_prob
            else:
                final_prediction = "Baseline"
                confidence = 1 - avg_stress_prob

        return {
            "prediction": final_prediction,
            "confidence": confidence,
            "stress_probability": avg_stress_prob,
            "baseline_probability": 1 - avg_stress_prob,
            "n_windows": total,
            "stress_windows": stress_count,
            "baseline_windows": total - stress_count,
            "window_predictions": [
                {"window": i + 1, "stress_prob": p, "prediction": "Stressed" if pred else "Baseline"}
                for i, (p, pred) in enumerate(zip(stress_probs, predictions))
            ]
        }

    def _aggregate_features(self, window_results: list[dict]) -> dict:
        """
        Aggregate features from multiple windows by averaging.

        Args:
            window_results: List of window results with features

        Returns:
            dict: Averaged features
        """
        if not window_results:
            return {}

        # Collect all feature keys
        all_features = {}
        for result in window_results:
            features = result.get("features", {})
            for key, value in features.items():
                if isinstance(value, (int, float)) and not np.isnan(value):
                    if key not in all_features:
                        all_features[key] = []
                    all_features[key].append(value)

        # Average each feature
        averaged = {}
        for key, values in all_features.items():
            if values:
                averaged[key] = np.mean(values)

        return averaged

    def run(
        self,
        ecg_file: str,
        output_path: str,
        sampling_rate: int = 500,
        classifier_name: Optional[str] = None
    ) -> dict:
        """
        Execute the HRV-based stress classification pipeline.

        For signals longer than 180 seconds, uses sliding windows (180s window,
        90s stride / 50% overlap) and aggregates predictions via majority vote.

        This method can run in two modes:
        1. With Claude API: Uses Claude to orchestrate tool calls and select classifiers
        2. Without Claude API: Runs the pipeline directly

        Args:
            ecg_file: Path to the ECG data file (.pkl or .txt)
            output_path: Path for the output PDF report
            sampling_rate: ECG sampling rate in Hz (auto-detected for .pkl files)
            classifier_name: Optional classifier to use (overrides default)

        Returns:
            dict: Analysis results including:
                - status: "success" or "error"
                - report_path: Path to generated PDF
                - features: Extracted HRV features (averaged if windowed)
                - prediction: Stress classification result
                - n_windows: Number of windows analyzed (1 if not windowed)
                - classifier_used: Name of the classifier used
        """
        if classifier_name:
            self.classifier_name = classifier_name

        if self.client is not None:
            return self._run_with_claude(ecg_file, output_path, sampling_rate)
        else:
            return self._run_direct(ecg_file, output_path, sampling_rate)

    def _run_with_claude(
        self,
        ecg_file: str,
        output_path: str,
        sampling_rate: int
    ) -> dict:
        """Run the pipeline with Claude orchestration."""
        messages = [
            {
                "role": "user",
                "content": f"""Analyze the ECG file at '{ecg_file}' for stress detection using HRV analysis.

You have access to 20 different classifiers. Follow these steps:
1. Load the ECG data (sampling rate: {sampling_rate} Hz)
2. Process the signal (filter and detect R-peaks)
3. Extract HRV features (use extended=true for all 20 features)
4. List available classifiers and recommend one based on accuracy
5. Classify stress state using the recommended classifier
6. Generate a PDF report at '{output_path}'

Execute each step and report the results. Explain your classifier choice."""
            }
        ]

        max_iterations = 15
        iteration = 0

        while iteration < max_iterations:
            iteration += 1

            response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                tools=self.tools,
                messages=messages
            )

            # Check if we're done
            if response.stop_reason == "end_turn":
                # Extract final text response
                for block in response.content:
                    if hasattr(block, 'text'):
                        return {
                            "status": "success",
                            "message": block.text,
                            "report_path": self.state.get("report_path"),
                            "features": self.state.get("features"),
                            "prediction": self.state.get("prediction"),
                            "classifier_used": self.state.get("selected_classifier", self.classifier_name),
                        }
                break

            # Process tool calls
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    result = self._execute_tool(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result)
                    })

            if not tool_results:
                break

            # Add assistant message and tool results to conversation
            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})

        return {
            "status": "completed",
            "report_path": self.state.get("report_path"),
            "features": self.state.get("features"),
            "prediction": self.state.get("prediction"),
            "classifier_used": self.state.get("selected_classifier", self.classifier_name),
        }

    def _run_direct(
        self,
        ecg_file: str,
        output_path: str,
        sampling_rate: int
    ) -> dict:
        """
        Run the HRV stress classification pipeline directly.

        Uses windowing for signals > 180 seconds:
        - Window size: 180 seconds
        - Stride: 90 seconds (50% overlap)
        - Aggregation: Majority vote for prediction, averaging for features
        """
        results = {}

        # Step 1: Load ECG
        result = self._execute_tool("load_ecg", {
            "file_path": ecg_file,
            "sampling_rate": sampling_rate
        })
        if result.get("status") != "success":
            return {"status": "error", "step": "load_ecg", "error": result}
        results["load_ecg"] = result

        ecg_data = self.state["ecg_data"]
        signal = ecg_data["signal"]
        fs = ecg_data["sampling_rate"]
        duration_sec = ecg_data["duration_sec"]

        # Determine if windowing is needed
        window_samples = int(WINDOW_SIZE_SEC * fs)
        stride_samples = int(window_samples * (1 - WINDOW_OVERLAP))

        if duration_sec <= WINDOW_SIZE_SEC:
            # Short signal: process entire signal at once
            n_windows = 1

            # Step 2: Process signal
            result = self._execute_tool("process_signal", {})
            if result.get("status") != "success":
                return {"status": "error", "step": "process_signal", "error": result}
            results["process_signal"] = result

            # Step 3: Extract features (extended)
            result = self._execute_tool("extract_features", {"extended": True})
            if result.get("status") != "success":
                return {"status": "error", "step": "extract_features", "error": result}
            results["extract_features"] = result

            # Step 4: Classify
            if self.classifier is not None:
                result = self._execute_tool("classify_stress", {})
                if result.get("status") != "success":
                    return {"status": "error", "step": "classify_stress", "error": result}
                results["classify_stress"] = result
            else:
                self.state["prediction"] = {
                    "prediction": "Unknown (no classifier)",
                    "confidence": 0.0,
                    "stress_probability": 0.5,
                    "baseline_probability": 0.5,
                }

        else:
            # Long signal: use windowing
            window_results = []

            for start in range(0, len(signal) - window_samples + 1, stride_samples):
                end = start + window_samples
                window_signal = signal[start:end]

                window_result = self._process_window(window_signal, fs, extended_features=True)
                if window_result is not None:
                    window_results.append(window_result)

            n_windows = len(window_results)

            if n_windows == 0:
                return {
                    "status": "error",
                    "step": "windowed_processing",
                    "error": "No valid windows (all had < 30 beats)"
                }

            # Use the last window's processed data for visualization
            self.state["processed"] = window_results[-1]["processed"]

            # Aggregate features (average across windows)
            aggregated_features = self._aggregate_features(window_results)
            self.state["features"] = aggregated_features

            # Aggregate predictions (majority vote)
            aggregated_prediction = self._aggregate_predictions(window_results)
            self.state["prediction"] = aggregated_prediction

            results["windowed_processing"] = {
                "status": "success",
                "n_windows": n_windows,
                "window_size_sec": WINDOW_SIZE_SEC,
                "stride_sec": WINDOW_SIZE_SEC * (1 - WINDOW_OVERLAP),
            }

        # Step 5: Generate report
        result = self._execute_tool("generate_report", {
            "output_path": output_path,
            "include_ai_interpretation": self.client is not None
        })
        if result.get("status") != "success":
            return {"status": "error", "step": "generate_report", "error": result}
        results["generate_report"] = result

        return {
            "status": "success",
            "report_path": self.state.get("report_path"),
            "features": self.state.get("features"),
            "prediction": self.state.get("prediction"),
            "n_windows": n_windows,
            "classifier_used": self.classifier_name,
            "step_results": results
        }

    def get_available_classifiers(self) -> dict:
        """Get dictionary of all available classifiers."""
        return get_available_classifiers()

    def get_state(self) -> dict:
        """Get the current state of the orchestrator."""
        return self.state.copy()

    def get_execution_log(self) -> list:
        """Get the execution log."""
        return self.execution_log.copy()

    def reset(self) -> None:
        """Reset the orchestrator state."""
        self.state = {}
        self.execution_log = []
