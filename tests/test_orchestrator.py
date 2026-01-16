# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the HRV Analysis Orchestrator."""

import numpy as np
import pytest
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.orchestrator import HRVAnalysisOrchestrator
from src.tools.classifier import list_classifiers, train_classifier, save_classifier


class TestOrchestratorInit:
    """Tests for orchestrator initialization."""

    def test_init_default(self):
        """Test default initialization."""
        orchestrator = HRVAnalysisOrchestrator()

        assert orchestrator.model == "claude-opus-4-5-20251101"
        assert orchestrator.classifier_name == "logistic_regression"
        assert orchestrator.state == {}
        assert orchestrator.execution_log == []

    def test_init_with_classifier_name(self):
        """Test initialization with specific classifier name."""
        orchestrator = HRVAnalysisOrchestrator(classifier_name="random_forest")

        assert orchestrator.classifier_name == "random_forest"

    def test_init_without_anthropic(self):
        """Test initialization without Anthropic API."""
        orchestrator = HRVAnalysisOrchestrator()

        # Without API key, client should be None or initialized depending on env
        # Just verify orchestrator can be created
        assert orchestrator is not None

    def test_tools_defined(self):
        """Test that tools are properly defined."""
        orchestrator = HRVAnalysisOrchestrator()

        assert len(orchestrator.tools) > 0
        tool_names = [t["name"] for t in orchestrator.tools]

        expected_tools = [
            "load_ecg",
            "process_signal",
            "extract_features",
            "list_classifiers",
            "get_classifier_info",
            "recommend_classifier",
            "select_classifier",
            "classify_stress",
            "generate_report"
        ]

        for tool in expected_tools:
            assert tool in tool_names, f"Missing tool: {tool}"


class TestOrchestratorTools:
    """Tests for orchestrator tool execution."""

    @pytest.fixture
    def orchestrator(self):
        """Create orchestrator instance."""
        return HRVAnalysisOrchestrator()

    @pytest.fixture
    def sample_ecg_file(self):
        """Create a sample ECG file."""
        # Create synthetic ECG
        np.random.seed(42)
        fs = 500
        duration = 60
        t = np.arange(0, duration, 1/fs)
        signal = np.sin(2 * np.pi * 1 * t)

        # Add R-peaks
        for i in range(0, len(signal), fs):
            if i < len(signal):
                signal[i] += 2.0

        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            np.savetxt(f.name, signal)
            temp_path = f.name

        yield temp_path
        Path(temp_path).unlink()

    def test_execute_load_ecg(self, orchestrator, sample_ecg_file):
        """Test load_ecg tool execution."""
        result = orchestrator._execute_tool("load_ecg", {
            "file_path": sample_ecg_file,
            "sampling_rate": 500
        })

        assert result["status"] == "success"
        assert "duration_sec" in result
        assert "n_samples" in result
        assert "ecg_data" in orchestrator.state

    def test_execute_process_signal(self, orchestrator, sample_ecg_file):
        """Test process_signal tool execution."""
        # First load ECG
        orchestrator._execute_tool("load_ecg", {
            "file_path": sample_ecg_file,
            "sampling_rate": 500
        })

        # Then process
        result = orchestrator._execute_tool("process_signal", {})

        assert result["status"] == "success"
        assert "n_beats" in result
        assert "processed" in orchestrator.state

    def test_execute_process_signal_without_load(self, orchestrator):
        """Test process_signal fails without loaded ECG."""
        result = orchestrator._execute_tool("process_signal", {})

        assert result["status"] == "error"
        assert "No ECG data loaded" in result["message"]

    def test_execute_extract_features(self, orchestrator, sample_ecg_file):
        """Test extract_features tool execution."""
        # Load and process first
        orchestrator._execute_tool("load_ecg", {
            "file_path": sample_ecg_file,
            "sampling_rate": 500
        })
        orchestrator._execute_tool("process_signal", {})

        # Extract features
        result = orchestrator._execute_tool("extract_features", {"extended": True})

        assert result["status"] == "success"
        assert "n_features" in result
        assert "features" in orchestrator.state

    def test_execute_list_classifiers(self, orchestrator):
        """Test list_classifiers tool execution."""
        result = orchestrator._execute_tool("list_classifiers", {})

        assert result["status"] == "success"
        assert result["n_classifiers"] == 20
        assert "classifiers" in result

    def test_execute_get_classifier_info(self, orchestrator):
        """Test get_classifier_info tool execution."""
        result = orchestrator._execute_tool("get_classifier_info", {
            "classifier_name": "random_forest"
        })

        assert result["status"] == "success"
        assert "description" in result
        assert "category" in result

    def test_execute_get_classifier_info_invalid(self, orchestrator):
        """Test get_classifier_info with invalid classifier."""
        result = orchestrator._execute_tool("get_classifier_info", {
            "classifier_name": "nonexistent"
        })

        assert result["status"] == "error"

    def test_execute_recommend_classifier(self, orchestrator):
        """Test recommend_classifier tool execution."""
        result = orchestrator._execute_tool("recommend_classifier", {
            "priority": "accuracy"
        })

        assert result["status"] == "success"
        assert "recommended" in result
        assert result["recommended"] in list_classifiers()

    def test_execute_select_classifier(self, orchestrator):
        """Test select_classifier tool execution."""
        result = orchestrator._execute_tool("select_classifier", {
            "classifier_name": "random_forest"
        })

        # Should return success or warning (warning if no model file)
        assert result["status"] in ["success", "warning"]
        assert "selected_classifier" in orchestrator.state

    def test_execution_log(self, orchestrator, sample_ecg_file):
        """Test that tool executions are logged."""
        orchestrator._execute_tool("load_ecg", {
            "file_path": sample_ecg_file,
            "sampling_rate": 500
        })

        assert len(orchestrator.execution_log) == 1
        assert orchestrator.execution_log[0]["tool"] == "load_ecg"
        assert "timestamp" in orchestrator.execution_log[0]


class TestOrchestratorClassifierLoading:
    """Tests for classifier model loading."""

    @pytest.fixture
    def trained_model_dir(self):
        """Create a temporary directory with a trained model."""
        import tempfile
        import shutil

        temp_dir = tempfile.mkdtemp()

        # Train and save a model
        np.random.seed(42)
        X = np.random.randn(50, 6)
        y = (X[:, 0] > 0).astype(int)

        clf, scaler, feature_names = train_classifier(
            X, y,
            classifier_name="logistic_regression",
            feature_names=["f1", "f2", "f3", "f4", "f5", "f6"]
        )

        save_classifier(
            clf, scaler,
            Path(temp_dir) / "logistic_regression.joblib",
            "logistic_regression",
            feature_names
        )

        yield temp_dir
        shutil.rmtree(temp_dir)

    def test_load_classifier_from_models_dir(self, trained_model_dir):
        """Test loading classifier from models directory."""
        orchestrator = HRVAnalysisOrchestrator(
            models_dir=trained_model_dir,
            classifier_name="logistic_regression"
        )

        assert orchestrator.classifier is not None
        assert orchestrator.scaler is not None

    def test_select_and_load_classifier(self, trained_model_dir):
        """Test selecting and loading a classifier via tool."""
        orchestrator = HRVAnalysisOrchestrator(models_dir=trained_model_dir)

        result = orchestrator._execute_tool("select_classifier", {
            "classifier_name": "logistic_regression"
        })

        assert result["status"] == "success"
        assert orchestrator.classifier is not None


class TestOrchestratorState:
    """Tests for orchestrator state management."""

    def test_get_state(self):
        """Test getting orchestrator state."""
        orchestrator = HRVAnalysisOrchestrator()

        state = orchestrator.get_state()
        assert isinstance(state, dict)

    def test_get_execution_log(self):
        """Test getting execution log."""
        orchestrator = HRVAnalysisOrchestrator()

        log = orchestrator.get_execution_log()
        assert isinstance(log, list)

    def test_reset(self):
        """Test resetting orchestrator state."""
        orchestrator = HRVAnalysisOrchestrator()

        # Add some state
        orchestrator.state["test"] = "value"
        orchestrator.execution_log.append({"test": "entry"})

        # Reset
        orchestrator.reset()

        assert orchestrator.state == {}
        assert orchestrator.execution_log == []

    def test_get_available_classifiers(self):
        """Test getting available classifiers method."""
        orchestrator = HRVAnalysisOrchestrator()

        classifiers = orchestrator.get_available_classifiers()

        assert len(classifiers) == 20
        assert "random_forest" in classifiers


class TestOrchestratorPipeline:
    """Tests for the complete pipeline."""

    @pytest.fixture
    def orchestrator_with_model(self):
        """Create orchestrator with a trained model."""
        np.random.seed(42)
        X = np.random.randn(50, 6)
        y = (X[:, 0] > 0).astype(int)

        clf, scaler, feature_names = train_classifier(
            X, y,
            classifier_name="logistic_regression",
            feature_names=["sdnn", "rmssd", "pnn50", "lf_power", "hf_power", "lf_hf_ratio"]
        )

        with tempfile.NamedTemporaryFile(suffix='.joblib', delete=False) as f:
            model_path = f.name

        save_classifier(clf, scaler, model_path, "logistic_regression", feature_names)

        orchestrator = HRVAnalysisOrchestrator(model_path=model_path)
        yield orchestrator

        Path(model_path).unlink()

    @pytest.fixture
    def sample_ecg_file_long(self):
        """Create a longer sample ECG file."""
        np.random.seed(42)
        fs = 500
        duration = 180
        t = np.arange(0, duration, 1/fs)
        signal = np.sin(2 * np.pi * 1 * t)

        # Add R-peaks
        for i in range(0, len(signal), fs):
            if i < len(signal):
                signal[i] += 2.0

        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            np.savetxt(f.name, signal)
            temp_path = f.name

        yield temp_path
        Path(temp_path).unlink()

    def test_run_direct_short_signal(self, orchestrator_with_model, sample_ecg_file_long):
        """Test direct pipeline with short signal."""
        # Create a short ECG file
        np.random.seed(42)
        fs = 500
        duration = 60
        t = np.arange(0, duration, 1/fs)
        signal = np.sin(2 * np.pi * 1 * t)

        for i in range(0, len(signal), fs):
            if i < len(signal):
                signal[i] += 2.0

        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            np.savetxt(f.name, signal)
            short_ecg = f.name

        try:
            # Run without report generation (would require reportlab)
            result = orchestrator_with_model._run_direct(
                short_ecg,
                "/tmp/test_report.pdf",
                sampling_rate=500
            )

            # Should get features extracted at least
            assert "features" in orchestrator_with_model.state
        finally:
            Path(short_ecg).unlink()


class TestWindowingBehavior:
    """Tests for windowing behavior."""

    def test_aggregate_predictions_empty(self):
        """Test aggregation with empty results."""
        orchestrator = HRVAnalysisOrchestrator()

        result = orchestrator._aggregate_predictions([])

        assert result["prediction"] == "Unknown"
        assert result["confidence"] == 0.0
        assert result["n_windows"] == 0

    def test_aggregate_predictions_single(self):
        """Test aggregation with single result."""
        orchestrator = HRVAnalysisOrchestrator()

        window_results = [{
            "prediction": {
                "prediction": "Stressed",
                "stress_probability": 0.8
            }
        }]

        result = orchestrator._aggregate_predictions(window_results)

        assert result["prediction"] == "Stressed"
        assert result["n_windows"] == 1

    def test_aggregate_predictions_majority_vote(self):
        """Test majority vote aggregation."""
        orchestrator = HRVAnalysisOrchestrator()

        window_results = [
            {"prediction": {"prediction": "Stressed", "stress_probability": 0.8}},
            {"prediction": {"prediction": "Stressed", "stress_probability": 0.7}},
            {"prediction": {"prediction": "Baseline", "stress_probability": 0.3}},
        ]

        result = orchestrator._aggregate_predictions(window_results)

        assert result["prediction"] == "Stressed"
        assert result["stress_windows"] == 2
        assert result["baseline_windows"] == 1

    def test_aggregate_features_average(self):
        """Test feature averaging."""
        orchestrator = HRVAnalysisOrchestrator()

        window_results = [
            {"features": {"sdnn": 50, "rmssd": 30}},
            {"features": {"sdnn": 60, "rmssd": 40}},
        ]

        result = orchestrator._aggregate_features(window_results)

        assert result["sdnn"] == 55
        assert result["rmssd"] == 35


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
