# SPDX-License-Identifier: Apache-2.0
"""Unit tests for report generator non-visual functionality."""

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.tools import report_generator
from src.tools.report_generator import (
    generate_interpretation,
    generate_report,
    REPORTLAB_AVAILABLE,
    ANTHROPIC_AVAILABLE,
)


class TestAvailabilityConstants:
    """Tests for availability constants."""

    def test_reportlab_available_is_boolean(self):
        """Test that REPORTLAB_AVAILABLE is a boolean."""
        assert isinstance(REPORTLAB_AVAILABLE, bool)

    def test_anthropic_available_is_boolean(self):
        """Test that ANTHROPIC_AVAILABLE is a boolean."""
        assert isinstance(ANTHROPIC_AVAILABLE, bool)


class TestGenerateInterpretation:
    """Tests for generate_interpretation function."""

    def test_interpretation_without_anthropic(self):
        """Test interpretation when anthropic package is not available."""
        features = {"sdnn": 50.0, "rmssd": 30.0}
        prediction = {"prediction": "baseline", "confidence": 0.9}

        with patch.object(report_generator, 'ANTHROPIC_AVAILABLE', False):
            result = generate_interpretation(features, prediction)

        assert "discussion" in result
        assert "conclusion" in result
        assert "anthropic package not installed" in result["discussion"]

    def test_interpretation_without_api_key(self):
        """Test interpretation when API key is not set."""
        features = {"sdnn": 50.0, "rmssd": 30.0}
        prediction = {"prediction": "baseline", "confidence": 0.9}

        # Temporarily unset API key
        original_key = os.environ.get("ANTHROPIC_API_KEY")
        if "ANTHROPIC_API_KEY" in os.environ:
            del os.environ["ANTHROPIC_API_KEY"]

        try:
            with patch.object(report_generator, 'ANTHROPIC_AVAILABLE', True):
                result = generate_interpretation(features, prediction)

            assert "discussion" in result
            assert "conclusion" in result
            assert "ANTHROPIC_API_KEY not set" in result["discussion"]
        finally:
            # Restore original key
            if original_key is not None:
                os.environ["ANTHROPIC_API_KEY"] = original_key

    def test_interpretation_returns_dict(self):
        """Test that interpretation always returns a dict with required keys."""
        features = {"sdnn": 50.0, "rmssd": 30.0, "pnn50": 15.0, "mean_hr": 70.0}
        prediction = {"prediction": "baseline", "confidence": 0.9}

        with patch.object(report_generator, 'ANTHROPIC_AVAILABLE', False):
            result = generate_interpretation(features, prediction)

        assert isinstance(result, dict)
        assert "discussion" in result
        assert "conclusion" in result
        assert isinstance(result["discussion"], str)
        assert isinstance(result["conclusion"], str)


class TestGenerateReportTextFallback:
    """Tests for text fallback when reportlab is not available."""

    @pytest.fixture
    def sample_data(self):
        """Create sample data for report generation."""
        np.random.seed(42)
        signal = np.random.randn(5000)
        return {
            "ecg_data": {
                "signal": signal,
                "sampling_rate": 500,
                "duration_sec": 10.0,
            },
            "processed": {
                "filtered_signal": signal,
                "sampling_rate": 500,
                "r_peaks": np.array([100, 600, 1100, 1600, 2100]),
                "rr_intervals": np.array([1000, 1000, 1000, 1000]),
            },
            "features": {
                "sdnn": 45.5,
                "rmssd": 32.1,
                "pnn50": 12.3,
                "mean_hr": 72.5,
                "lf_power": 1200.0,
                "hf_power": 800.0,
                "lf_hf_ratio": 1.5,
            },
            "prediction": {
                "prediction": "baseline",
                "confidence": 0.85,
                "stress_probability": 0.15,
                "baseline_probability": 0.85,
            },
        }

    def test_text_fallback_creates_files(self, sample_data):
        """Test that text fallback creates .txt and .png files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "report.pdf"

            with patch.object(report_generator, 'REPORTLAB_AVAILABLE', False):
                with patch.object(report_generator, 'ANTHROPIC_AVAILABLE', False):
                    result = generate_report(
                        sample_data["ecg_data"],
                        sample_data["processed"],
                        sample_data["features"],
                        sample_data["prediction"],
                        output_path,
                        include_ai_interpretation=False,
                    )

            # Should return path to .txt file
            assert result.endswith('.txt')
            assert Path(result).exists()

            # Check .png file was also created
            png_path = Path(result).with_suffix('.png')
            assert png_path.exists()

    def test_text_fallback_content(self, sample_data):
        """Test that text fallback report contains expected sections."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "report.pdf"

            with patch.object(report_generator, 'REPORTLAB_AVAILABLE', False):
                with patch.object(report_generator, 'ANTHROPIC_AVAILABLE', False):
                    result = generate_report(
                        sample_data["ecg_data"],
                        sample_data["processed"],
                        sample_data["features"],
                        sample_data["prediction"],
                        output_path,
                        include_ai_interpretation=False,
                    )

            with open(result, 'r') as f:
                content = f.read()

            assert "HRV ANALYSIS REPORT" in content
            assert "HRV FEATURES" in content
            assert "CLASSIFICATION" in content
            assert "DISCUSSION" in content
            assert "CONCLUSION" in content
            assert "sdnn:" in content
            assert "baseline" in content

    def test_text_fallback_feature_values(self, sample_data):
        """Test that text fallback contains actual feature values."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "report.pdf"

            with patch.object(report_generator, 'REPORTLAB_AVAILABLE', False):
                with patch.object(report_generator, 'ANTHROPIC_AVAILABLE', False):
                    result = generate_report(
                        sample_data["ecg_data"],
                        sample_data["processed"],
                        sample_data["features"],
                        sample_data["prediction"],
                        output_path,
                        include_ai_interpretation=False,
                    )

            with open(result, 'r') as f:
                content = f.read()

            # Check specific values are in the report
            assert "45.50" in content  # sdnn
            assert "32.10" in content  # rmssd
            assert "85.0%" in content  # confidence


class TestGenerateReportWithoutAI:
    """Tests for report generation without AI interpretation."""

    @pytest.fixture
    def sample_data(self):
        """Create sample data for report generation."""
        np.random.seed(42)
        signal = np.random.randn(5000)
        return {
            "ecg_data": {
                "signal": signal,
                "sampling_rate": 500,
                "duration_sec": 10.0,
            },
            "processed": {
                "filtered_signal": signal,
                "sampling_rate": 500,
                "r_peaks": np.array([100, 600, 1100, 1600, 2100]),
                "rr_intervals": np.array([1000, 1000, 1000, 1000]),
            },
            "features": {
                "sdnn": 45.5,
                "rmssd": 32.1,
                "pnn50": 12.3,
                "mean_hr": 72.5,
                "lf_power": 1200.0,
                "hf_power": 800.0,
                "lf_hf_ratio": 1.5,
            },
            "prediction": {
                "prediction": "stressed",
                "confidence": 0.75,
                "stress_probability": 0.75,
                "baseline_probability": 0.25,
            },
        }

    def test_report_without_ai_interpretation(self, sample_data):
        """Test report generation with AI interpretation disabled."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "report.pdf"

            with patch.object(report_generator, 'REPORTLAB_AVAILABLE', False):
                result = generate_report(
                    sample_data["ecg_data"],
                    sample_data["processed"],
                    sample_data["features"],
                    sample_data["prediction"],
                    output_path,
                    include_ai_interpretation=False,
                )

            with open(result, 'r') as f:
                content = f.read()

            assert "AI interpretation not requested" in content

    def test_report_creates_parent_directory(self, sample_data):
        """Test that report generation creates parent directories."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "nested" / "deep" / "report.pdf"

            with patch.object(report_generator, 'REPORTLAB_AVAILABLE', False):
                with patch.object(report_generator, 'ANTHROPIC_AVAILABLE', False):
                    result = generate_report(
                        sample_data["ecg_data"],
                        sample_data["processed"],
                        sample_data["features"],
                        sample_data["prediction"],
                        output_path,
                        include_ai_interpretation=False,
                    )

            assert Path(result).exists()
            assert Path(result).parent.name == "deep"


class TestGenerateReportPDF:
    """Tests for PDF report generation when reportlab is available."""

    @pytest.fixture
    def sample_data(self):
        """Create sample data for report generation."""
        np.random.seed(42)
        signal = np.random.randn(5000)
        return {
            "ecg_data": {
                "signal": signal,
                "sampling_rate": 500,
                "duration_sec": 10.0,
            },
            "processed": {
                "filtered_signal": signal,
                "sampling_rate": 500,
                "r_peaks": np.array([100, 600, 1100, 1600, 2100]),
                "rr_intervals": np.array([1000, 1000, 1000, 1000]),
            },
            "features": {
                "sdnn": 45.5,
                "rmssd": 32.1,
                "pnn50": 12.3,
                "mean_hr": 72.5,
                "lf_power": 1200.0,
                "hf_power": 800.0,
                "lf_hf_ratio": 1.5,
            },
            "prediction": {
                "prediction": "baseline",
                "confidence": 0.85,
                "stress_probability": 0.15,
                "baseline_probability": 0.85,
            },
        }

    @pytest.mark.skipif(not REPORTLAB_AVAILABLE, reason="reportlab not installed")
    def test_pdf_generation(self, sample_data):
        """Test PDF generation when reportlab is available."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "report.pdf"

            with patch.object(report_generator, 'ANTHROPIC_AVAILABLE', False):
                result = generate_report(
                    sample_data["ecg_data"],
                    sample_data["processed"],
                    sample_data["features"],
                    sample_data["prediction"],
                    output_path,
                    include_ai_interpretation=False,
                )

            assert result.endswith('.pdf')
            assert Path(result).exists()
            # PDF should have some content
            assert Path(result).stat().st_size > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
