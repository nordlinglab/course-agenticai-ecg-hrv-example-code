# SPDX-License-Identifier: Apache-2.0
"""Utility functions for HRV Analysis Agent."""

import logging
import os
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import yaml


def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[str] = None
) -> logging.Logger:
    """
    Set up logging configuration.

    Args:
        level: Logging level (default: INFO)
        log_file: Optional file path for logging

    Returns:
        logging.Logger: Configured logger
    """
    logger = logging.getLogger("hrv_agent")
    logger.setLevel(level)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    # File handler (optional)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(console_format)
        logger.addHandler(file_handler)

    return logger


def load_config(config_path: Union[str, Path]) -> dict:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to the configuration file

    Returns:
        dict: Configuration dictionary

    Raises:
        FileNotFoundError: If config file doesn't exist
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    return config or {}


def validate_ecg_data(
    data: np.ndarray,
    sampling_rate: int = 500,
    min_duration: float = 60.0,
    max_duration: float = 3600.0
) -> dict:
    """
    Validate ECG data quality.

    Args:
        data: ECG signal array
        sampling_rate: Sampling rate in Hz
        min_duration: Minimum acceptable duration in seconds
        max_duration: Maximum acceptable duration in seconds

    Returns:
        dict: Validation results with 'valid' boolean and 'issues' list
    """
    issues = []

    # Check for empty data
    if len(data) == 0:
        issues.append("Data is empty")
        return {"valid": False, "issues": issues}

    # Check duration
    duration = len(data) / sampling_rate
    if duration < min_duration:
        issues.append(f"Duration ({duration:.1f}s) is below minimum ({min_duration}s)")
    if duration > max_duration:
        issues.append(f"Duration ({duration:.1f}s) exceeds maximum ({max_duration}s)")

    # Check for NaN/Inf values
    nan_count = np.sum(np.isnan(data))
    if nan_count > 0:
        issues.append(f"Data contains {nan_count} NaN values")

    inf_count = np.sum(np.isinf(data))
    if inf_count > 0:
        issues.append(f"Data contains {inf_count} infinite values")

    # Check for flat signal (no variation)
    if np.std(data) < 1e-10:
        issues.append("Signal appears to be flat (no variation)")

    # Check for extreme values (potential clipping)
    max_val = np.max(np.abs(data))
    if max_val > 10:  # Assuming normalized or mV scale
        issues.append(f"Signal has extreme values (max: {max_val:.2f})")

    # Check for saturation
    unique_vals = len(np.unique(data))
    if unique_vals < 10:
        issues.append(f"Signal may be saturated (only {unique_vals} unique values)")

    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "duration_sec": duration,
        "n_samples": len(data),
        "mean": float(np.mean(data)),
        "std": float(np.std(data)),
        "min": float(np.min(data)),
        "max": float(np.max(data)),
    }


def normalize_signal(data: np.ndarray) -> np.ndarray:
    """
    Normalize signal to zero mean and unit variance.

    Args:
        data: Input signal

    Returns:
        np.ndarray: Normalized signal
    """
    mean = np.mean(data)
    std = np.std(data)

    if std < 1e-10:
        return data - mean

    return (data - mean) / std


def get_env_variable(name: str, default: Optional[str] = None) -> Optional[str]:
    """
    Get environment variable with optional default.

    Args:
        name: Environment variable name
        default: Default value if not set

    Returns:
        str or None: Environment variable value
    """
    return os.environ.get(name, default)


def ensure_directory(path: Union[str, Path]) -> Path:
    """
    Ensure a directory exists, creating it if necessary.

    Args:
        path: Directory path

    Returns:
        Path: The directory path
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
