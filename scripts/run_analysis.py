#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Command-line interface for HRV Analysis Agent.

Usage:
    python run_analysis.py --input ecg_data.txt --output report.pdf
    python run_analysis.py --input ecg_data.txt --output report.pdf --config config.yaml
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.orchestrator import HRVAnalysisOrchestrator
from src.utils import setup_logging, load_config


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="HRV Analysis Agent - Analyze ECG data for stress detection"
    )

    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Path to the input ECG data file (.txt)"
    )

    parser.add_argument(
        "--output", "-o",
        required=True,
        help="Path for the output report (.pdf)"
    )

    parser.add_argument(
        "--config", "-c",
        default=None,
        help="Path to configuration file (.yaml)"
    )

    parser.add_argument(
        "--model", "-m",
        default=None,
        help="Path to trained classifier model (.joblib)"
    )

    parser.add_argument(
        "--sampling-rate", "-s",
        type=int,
        default=500,
        help="ECG sampling rate in Hz (default: 500)"
    )

    parser.add_argument(
        "--no-ai",
        action="store_true",
        help="Disable AI-generated interpretation"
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

    # Setup logging
    import logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logger = setup_logging(level=log_level)

    # Validate input file
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"Input file not found: {args.input}")
        sys.exit(1)

    # Load configuration if provided
    config = {}
    if args.config:
        try:
            config = load_config(args.config)
            logger.info(f"Loaded configuration from: {args.config}")
        except Exception as e:
            logger.warning(f"Failed to load config: {e}. Using defaults.")

    # Determine model path
    model_path = args.model
    if model_path is None and "classifier" in config:
        model_path = config["classifier"].get("model_path")

    # Determine sampling rate
    sampling_rate = args.sampling_rate
    if "signal" in config:
        sampling_rate = config["signal"].get("sampling_rate", sampling_rate)

    # Initialize orchestrator
    logger.info("Initializing HRV Analysis Agent...")
    orchestrator = HRVAnalysisOrchestrator(
        model_path=model_path
    )

    # Run analysis
    logger.info(f"Analyzing: {args.input}")
    logger.info(f"Sampling rate: {sampling_rate} Hz")

    try:
        result = orchestrator.run(
            ecg_file=str(input_path),
            output_path=args.output,
            sampling_rate=sampling_rate
        )

        if result.get("status") == "success":
            logger.info(f"Analysis complete!")
            logger.info(f"Report saved to: {result.get('report_path')}")

            # Print summary
            if result.get("features"):
                features = result["features"]
                print("\n--- HRV Summary ---")
                print(f"SDNN: {features.get('sdnn', 0):.2f} ms")
                print(f"RMSSD: {features.get('rmssd', 0):.2f} ms")
                print(f"LF/HF Ratio: {features.get('lf_hf_ratio', 0):.2f}")

            if result.get("prediction"):
                pred = result["prediction"]
                print(f"\nClassification: {pred.get('prediction')}")
                print(f"Confidence: {pred.get('confidence', 0):.1%}")

        else:
            logger.error(f"Analysis failed: {result}")
            sys.exit(1)

    except Exception as e:
        logger.error(f"Error during analysis: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
