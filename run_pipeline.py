"""CLI for building classifier pipeline."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import warnings
from pathlib import Path

from tqdm import tqdm

# Path bootstrap: lets us run `python run_pipeline.py` without editable install
project_root = Path(__file__).resolve().parent
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

# Suppress warnings early
os.environ["YOLO_VERBOSE"] = "False"
warnings.filterwarnings("ignore", message=".*pin_memory.*")
warnings.filterwarnings("ignore", message=".*requires_grad.*")
warnings.filterwarnings("ignore", message=".*use_reentrant parameter should be passed explicitly.*")
warnings.filterwarnings("ignore", message=r".*torch\.meshgrid: in an upcoming release.*")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
logging.captureWarnings(True)

# Disable gradient computation (inference only)
try:
    import torch

    torch.set_grad_enabled(False)
except ImportError:
    pass

try:
    from buildingclassifier import Pipeline
    from buildingclassifier.utils.image_utils import (
        ensure_dir,
        load_locations_from_data_dir,
        write_jsonl,
        write_predictions_csv,
    )
    from buildingclassifier.utils.logger import configure_logging, get_logger
except ModuleNotFoundError as exc:
    if exc.name and exc.name.startswith("buildingclassifier"):
        print(
            "\n[ERROR] Project package not found.\n"
            "It looks like the project is not installed in editable mode.\n\n"
            "You can fix this by running:\n"
            "    pip install -e .\n\n"
            "Or ensure you are running from the project root directory.\n"
        )
        sys.exit(1)
    missing_module = exc.name or "<unknown>"
    print(
        f"\n[ERROR] Missing Python dependency: {missing_module}\n"
        "The project package was found, but a required dependency is not installed.\n\n"
        "Try one of the following:\n"
        "    pip install -r requirements.txt\n"
        "    pip install -e .\n"
    )
    sys.exit(1)

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments.

    Parameters
    ----------
    None

    Returns
    -------
    argparse.Namespace
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Predict location-level building types from street-view images.",
        epilog=(
            "Runtime stages: (1) initialize pipeline from config, "
            "(2) load locations from data directory, "
            "(3) run per-location inference, "
            "(4) write outputs (JSONL + CSV)."
        ),
    )
    parser.add_argument(
        "--data",
        type=str,
        default="./src/data/tiny_gsv_dataset",
        help="Path to dataset root directory",
    )
    parser.add_argument("--output", type=str, default="./outputs", help="Output directory")
    parser.add_argument(
        "--config", type=str, default="./config/config.yaml", help="Path to YAML config"
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO", help="Log level (DEBUG, INFO, WARNING, ERROR)"
    )
    return parser.parse_args()


def main() -> None:
    """Run pipeline from CLI."""
    # Quiet verbose logs from deps
    logging.getLogger("ultralytics").setLevel(logging.ERROR)
    logging.getLogger("torch").setLevel(logging.ERROR)
    logging.getLogger("PIL").setLevel(logging.ERROR)
    logging.getLogger("transformers").setLevel(logging.ERROR)
    logging.getLogger("easyocr").setLevel(logging.ERROR)

    args = parse_args()
    configure_logging(args.log_level)

    requested_level = getattr(logging, args.log_level.upper(), logging.INFO)
    logging.getLogger().setLevel(logging.WARNING)
    logging.getLogger("buildingclassifier").setLevel(requested_level)
    logging.getLogger(__name__).setLevel(requested_level)
    logging.getLogger("buildingclassifier.models").setLevel(logging.WARNING)
    logging.getLogger("buildingclassifier.pipeline").setLevel(logging.WARNING)
    logging.getLogger("buildingclassifier.models.clip_model").setLevel(logging.WARNING)
    logging.getLogger("buildingclassifier.models.detector").setLevel(logging.WARNING)
    logging.getLogger("buildingclassifier.models.ocr").setLevel(logging.WARNING)

    logger.info("Stage 1/4 | Initializing pipeline from config: %s", args.config)
    pipeline = Pipeline.from_config(args.config)
    logger.info("Stage 1/4 | Pipeline initialized")

    logger.info("Stage 2/4 | Loading data from folder: %s", args.data)
    locations = load_locations_from_data_dir(args.data)
    total_locations = len(locations)
    logger.info("Stage 2/4 | Loaded %s locations", total_locations)

    if total_locations == 0:
        logger.warning("No locations found in %s", args.data)

    logger.info("Stage 3/4 | Running pipeline across locations")
    location_results = []
    progress = tqdm(locations, desc="Stage 3/4 | Locations", unit="loc", dynamic_ncols=True)
    for index, location in enumerate(progress, start=1):
        logger.info("Location %s/%s | %s | started", index, total_locations, location.location_id)
        result = pipeline.run_batch([location], show_image_progress=False)[0]
        progress.set_postfix_str(
            f"{result.location_id} -> {result.prediction} ({result.confidence})"
        )
        location_results.append(result)
        logger.info(
            "Location %s/%s | %s | completed -> %s (%s)",
            index,
            total_locations,
            result.location_id,
            result.prediction,
            result.confidence,
        )

    logger.info("Stage 4/4 | Writing outputs to: %s", args.output)
    output_dir = ensure_dir(args.output)
    intermediate_path = output_dir / "intermediate_results.jsonl"
    predictions_path = output_dir / "predictions.csv"

    write_jsonl(Pipeline.collect_intermediate_records(location_results), intermediate_path)
    write_predictions_csv(Pipeline.collect_prediction_rows(location_results), predictions_path)

    logger.info("Pipeline complete")
    logger.info("Wrote intermediate records to %s", Path(intermediate_path).resolve())
    logger.info("Wrote location predictions to %s", Path(predictions_path).resolve())


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[INFO] Pipeline interrupted by user.")
        sys.exit(130)
