"""
run.py — End-to-end pipeline entry point
Pre-Delinquency Early-Warning System (MDL-019 corrected)
---------------------------------------------------------
Runs the full pipeline once:
  1. Ingestion       — load, clean, join external data, split
  2. Transformation  — drop leakage, preprocess, save arrays
  3. Training        — GridSearchCV, evaluate on test, save model
  4. Predict         — score borrowers, save scored_borrowers.csv

In production:
  - Steps 1-3 run quarterly (or on retrain trigger)
  - Step 4 runs monthly against a fresh borrower snapshot
"""

import os
from pathlib import Path
import pandas as pd
from src.logger.log import logging
from src.exception.except_config import CustomException
from src.pipelines.ingest_pipeline import IngestionPipeline
from src.pipelines.transformation_pipe import TransformationPipeline
from src.pipelines.trainer_pipeline import TrainingPipeline
from src.pipelines.predict_pipeline import PredictPipeline
from src.path_config.config import PANEL_PATH,PREDICT_OUTPUT


if __name__ == "__main__":
    try:

        # ── 1. Ingestion ───────────────────────────────────────────────────────
        logging.info("Starting ingestion...")
        train_path, val_path, test_path = IngestionPipeline().run()

        # ── 2. Transformation ──────────────────────────────────────────────────
        logging.info("Starting transformation...")
        TransformationPipeline().run(train_path, val_path, test_path)

        # ── 3. Training ────────────────────────────────────────────────────────
        logging.info("Starting training...")
        best_model, metrics = TrainingPipeline().run()

        # ── 4. Predict ─────────────────────────────────────────────────────────
        # In production replace PANEL_PATH with the new monthly snapshot CSV
        logging.info("Starting prediction...")
        new_data = pd.read_csv(PANEL_PATH).head(500)
        results  = PredictPipeline().run(new_data)

        # Save scored output to CSV
        predict_dir: Path = PREDICT_OUTPUT
        pred_output_file:Path = PREDICT_OUTPUT / "scored_borrowers.csv"
        os.makedirs(predict_dir, exist_ok=True)
        results.to_csv(pred_output_file, index=False)

        logging.info(f"Scored output saved to: {pred_output_file}")
        logging.info(
            f"Flagged: "
            f"{(results['recommendation'] == 'FIRE_INTERVENTION').sum()} / "
            f"{len(results)} borrowers"
        )
        logging.info("END-TO-END PIPELINE COMPLETE")

    except Exception as e:
        raise CustomException(e)