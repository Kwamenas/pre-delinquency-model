"""
pipeline_predict.py — Prediction Pipeline
Pre-Delinquency Early-Warning System (MDL-019 corrected)
---------------------------------------------------------
Runs monthly against fresh borrower snapshots.
Loads the saved model + preprocessor, transforms new data,
scores every borrower, and fires the intervention trigger.

No logic duplicated here — all cleaning, joining, and trigger
logic is called directly from DataIngest, DataTransformation,
and ModelTrainer.
"""

import pickle as pk
import numpy as np
import pandas as pd
from pathlib import Path

from src.logger.log import logging
from src.exception.except_config import CustomException
from src.components.data_ingest import DataIngest
from src.components.data_transformation import DataTransformation
from src.components.model_train import ModelTrainer
from src.path_config.config import FINAL_MODEL_DIR, PREPROCESS_FILE

MODEL_PATH        = FINAL_MODEL_DIR / "model.pkl"
PREPROCESSOR_PATH = PREPROCESS_FILE / "preprocessor.pkl"


class PredictPipeline:

    def __init__(self):
        try:
            logging.info("Loading model and preprocessor...")

            with open(MODEL_PATH, "rb") as f:
                self.model = pk.load(f)

            with open(PREPROCESSOR_PATH, "rb") as f:
                self.preprocessor = pk.load(f)

            logging.info("Model and preprocessor loaded successfully")

        except Exception as e:
            raise CustomException(e)

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Score a fresh borrower snapshot.

        Parameters
        ----------
        df : pd.DataFrame
            New monthly borrower panel — same schema as predelinquency_panel.csv.
            Target column (delinquent_next_90d) is not required for scoring.

        Returns
        -------
        pd.DataFrame
            Identifier columns + pd_score + recommendation.
        """
        try:
            logging.info("=" * 60)
            logging.info("PREDICT PIPELINE STARTED")
            logging.info("=" * 60)

            # ── Step 1: Load external data and join ────────────────────────────
            # Reuse DataIngest methods — normalise dates, pivot, join macro + micro
            ingest = DataIngest()
            macro  = ingest._load_macro()
            micro  = ingest._load_micro()

            df = ingest._normalise_and_join(df, macro, micro)
            logging.info(f"After external join — shape: {df.shape}")

            # ── Step 2: Keep identifiers (already normalised by _normalise_and_join)
            id_cols     = ["customer_id", "snapshot_month", "region"]
            identifiers = df[[c for c in id_cols if c in df.columns]].copy()

            # ── Step 3: Prepare — reuse DataTransformation.prepare() ───────────
            # Handles deduplication, age cleaning, leakage col drop, target sep
            # y will be None — target not present in scoring data
            X, _ = DataTransformation.prepare(df)

            # ── Step 4: Transform with fitted preprocessor (no refit) ──────────
            X_transformed = self.preprocessor.transform(X)
            logging.info(f"Scored {len(X_transformed)} borrowers")

            # ── Step 5: Score ──────────────────────────────────────────────────
            y_proba = self.model.predict_proba(X_transformed)[:, 1]

            # ── Step 6: Apply trigger — reuse ModelTrainer._apply_trigger() ────
            recommendations = ModelTrainer._apply_trigger(y_proba)

            # ── Step 7: Build results ──────────────────────────────────────────
            results                   = identifiers.reset_index(drop=True).copy()
            results["pd_score"]       = y_proba.round(4)
            results["recommendation"] = recommendations

            fired = (recommendations == "FIRE_INTERVENTION").sum()
            logging.info(
                f"Intervention trigger: {fired} / {len(results)} borrowers flagged "
                f"({round(fired / len(results) * 100, 1)}%)"
            )

            logging.info("PREDICT PIPELINE COMPLETE")
            logging.info("=" * 60)

            return results

        except Exception as e:
            raise CustomException(e)