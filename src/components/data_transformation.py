"""

---------------------------------------------------------
Responsibilities:
  1. Drop identifier, compliance, and leakage columns
  2. Clean age outliers (impossible values → NaN)
  3. Separate target from features
  4. Build and fit preprocessor (impute + scale numerics, encode categoricals)
  5. Transform train / val / test and save as .npy arrays
  6. Save fitted preprocessor as .pkl for inference

Does NOT: load raw files, join external data, filter outcome windows.
          All of that belongs in data_ingest.py
"""

import os
import pickle as pk
import numpy as np
import pandas as pd
from pandas import DataFrame
from pathlib import Path
from dataclasses import dataclass

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

from src.logger.log import logging
from src.exception.except_config import CustomException
from src.path_config.config import TRANSFORM_DIR, TRANSFOMED_FILE, PREPROCESS_FILE
from src.utils.main_utils.calls_utils import save_numpy


# ── Constants ──────────────────────────────────────────────────────────────────

# Columns dropped before any modelling
# - Identifiers    : customer_id, loan_id, snapshot_month
# - Compliance     : disability_status (Ghana DPA 2012 s.60)
# - Bias/leakage   : gender (dropped for fairness per original model card)
# - TARGET LEAKAGE : collections_contact_30d — collections only contacts a
#                    customer once they are already slipping. Knowing this at
#                    prediction time means the model has the answer before the
#                    exam. Must be removed.
# - TARGET LEAKAGE : late_fee_count_l30d — fees accumulate because a customer
#                    is already missing payments. Same leakage mechanism.
# - SELECTION BIAS : prior_outreach_flag — RMs chose who to call (not random).
#                    Including this contaminates the model with RM judgement,
#                    not borrower risk signal.

COLS_TO_DROP = [
    "customer_id",
    "loan_id",
    "snapshot_month",          # time index — not a predictive feature
    "disability_status",       # Ghana DPA 2012 s.60 — Special Personal Data
    "gender",                  # fairness — per original model card decision
    "collections_contact_30d", # TARGET LEAKAGE
    "late_fee_count_l30d",     # TARGET LEAKAGE
    "prior_outreach_flag",     # SELECTION BIAS — non-random RM assignment
    "delinquent_next_90d",     # target — separated before preprocessing
]

TARGET_COL = "delinquent_next_90d"

IMPOSSIBLE_AGES = {-3, 0, 7, 121, 999}   # per data dictionary


# ── Config dataclass ───────────────────────────────────────────────────────────

@dataclass
class DataTransformationConfig():
    data_transformation_dir: Path = TRANSFORM_DIR
    transformed_file:        Path = TRANSFOMED_FILE
    preprocessed_dir:        Path = PREPROCESS_FILE
    preprocessor_file_path:  Path = PREPROCESS_FILE / "preprocessor.pkl"


# ── Main class ─────────────────────────────────────────────────────────────────

class DataTransformation():

    def __init__(self):
        try:
            self.config = DataTransformationConfig()
            os.makedirs(self.config.data_transformation_dir, exist_ok=True)
            os.makedirs(self.config.transformed_file,        exist_ok=True)
            os.makedirs(self.config.preprocessed_dir,        exist_ok=True)  # dir not file
            logging.info("DataTransformation initialised")
        except Exception as e:
            raise CustomException(e)

    # ── Step 1: Clean age outliers ─────────────────────────────────────────────

    @staticmethod
    def clean_age(df: DataFrame) -> DataFrame:
        """
        Null out impossible age values before the imputer handles them.
        Row is kept — only the age value is nulled.
        Imputer will fill with median downstream.
        """
        if "age" in df.columns:
            bad_mask = df["age"].isin(IMPOSSIBLE_AGES)
            n_bad = bad_mask.sum()
            df = df.copy()
            df.loc[bad_mask, "age"] = np.nan
            logging.info(f"Age outliers nulled: {n_bad} rows affected")
        return df

    # ── Step 2: Build preprocessor ────────────────────────────────────────────

    @staticmethod
    def build_preprocessor(df: DataFrame) -> ColumnTransformer:
        """
        Detect numeric and categorical columns and build the preprocessor.

        Numeric  → median imputation → StandardScaler
        Categorical → most_frequent imputation → OneHotEncoder
        """
        num_features = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
        cat_features = df.select_dtypes(include=["object"]).columns.tolist()

        logging.info(f"Numeric features  ({len(num_features)}): {num_features}")
        logging.info(f"Categorical features ({len(cat_features)}): {cat_features}")

        transformers = []

        if num_features:
            num_pipeline = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler()
            )
            transformers.append(("num_pipeline", num_pipeline, num_features))

        if cat_features:
            cat_pipeline = make_pipeline(
                SimpleImputer(strategy="most_frequent"),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            )
            transformers.append(("cat_pipeline", cat_pipeline, cat_features))

        preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
        return preprocessor

    # ── Step 3: Load + prepare a single split ─────────────────────────────────

    @staticmethod
    def prepare(source) -> tuple:
        """
        Accepts either a file path (Path) or an in-memory DataFrame.
        Deduplicates, cleans age, separates target, drops leakage columns.
        Returns (X, y).
        """
        if isinstance(source, pd.DataFrame):
            df = source.copy()
        else:
            df = pd.read_csv(source, dtype={"customer_id": str, "loan_id": str})

        # Deduplicate
        before = len(df)
        df = df.drop_duplicates(subset=["customer_id", "snapshot_month"])
        if len(df) < before:
            logging.info(f"Deduplication removed {before - len(df)} rows")

        # Clean age outliers
        df = DataTransformation.clean_age(df)

        # Separate target — handle scoring data where target may not exist
        if TARGET_COL in df.columns:
            y = df[TARGET_COL].to_numpy()
        else:
            y = None

        X = df.drop(columns=COLS_TO_DROP, errors="ignore")

        return X, y
    # ── Orchestrator ───────────────────────────────────────────────────────────

    def initiate_transformation(
        self,
        train_path: Path,
        valid_path: Path,
        test_path:  Path,
    ):
        try:
            logging.info("DATA TRANSFORMATION STARTED")

            # Load and prepare all three splits
            X_train, y_train = self.prepare(train_path)
            X_valid, y_valid = self.prepare(valid_path)
            X_test,  y_test  = self.prepare(test_path)

            logging.info(
                f"Shapes after prep — "
                f"train: {X_train.shape} | "
                f"valid: {X_valid.shape} | "
                f"test:  {X_test.shape}"
            )

            # Build preprocessor on training data only — never fit on val/test
            preprocessor = self.build_preprocessor(X_train)

            X_train_t = preprocessor.fit_transform(X_train)
            X_valid_t = preprocessor.transform(X_valid)
            X_test_t  = preprocessor.transform(X_test)

            logging.info(
                f"Shapes after transform — "
                f"train: {X_train_t.shape} | "
                f"valid: {X_valid_t.shape} | "
                f"test:  {X_test_t.shape}"
            )

            # Concatenate features + target and save as .npy
            train_arr = np.concatenate(
                (X_train_t.astype(float), y_train.reshape(-1, 1)), axis=1
            )
            valid_arr = np.concatenate(
                (X_valid_t.astype(float), y_valid.reshape(-1, 1)), axis=1
            )
            test_arr = np.concatenate(
                (X_test_t.astype(float), y_test.reshape(-1, 1)), axis=1
            )

            save_numpy(self.config.transformed_file / "train.npy", train_arr)
            save_numpy(self.config.transformed_file / "valid.npy", valid_arr)
            save_numpy(self.config.transformed_file / "test.npy",  test_arr)
            logging.info(f"Transformed arrays saved to: {self.config.transformed_file}")

            # Save fitted preprocessor
            with open(self.config.preprocessor_file_path, "wb") as f:
                pk.dump(preprocessor, f)
            logging.info(f"Preprocessor saved to: {self.config.preprocessor_file_path}")

            logging.info("DATA TRANSFORMATION COMPLETE")
            logging.info("=" * 60)

            return train_arr, valid_arr, test_arr

        except Exception as e:
            raise CustomException(e)