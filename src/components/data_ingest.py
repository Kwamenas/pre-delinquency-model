"""
data_ingest.py — Data Ingestion Component
Pre-Delinquency Early-Warning System (MDL-019 corrected)
Author: Nii Adjei Sowah  |  Manager, Data Science & AI
---------------------------------------------------------
Responsibilities:
  1. Load raw panel + external data files from DATA_DIR
  2. Normalise snapshot_month to YYYY-MM (must happen before any date logic)
  3. Join macro indicators (on snapshot_month)
  4. Join micro-regional indicators (on snapshot_month + region)
  5. Remove rows where 90-day outcome window is not yet complete
  6. Split into train / validation / test and save to INGEST_DIR

Does NOT: deduplicate, impute, remove leakage features, encode categoricals.
          All of that belongs in data_transformation.py
"""

import os
import pandas as pd
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime
from dateutil.relativedelta import relativedelta

from src.logger.log import logging
from src.exception.except_config import CustomException
from src.path_config.config import (
    PANEL_PATH,
    MACRO_PATH,
    MICRO_PATH,
    INGEST_DIR,
)

# ── Constants ──────────────────────────────────────────────────────────────────
EXTRACT_DATE          = datetime(2026, 1, 15)
OUTCOME_WINDOW_MONTHS = 3

TRAIN_SIZE = 0.70
VAL_SIZE   = 0.15
TEST_SIZE  = 0.15


# ── Config dataclass ───────────────────────────────────────────────────────────
@dataclass
class DataIngestConfig():
    artifact_dir: Path = INGEST_DIR
    train_path:   Path = INGEST_DIR / "train.csv"
    val_path:     Path = INGEST_DIR / "val.csv"
    test_path:    Path = INGEST_DIR / "test.csv"
    full_path:    Path = INGEST_DIR / "full_clean.csv"


# ── Main class ─────────────────────────────────────────────────────────────────
class DataIngest():

    def __init__(self):
        try:
            self.config = DataIngestConfig()
            os.makedirs(self.config.artifact_dir, exist_ok=True)
            logging.info(f"DataIngest initialised — artifact dir: {self.config.artifact_dir}")
        except Exception as e:
            raise CustomException(e)

    # ── Static helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def normalise_snapshot_month(val: str) -> str:
        """
        Normalise a single snapshot_month value to YYYY-MM.
        Called via .apply() so receives one value at a time — not a Series.

        Handles three formats found in the warehouse:
          YYYY-MM      e.g. 2025-01    → keep as-is
          MM/YYYY      e.g. 01/2025    → reorder
          YYYY/MM/01   e.g. 2025/01/01 → parse and reformat
        """
        val = str(val).strip()

        if len(val) == 7 and val[4] == "-":       # YYYY-MM — already correct
            return val

        if len(val) == 7 and val[2] == "/":       # MM/YYYY — reorder
            mm, yyyy = val.split("/")
            return f"{yyyy}-{mm.zfill(2)}"

        try:                                       # YYYY/MM/01 — let pandas parse
            return pd.to_datetime(val).strftime("%Y-%m")
        except Exception:
            return None

    @staticmethod
    def has_complete_outcome(snapshot_month: str) -> bool:
        """
        Return True only if the full 90-day outcome window had elapsed
        by the extract date (2026-01-15).

        Oct-2025 → window closes Jan-2026 → only 15 days observed → False
        Nov-2025 → window closes Feb-2026 → not reached           → False
        Dec-2025 → window closes Mar-2026 → not reached           → False
        Sep-2025 → window closes Dec-2025 → fully elapsed         → True
        """
        try:
            snap         = datetime.strptime(snapshot_month, "%Y-%m")
            window_close = snap + relativedelta(months=OUTCOME_WINDOW_MONTHS)
            return window_close <= EXTRACT_DATE
        except Exception:
            return False
        
    @staticmethod
    def _pivot_long_to_wide(df: pd.DataFrame, index_cols: list) -> pd.DataFrame:
        wide = df.pivot_table(
            index=index_cols,
            columns="indicator",
            values="value",
            aggfunc="first"
        ).reset_index()
        wide.columns.name = None
        return wide

    # ── Step 1: Load panel ─────────────────────────────────────────────────────



    def _load_panel(self) -> pd.DataFrame:
        try:
            logging.info(f"Loading panel from: {PANEL_PATH}")
            df = pd.read_csv(PANEL_PATH, dtype={"customer_id": str, "loan_id": str})
            logging.info(f"Panel loaded — shape: {df.shape}")
            return df
        except Exception as e:
            raise CustomException(e)

    # ── Step 2: Load external data ─────────────────────────────────────────────

    def _load_macro(self) -> pd.DataFrame:
        """
        Load national macro indicators and normalise reference_month.

        VINTAGE NOTE: This file holds current-snapshot values only.
        No historical vintage was ever captured. We use today's macro values
        as a proxy for past snapshot months because:
          (a) structural macro indicators are slow-moving month-to-month
          (b) no point-in-time historical source exists
        This is documented as a model limitation. In production, each monthly
        pull must be timestamped and stored to build a proper vintage history.
        """
        try:
            logging.info(f"Loading macro indicators from: {MACRO_PATH}")
            df = pd.read_csv(MACRO_PATH)
            df["reference_month"] = df["reference_month"].apply(
                self.normalise_snapshot_month
            )
            df = self._pivot_long_to_wide(df, index_cols=["reference_month"])
            logging.info(f"Macro loaded — shape after pivot: {df.shape}")
            logging.info(f"Macro columns: {df.columns.tolist()}")
            logging.info(f"Macro loaded — shape: {df.shape}")
            return df
        except Exception as e:
            raise CustomException(e)

    def _load_micro(self) -> pd.DataFrame:
        """
        Load regional micro-credit indicators and normalise reference_month.
        Joins to panel on (snapshot_month, region).
        Same vintage caveat as macro applies.
        """
        try:
            logging.info(f"Loading micro-regional indicators from: {MICRO_PATH}")
            df = pd.read_csv(MICRO_PATH)
            df["reference_month"] = df["reference_month"].apply(
                self.normalise_snapshot_month
            )
            df = self._pivot_long_to_wide(df, index_cols=["reference_month", "region"])
            logging.info(f"Micro loaded — shape after pivot: {df.shape}")
            logging.info(f"Micro columns: {df.columns.tolist()}")
            return df
        except Exception as e:
            raise CustomException(e)

    # ── Step 3: Normalise panel dates + join external ──────────────────────────

    def _normalise_and_join(
        self,
        df: pd.DataFrame,
        macro: pd.DataFrame,
        micro: pd.DataFrame,
    ) -> pd.DataFrame:
        try:
            # Normalise panel snapshot_month FIRST — everything downstream keys on it
            logging.info("Normalising panel snapshot_month...")
            df["snapshot_month"] = df["snapshot_month"].apply(
                self.normalise_snapshot_month
            )
            unique_months = sorted(df["snapshot_month"].dropna().unique())
            logging.info(f"Normalised — {len(unique_months)} unique months: {unique_months}")

            # Macro join — on snapshot_month
            macro = macro.rename(columns={"reference_month": "snapshot_month"})
            df    = df.merge(macro, on="snapshot_month", how="left")
            logging.info(f"After macro join — shape: {df.shape}")

            # Micro join — on snapshot_month + region
            micro = micro.rename(columns={"reference_month": "snapshot_month"})
            df    = df.merge(micro, on=["snapshot_month", "region"], how="left")
            logging.info(f"After micro join — shape: {df.shape}")

            return df
        except Exception as e:
            raise CustomException(e)

    # ── Step 4: Remove incomplete outcome windows ──────────────────────────────

    def _filter_outcome_window(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Drop rows where the 90-day outcome window had not fully elapsed
        by the extract date. Training on these rows means training on
        labels that are not actually known yet — a form of data leakage.

        Affected: Oct, Nov, Dec 2025
        """
        try:
            before = len(df)
            df     = df[df["snapshot_month"].apply(self.has_complete_outcome)]
            df     = df.reset_index(drop=True)
            logging.info(
                f"Outcome window filter: removed {before - len(df)} rows "
                f"(Oct / Nov / Dec 2025 — labels not yet observable)"
            )
            logging.info(f"Rows remaining: {len(df)}")
            return df
        except Exception as e:
            raise CustomException(e)

    # ── Step 5: Temporal split + save ──────────────────────────────────────────

    def _split_and_save(self, df: pd.DataFrame):
        """
        Time-sorted split — older months train, newer months validate and test.
        This mirrors production: the model always scores future months using
        a model trained on past months. Never shuffle time-series data.

        Split: 70% train | 15% val | 15% test
        """
        try:
            df = df.sort_values("snapshot_month").reset_index(drop=True)

            n         = len(df)
            train_end = int(n * TRAIN_SIZE)
            val_end   = int(n * (TRAIN_SIZE + VAL_SIZE))

            train = df.iloc[:train_end]
            val   = df.iloc[train_end:val_end]
            test  = df.iloc[val_end:]

            logging.info(
                f"Split — train: {len(train)} | val: {len(val)} | test: {len(test)}"
            )
            logging.info(
                f"Train months: {train['snapshot_month'].min()} → "
                f"{train['snapshot_month'].max()}"
            )
            logging.info(
                f"Val months:   {val['snapshot_month'].min()} → "
                f"{val['snapshot_month'].max()}"
            )
            logging.info(
                f"Test months:  {test['snapshot_month'].min()} → "
                f"{test['snapshot_month'].max()}"
            )

            df.to_csv(self.config.full_path,  index=False)
            train.to_csv(self.config.train_path, index=False)
            val.to_csv(self.config.val_path,     index=False)
            test.to_csv(self.config.test_path,   index=False)

            logging.info(f"Saved → {self.config.full_path}")
            logging.info(f"Saved → {self.config.train_path}")
            logging.info(f"Saved → {self.config.val_path}")
            logging.info(f"Saved → {self.config.test_path}")

            return self.config.train_path, self.config.val_path, self.config.test_path

        except Exception as e:
            raise CustomException(e)