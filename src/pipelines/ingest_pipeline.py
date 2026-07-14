"""
pipeline_ingestion.py — Ingestion Pipeline
Pre-Delinquency Early-Warning System (MDL-019 corrected)
"""

from src.logger.log import logging
from src.exception.except_config import CustomException
from src.components.data_ingest import DataIngest


class IngestionPipeline:

    def run(self):
        try:
            logging.info("=" * 60)
            logging.info("INGESTION PIPELINE STARTED")
            logging.info("=" * 60)

            data_ingest = DataIngest()

            df    = data_ingest._load_panel()
            macro = data_ingest._load_macro()
            micro = data_ingest._load_micro()

            df = data_ingest._normalise_and_join(df, macro, micro)
            df = data_ingest._filter_outcome_window(df)

            train_path, val_path, test_path = data_ingest._split_and_save(df)

            logging.info("INGESTION PIPELINE COMPLETE")
            logging.info("=" * 60)

            return train_path, val_path, test_path

        except Exception as e:
            raise CustomException(e)