"""
pipeline_transformation.py — Transformation Pipeline
Pre-Delinquency Early-Warning System (MDL-019 corrected)
"""

from pathlib import Path
from src.logger.log import logging
from src.exception.except_config import CustomException
from src.components.data_transformation import DataTransformation


class TransformationPipeline:

    def run(self, train_path: Path, val_path: Path, test_path: Path):
        try:
            logging.info("=" * 60)
            logging.info("TRANSFORMATION PIPELINE STARTED")
            logging.info("=" * 60)

            transformation = DataTransformation()

            train_arr, valid_arr, test_arr = transformation.initiate_transformation(
                train_path, val_path, test_path
            )

            logging.info("TRANSFORMATION PIPELINE COMPLETE")
            logging.info("=" * 60)

            return train_arr, valid_arr, test_arr

        except Exception as e:
            raise CustomException(e)