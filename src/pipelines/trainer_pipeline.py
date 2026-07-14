"""
Pre-Delinquency Early-Warning System (MDL-019 corrected)
---------------------------------------------------------
Runs once (or quarterly on retrain trigger).
Finds the best model, evaluates on test, saves model.pkl.
Does NOT score new production data — that is pipeline_predict.py
"""

from src.logger.log import logging
from src.exception.except_config import CustomException
from src.components.model_train import ModelTrainer


class TrainingPipeline:

    def run(self):
        try:
            logging.info("=" * 60)
            logging.info("TRAINING PIPELINE STARTED")
            logging.info("=" * 60)

            model_train = ModelTrainer()

            # Load all splits
            X_train, y_train, X_valid, y_valid, X_test, y_test = model_train.load_splits()

            # Train + select best model on train/val only
            best_model, best_model_name = model_train.train_and_select(
                X_train, y_train, X_valid, y_valid
            )

            # Evaluate on test — once, after model is already selected
            metrics, y_proba = model_train.evaluate_on_test(
                best_model, X_test, y_test
            )

            logging.info("TRAINING PIPELINE COMPLETE")
            logging.info("=" * 60)

            return best_model, metrics

        except Exception as e:
            raise CustomException(e)