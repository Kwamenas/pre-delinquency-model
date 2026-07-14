"""
Responsibilities:
  1. Load transformed .npy arrays
  2. Split into X / y for each split
  3. Run GridSearchCV on train — val used for evaluation only
  4. Select best model by validation AUC
  5. Save best model as .pkl
  6. Evaluate best model on test (once, never during search)
  6. Fire intervention flag where pd_score >= 0.5
  
"""

import os
import pickle as pk
import numpy as np
from pathlib import Path
from dataclasses import dataclass

from sklearn.ensemble import HistGradientBoostingClassifier
from tensorflow.keras.models import Sequential

from src.components.data_transformation import DataTransformationConfig
from src.logger.log import logging
from src.exception.except_config import CustomException
from src.utils.main_utils.calls_utils import load_numpy
from src.utils.ml_utils.ml_calls import train_evaluate_model, get_metrics,is_keras
from src.path_config.config import FINAL_MODEL_DIR


THRESHOLD = 0.5


# ── Config ─────────────────────────────────────────────────────────────────────

@dataclass
class ModelConfig():
    final_model_dir: Path = FINAL_MODEL_DIR
    model_path:      Path = FINAL_MODEL_DIR / "model.pkl"
    nn_model_path:   Path=FINAL_MODEL_DIR/"model.keras"


# ── Trainer ────────────────────────────────────────────────────────────────────

class ModelTrainer():

    def __init__(self):
        try:
            self.config    = ModelConfig()
            self.transform = DataTransformationConfig()
            os.makedirs(self.config.final_model_dir, exist_ok=True)
            logging.info("ModelTrainer initialised")
        except Exception as e:
            raise CustomException(e)

    # ── Step 1: Load arrays ────────────────────────────────────────────────────

    def load_splits(self):
        try:
            logging.info("Loading transformed arrays...")
            train_arr = load_numpy(self.transform.transformed_file / "train.npy")
            valid_arr = load_numpy(self.transform.transformed_file / "valid.npy")
            test_arr  = load_numpy(self.transform.transformed_file / "test.npy")

            X_train, y_train = train_arr[:, :-1], train_arr[:, -1]
            X_valid, y_valid = valid_arr[:, :-1], valid_arr[:, -1]
            X_test,  y_test  = test_arr[:,  :-1], test_arr[:,  -1]

            logging.info(
                f"Loaded — train: {X_train.shape} | "
                f"valid: {X_valid.shape} | test: {X_test.shape}"
            )
            return X_train, y_train, X_valid, y_valid, X_test, y_test

        except Exception as e:
            raise CustomException(e)

    # ── Step 2: Train + select best model ─────────────────────────────────────

    def train_and_select(self, X_train, y_train, X_valid, y_valid):
        try:
            models = {
                "HistGradientBoostingClassifier": HistGradientBoostingClassifier(),
                "NeuralNetwork": Sequential(),

            }

            param_grid = {
                "HistGradientBoostingClassifier": {
                    "max_iter":     ("int",100, 300),
                    "learning_rate":     ("float",0.01,0.1,True),
                    "max_depth":         ("int",3, 6),
                    "min_samples_leaf":  ("int",10,50),
                    "l2_regularization": ("float",0.0, 1.0),
                    "class_weight":      ("categorical",["balanced", None]),
                },
                "NeuralNetwork":{
                    "learning_rate": ("float", 1e-4,1e-1,True),
                    "units_1":("int", 16,128),
                    "units_2":("int",8,64),
                    "dropout":("float",0.0,0.5),
                    "epochs":("int",20,100),
                    "batch_size":("categorical",[32,64,128])
                }
            }

            best_estimators, report = train_evaluate_model(
                models=models,
                X_train=X_train, y_train=y_train,
                X_valid=X_valid, y_valid=y_valid,
                param_grid=param_grid,
                threshold=THRESHOLD,
                n_trials=20,
            )

            # Select best model by validation AUC
            best_model_name = max(
                report,
                key=lambda name: report[name]["Valid"]["roc_auc"]
            )
            best_model = best_estimators[best_model_name]

            logging.info(
                f"Best model: {best_model_name} — "
                f"Val AUC: {report[best_model_name]['Valid']['roc_auc']}"
            )

            if is_keras(best_model):
                best_model.save(self.config.nn_model_path)
                logging.info(f"Neural Network saved to: {self.config.nn_model_path}")
            else:
                with open(self.config.model_path, "wb") as f:
                    pk.dump(best_model, f)
                logging.info(f"Model saved to: {self.config.model_path}")

            logging.info("MODEL TRAINING COMPLETE")

            return best_model, best_model_name
        

        except Exception as e:
            raise CustomException(e)

    # ── Step 3: Evaluate on test (once, never during search) ──────────────────

    def evaluate_on_test(self, model, X_test, y_test):
        """
        Test data is only touched here — after the best model is already chosen.
        This gives an honest estimate of real-world performance.
        """
        try:
            if is_keras(model):
                y_proba=model.predict(X_test,verbose=0).flatten()
            else:
                y_proba = model.predict_proba(X_test)[:, 1]
            y_pred  = (y_proba >= THRESHOLD).astype(int)

            metrics = get_metrics(y_test, y_pred, y_proba)

            logging.info("=" * 60)
            logging.info("FINAL TEST PERFORMANCE (MDL-019 corrected)")
            logging.info("=" * 60)
            logging.info(f"ROC-AUC  : {metrics['roc_auc']}")
            logging.info(f"Accuracy : {metrics['accuracy']}")
            logging.info(f"Confusion matrix:\n{metrics['confusion_matrix']}")
            logging.info(f"Classification report:\n{metrics['classification_report']}")
            logging.info("=" * 60)

            return metrics, y_proba

        except Exception as e:
            raise CustomException(e)

    # ── Step 4: Fire intervention trigger ─────────────────────────────────────

    @staticmethod
    def _apply_trigger(y_proba: np.ndarray, threshold: float = THRESHOLD) -> np.ndarray:
        """
        Apply the intervention decision rule.
        pd_score >= 0.5 → FIRE_INTERVENTION
        pd_score <  0.5 → NO_ACTION

        Test data is never exposed to the model during training —
        this scoring happens only after the final model is selected
        and evaluated, so there is no leakage.
        """
        return np.where(y_proba >= threshold, "FIRE_INTERVENTION", "NO_ACTION")