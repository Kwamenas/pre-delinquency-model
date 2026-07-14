from src.exception.except_config import CustomException
from src.logger.log import logging
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
import numpy as np
import optuna
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ── Model type detection ───────────────────────────────────────────────────────

def is_keras(model) -> bool:
    return isinstance(model, tf.keras.Model)


# ── Metrics ────────────────────────────────────────────────────────────────────

def get_metrics(y_true, y_pred, y_proba) -> dict:
    """
    Compute all evaluation metrics.

    Parameters
    ----------
    y_true  : true labels
    y_pred  : predicted class labels (threshold applied) — for accuracy, report, matrix
    y_proba : predicted probabilities for positive class — for ROC-AUC

    Called AFTER the best model is selected — not inside Optuna trials.
    Optuna trials only need roc_auc_score (one number) to decide the next trial.
    get_metrics is the full picture you run once the best model is found.
    """
    try:
        return {
            "roc_auc":               round(roc_auc_score(y_true, y_proba), 4),
            "accuracy":              round(accuracy_score(y_true, y_pred), 4),
            "classification_report": classification_report(y_true, y_pred, digits=3),
            "confusion_matrix":      confusion_matrix(y_true, y_pred),
        }
    except Exception as e:
        raise CustomException(e)


# ── Param suggestion ───────────────────────────────────────────────────────────

def suggest_params(trial, param_space: dict) -> dict:
    """
    Translate a param_space dict into Optuna suggestions.

    Supported formats per key:
      ("int",         low, high)         → trial.suggest_int
      ("float",       low, high)         → trial.suggest_float
      ("float",       low, high, True)   → trial.suggest_float with log=True
      ("categorical", [a, b, c])         → trial.suggest_categorical
    """
    params = {}
    for name, spec in param_space.items():
        kind = spec[0]
        if kind == "int":
            params[name] = trial.suggest_int(name, spec[1], spec[2])
        elif kind == "float":
            log = spec[3] if len(spec) > 3 else False
            params[name] = trial.suggest_float(name, spec[1], spec[2], log=log)
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, spec[1])
    return params


# ── Sklearn objective ──────────────────────────────────────────────────────────

def sklearn_objective(trial, model, param_space, X_train, y_train, X_valid, y_valid):
    """
    Optuna trial for sklearn models.
    Returns val AUC only — Optuna only needs one number per trial.
    get_metrics is not called here — only after the best model is found.
    """
    params = suggest_params(trial, param_space)

    # Handle class_weight=None — Optuna returns string "None" from categorical
    if "class_weight" in params and params["class_weight"] == "None":
        params["class_weight"] = None

    model.set_params(**params)
    model.fit(X_train, y_train)

    y_proba = model.predict_proba(X_valid)[:, 1]
    return roc_auc_score(y_valid, y_proba)


# ── Keras model builder ────────────────────────────────────────────────────────

def build_keras_model(params: dict, input_dim: int):
    """
    Build a fresh Keras model from trial params.
    Called once per trial — Optuna rebuilds from scratch each time
    because Keras models cannot be reset to an untrained state.
    """
    model = Sequential([
        Dense(params["units_1"], activation="relu", input_shape=(input_dim,)),
        Dropout(params["dropout"]),     # Bug fix 1: Dropout not Dense
        Dense(params["units_2"], activation="relu"),
        Dropout(params["dropout"]),     # Bug fix 1: Dropout not Dense
        Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=Adam(learning_rate=params["learning_rate"]),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=["accuracy"],
    )
    return model


# ── Keras objective ────────────────────────────────────────────────────────────

def keras_objectives(trial, param_space, X_train, y_train, X_valid, y_valid):
    """
    Optuna trial for Keras neural networks.
    Builds a fresh model each trial.
    Returns val AUC only — get_metrics is not called here.
    """
    params = suggest_params(trial, param_space)
    model = build_keras_model(params, input_dim=X_train.shape[1])

    es = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=0,
    )

    model.fit(
        X_train, y_train,
        validation_data=(X_valid, y_valid),
        epochs=params.get("epochs", 50),
        batch_size=params.get("batch_size", 64),  # Bug fix 4: comma added
        callbacks=[es],
        verbose=0,
    )

    y_proba = model.predict(X_valid, verbose=0).flatten()
    return roc_auc_score(y_valid, y_proba)


# ── Main function ──────────────────────────────────────────────────────────────

def train_evaluate_model(
    models: dict,
    X_train, y_train,
    X_valid, y_valid,
    param_grid: dict,
    threshold: float = 0.5,
    n_trials: int = 20,
):
    """
    Tune and evaluate all models using Optuna.
    Works for both sklearn models and Keras neural networks.
    Test data is NOT touched here — evaluation on test happens in
    model_trainer after the best model is selected.

    Returns
    -------
    best_estimators : dict  {model_name: best fitted model}
    report          : dict  {model_name: {Train: metrics, Valid: metrics}}
    """
    try:
        best_estimators = {}
        report = {}

        for model_name, model in models.items():
            logging.info(f"Optuna study starting: {model_name} — {n_trials} trials")

            yes_keras = is_keras(model)
            param_space = param_grid[model_name]

            # ── Run Optuna study ───────────────────────────────────────────────
            study = optuna.create_study(direction="maximize")

            if yes_keras:
                study.optimize(
                    lambda trial: keras_objectives(
                        trial, param_space, X_train, y_train, X_valid, y_valid
                    ),
                    n_trials=n_trials,
                )
            else:
                study.optimize(
                    lambda trial: sklearn_objective(
                        trial, model, param_space,   # Bug fix 2: model + param_space added
                        X_train, y_train, X_valid, y_valid
                    ),
                    n_trials=n_trials,
                )

            best_params = study.best_params
            best_val_auc = round(study.best_value, 4)

            logging.info(f"{model_name} best params: {best_params}")
            logging.info(f"{model_name} best val AUC (Optuna): {best_val_auc}")

            # ── Refit best model on full training data ─────────────────────────
            if yes_keras:
                best_model = build_keras_model(best_params, input_dim=X_train.shape[1])
                es = EarlyStopping(
                    monitor="val_loss",
                    patience=5,
                    restore_best_weights=True,
                    verbose=0,
                )
                best_model.fit(
                    X_train, y_train,
                    validation_data=(X_valid, y_valid),
                    epochs=best_params.get("epochs", 50),
                    batch_size=best_params.get("batch_size", 64),  # Bug fix 4: comma added
                    callbacks=[es],
                    verbose=0,
                )
            else:
                # Bug fix 3: refit always runs — not inside class_weight check
                if "class_weight" in best_params and best_params["class_weight"] == "None":
                    best_params["class_weight"] = None

                model.set_params(**best_params)
                model.fit(X_train, y_train)
                best_model = model

            # Bug fix 5: store best model — was missing entirely
            best_estimators[model_name] = best_model

            # ── Evaluate on train and val — test NOT touched here ──────────────
            # get_metrics is called here — after best model is found and refit.
            # Not inside the Optuna trial — trials only need one number (AUC).
            scores = {}
            for split_name, X_split, y_split in [
                ("Train", X_train, y_train),
                ("Valid", X_valid, y_valid),
            ]:
                if yes_keras:
                    y_proba = best_model.predict(X_split, verbose=0).flatten()
                else:
                    y_proba = best_model.predict_proba(X_split)[:, 1]

                y_pred = (y_proba >= threshold).astype(int)
                scores[split_name] = get_metrics(y_split, y_pred, y_proba)

                logging.info(
                    f"{model_name} | {split_name} — "
                    f"AUC: {scores[split_name]['roc_auc']} | "
                    f"Accuracy: {scores[split_name]['accuracy']}"
                )

            report[model_name] = scores

        return best_estimators, report

    except Exception as e:
        raise CustomException(e)
