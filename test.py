from src.logger.log import logging
from src.exception.except_config import CustomException
from src.components.data_ingest import DataIngest
from src.components.model_train import ModelTrainer
from src.components.data_transformation import DataTransformation


if __name__ == "__main__":
    logging.info(f"\nStarting data ingestion process...")

    data_ingest=DataIngest()

    df=data_ingest._load_panel()
    macro=data_ingest._load_macro()
    micro=data_ingest._load_micro()

    df=data_ingest._normalise_and_join(df,macro,micro)
    df=data_ingest._filter_outcome_window(df)
    
    train_path, val_path, test_path = data_ingest._split_and_save(df)

    logging.info(f"\nIngestion complete.")

# ── Transformation ─────────────────────────────────────────────────────
    logging.info("Starting transformation...")
    transformation=DataTransformation()

    train_arr, valid_arr, test_arr =transformation.initiate_transformation(
        train_path, val_path, test_path
    )

    logging.info("Pipeline complete.")


# ── Model Trainer ─────────────────────────────────────────────────────
    model_train=ModelTrainer()
    X_train, y_train, X_valid, y_valid, X_test, y_test=model_train.load_splits()
    best_model, best_model_name = model_train.train_and_select(X_train, y_train, X_valid, y_valid)


