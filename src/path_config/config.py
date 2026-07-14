from pathlib import Path

# ── Project root ───────────────────────────────────────────────────────────
# __file__ is src/path_config/config.py
# .parent       → path_config
# .parent.parent → src
# .parent.parent.parent → DS Project (root)
ROOT_DIR: Path = Path(__file__).resolve().parent.parent.parent

# ── Raw data inputs ────────────────────────────────────────────────────────
DATA_DIR: Path = ROOT_DIR / "data"

PANEL_PATH: Path = DATA_DIR / "predelinquency_panel.csv"
MACRO_PATH: Path = DATA_DIR / "macro_current_gh.csv"
MICRO_PATH: Path = DATA_DIR / "micro_regional_current_gh.csv"

# ── Artifacts (outputs) ────────────────────────────────────────────────────
ARTIFACT_DIR: Path = ROOT_DIR / "artifacts"
INGEST_DIR:   Path = ARTIFACT_DIR / "ingest"
TRANSFORM_DIR: Path = ARTIFACT_DIR / "data_transformation"
TRANSFOMED_FILE: Path= TRANSFORM_DIR / "transformedfiles"
PREPROCESS_FILE: Path= TRANSFORM_DIR / "preprocessedfiles"

# ── Model (outputs) ────────────────────────────────────────────────────

FINAL_MODEL_DIR: Path = ROOT_DIR / "final_model"

#── Predict csv(outputs) ────────────────────────────────────────────────────
PREDICT_OUTPUT: Path = ROOT_DIR / "Predict_Output"