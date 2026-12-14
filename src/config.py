from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "Glacial lake of Afghanistan 2010" / "data" / "GL_2010.shp"
MODEL_PATH = ROOT / "models" / "rf_afghan_hazard.joblib"

NUM_COLS = ["latitude", "longitude", "area", "altitude", "gdist"]
CAT_COLS = ["basin", "sub_basin", "gfed"]
FEATURES = NUM_COLS + CAT_COLS
THRESHOLD = 0.50

BASIN_SUBBASINS = {
    "Kabul": ["Ghorband", "Kunar", "Laghman", "Upper Panjsher"],
    "Panj Amo": ["Kokcha", "Lower Panj", "Taloqan", "Upper Kunduz", "Upper Panj"],
}

GFED_LABELS = {
    "0": "0 - Non-glacier-fed",
    "1": "1 - Indirectly glacier-fed",
    "2": "2 - Directly glacier-fed",
}
