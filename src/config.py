from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

CRICSHEET_DIR = RAW_DIR / "cricsheet"

SEASONS = [2021, 2022, 2023]

DELIVERIES_FILE = PROCESSED_DIR / "deliveries_all_seasons.csv"
PRESSURE_FILE = PROCESSED_DIR / "pressure_index.csv"