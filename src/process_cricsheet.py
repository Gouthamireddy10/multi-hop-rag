from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw/cricsheet")
PROCESSED_DIR = Path("data/processed")
OUTPUT_FILE = PROCESSED_DIR / "deliveries_all_seasons.csv"

SEASONS = ["2024", "2025", "2026"]


def load_season_csvs(season: str) -> pd.DataFrame:
    season_dir = RAW_DIR / season

    if not season_dir.exists():
        raise FileNotFoundError(f"Season folder not found: {season_dir}")

    # Get only normal match CSVs, skip *_info.csv
    csv_files = [
        file_path
        for file_path in season_dir.glob("*.csv")
        if not file_path.stem.endswith("_info")
    ]

    if not csv_files:
        raise FileNotFoundError(f"No match CSV files found in: {season_dir}")

    season_dfs = []

    for file_path in csv_files:
        print(f"Reading match file: {file_path.name}")

        df = pd.read_csv(file_path)
        df["season"] = int(season)
        df["source_file"] = file_path.name

        season_dfs.append(df)

    return pd.concat(season_dfs, ignore_index=True)


def main():
    all_dfs = []

    for season in SEASONS:
        print(f"\nReading season {season}...")
        season_df = load_season_csvs(season)
        all_dfs.append(season_df)

    deliveries_df = pd.concat(all_dfs, ignore_index=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    deliveries_df.to_csv(OUTPUT_FILE, index=False)

    print(f"\nSaved combined file to: {OUTPUT_FILE}")
    print(f"Total rows: {len(deliveries_df)}")
    print(f"Total columns: {len(deliveries_df.columns)}")
    print("Columns:", list(deliveries_df.columns))
    

    df = pd.read_csv(OUTPUT_FILE)

    df.to_parquet(PROCESSED_DIR/"deliveries_all_seasons.parquet", index=False)


if __name__ == "__main__":
    main()