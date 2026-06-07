from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

RAW_DIR = Path("data/raw/cricsheet")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = PROCESSED_DIR / "deliveries_all_seasons.csv"
PRESSURE_OUTPUT_FILE = PROCESSED_DIR / "deliveries_with_pressure_params.csv"

SEASONS = [2024, 2025, 2026]

# You can later replace this with venue-wise par score
PAR_SCORE = 180


def get_phase(over):
    if over < 6:
        return "powerplay"
    elif over < 15:
        return "middle"
    else:
        return "death"


def phase_pressure_value(phase):
    if phase == "powerplay":
        return 0.30
    elif phase == "middle":
        return 0.50
    else:
        return 1.00


def process_match(file_path, season):
    df = pd.read_csv(file_path)

    df["season"] = int(season)
    df["source_file"] = file_path.name
    df["match_id"] = file_path.stem

    # Basic required columns from Cricsheet CSV
    df["total_runs"] = df["runs_off_bat"].fillna(0) + df["extras"].fillna(0)

    # Legal ball: wides are not legal balls. No-balls are also not legal balls.
    df["is_legal_ball"] = (
        df["wides"].isna() & df["noballs"].isna()
    ).astype(int)

    # Wicket flag
    df["is_wicket"] = df["player_dismissed"].notna().astype(int)

    # Over number from ball column
    # Example: ball = 19.5 means over = 19
    df["over"] = df["ball"].astype(float).astype(int)

    # First innings total
    first_innings_total = df.loc[df["innings"] == 1, "total_runs"].sum()

    # Target for second innings
    target = first_innings_total + 1
    df["target"] = np.where(df["innings"] == 2, target, np.nan)

    processed_innings = []

    for innings_no, innings_df in df.groupby("innings", sort=False):
        innings_df = innings_df.copy().reset_index(drop=True)

        # Score before each delivery
        innings_df["current_score_before_ball"] = innings_df["total_runs"].cumsum() - innings_df["total_runs"]
       

        # Wickets lost before each delivery
        innings_df["wickets_lost_before_ball"] = innings_df["is_wicket"].cumsum() - innings_df["is_wicket"]

        # Legal balls bowled before each delivery
        innings_df["legal_balls_bowled_before_ball"] = (
            innings_df["is_legal_ball"].cumsum() - innings_df["is_legal_ball"]
        )

        # Balls remaining before delivery
        innings_df["balls_remaining_before_ball"] = (
            120 - innings_df["legal_balls_bowled_before_ball"]
        ).clip(lower=0)

        innings_df["overs_remaining_before_ball"] = (
            innings_df["balls_remaining_before_ball"] / 6
        )

        # current run rate
        overs_bowled_before_ball = innings_df["legal_balls_bowled_before_ball"] / 6

        innings_df["current_run_rate"] = np.where(
            overs_bowled_before_ball > 0,
            innings_df["current_score_before_ball"] / overs_bowled_before_ball,
            0
        )

        # Runs needed
        if innings_no == 1:
            # First innings: runs needed to reach par score
            innings_df["runs_needed_before_ball"] = (
                PAR_SCORE - innings_df["current_score_before_ball"]
            ).clip(lower=0)

        else:
            # Second innings: runs needed to chase target
            innings_df["runs_needed_before_ball"] = (
                target - innings_df["current_score_before_ball"]
            ).clip(lower=0)

        # Required run rate
        innings_df["required_run_rate"] = np.where(
            innings_df["overs_remaining_before_ball"] > 0,
            innings_df["runs_needed_before_ball"] / innings_df["overs_remaining_before_ball"],
            0
        )
        innings_df["required_run_rate_capped"] = innings_df["required_run_rate"].clip(upper=36)

        # Match phase
        innings_df["phase"] = innings_df["over"].apply(get_phase)
        innings_df["phase_pressure"] = innings_df["phase"].apply(phase_pressure_value)

        # Dot ball
        innings_df["is_dot_ball"] = (
            (innings_df["total_runs"] == 0) & (innings_df["is_legal_ball"] == 1)
        ).astype(int)

        # Recent dot balls in previous 6 deliveries
        innings_df["recent_dots_last_6"] = (
            innings_df["is_dot_ball"]
            .shift(1)
            .rolling(window=6, min_periods=1)
            .sum()
            .fillna(0)
        )

        # Recent wickets in previous 6 deliveries
        innings_df["recent_wickets_last_6"] = (
            innings_df["is_wicket"]
            .shift(1)
            .rolling(window=6, min_periods=1)
            .sum()
            .fillna(0)
        )

        # Normalized pressure parameters
        #innings_df["rrr_pressure"] = (innings_df["required_run_rate"] / 15).clip(0, 1)
        innings_df["rrr_pressure"] = (innings_df["required_run_rate_capped"] / 36).clip(0, 1)

        innings_df["balls_remaining_pressure"] = (
            1 - innings_df["balls_remaining_before_ball"] / 120
        ).clip(0, 1)

        innings_df["wicket_pressure"] = (
            innings_df["wickets_lost_before_ball"] / 10
        ).clip(0, 1)

        innings_df["recent_dot_pressure"] = (
            innings_df["recent_dots_last_6"] / 6
        ).clip(0, 1)

        innings_df["recent_wicket_pressure"] = (
            innings_df["recent_wickets_last_6"] / 3
        ).clip(0, 1)

        innings_df["recent_pressure"] = (
            0.5 * innings_df["recent_dot_pressure"]
            + 0.5 * innings_df["recent_wicket_pressure"]
        ).clip(0, 1)

        processed_innings.append(innings_df)

    match_df = pd.concat(processed_innings, ignore_index=True)

    return match_df


all_matches = []

for season in SEASONS:
    season_dir = RAW_DIR / str(season)

    if not season_dir.exists():
        raise FileNotFoundError(f"Season folder not found: {season_dir}")

    csv_files = [
        file_path
        for file_path in season_dir.glob("*.csv")
        if not file_path.stem.endswith("_info")
    ]

    if not csv_files:
        raise FileNotFoundError(f"No match CSV files found in: {season_dir}")

    for file_path in csv_files:
        print(f"Processing season {season}, match file: {file_path.name}")
        match_df = process_match(file_path, season)
        all_matches.append(match_df)


final_df = pd.concat(all_matches, ignore_index=True)

final_df.to_csv(PRESSURE_OUTPUT_FILE, index=False)

print("Saved:", PRESSURE_OUTPUT_FILE)
print(final_df.head())
print(final_df.columns)

# Replace inf values in component columns before pressure calculation
pressure_cols = [
    "rrr_pressure",
    "current_run_rate",
    "wicket_pressure",
    "phase_pressure",
    "recent_pressure"
]

for col in pressure_cols:
    final_df[col] = pd.to_numeric(final_df[col], errors="coerce")
    final_df[col] = final_df[col].replace([np.inf, -np.inf], np.nan)
    final_df[col] = final_df[col].fillna(0)

# Better: create a normalized run-rate gap pressure
# Do not directly subtract raw current_run_rate from normalized rrr_pressure
final_df["run_rate_gap"] = (
    final_df["required_run_rate_capped"] - final_df["current_run_rate"]
).clip(lower=0)

final_df["run_rate_gap_pressure"] = (
    final_df["run_rate_gap"] / 36
).clip(0, 1)


# max_gap = final_df["run_rate_gap_pressure"].max()

# if max_gap > 0:
#     final_df["run_rate_gap_pressure"] = final_df["run_rate_gap_pressure"] / max_gap
# else:
#     final_df["run_rate_gap_pressure"] = 0

# Pressure Index
final_df["pressure_index"] = 100 * (
    0.25 * final_df["rrr_pressure"]
    + 0.10 * final_df["run_rate_gap_pressure"]
    + 0.25 * final_df["wicket_pressure"]
    + 0.20 * final_df["phase_pressure"]
    + 0.20 * final_df["recent_pressure"]
)

# Clean final pressure_index
final_df["pressure_index"] = final_df["pressure_index"].replace(
    [np.inf, -np.inf],
    np.nan
)

# Either drop invalid pressure rows
final_df = final_df.dropna(subset=["pressure_index"]).copy()

# Save
final_df.to_csv(PROCESSED_DIR / "deliveries_with_pressure_index_2.csv", index=False)

# Sort and inspect
df_sorted = final_df.sort_values(by="pressure_index", ascending=False)

pd.set_option("display.max_columns", None)
print(df_sorted.head())

# Correct phase order based on your actual values
phase_order = ["powerplay", "middle", "death"]

phase_summary = final_df.groupby("phase")["pressure_index"].agg(
    count="count",
    mean="mean",
    median="median",
    min="min",
    max="max",
    std="std"
).reset_index()

phase_summary["phase"] = pd.Categorical(
    phase_summary["phase"],
    categories=phase_order,
    ordered=True
)

phase_summary = phase_summary.sort_values("phase")

print(phase_summary)

# Histograms: one image per phase
for phase in phase_order:
    phase_data = final_df.loc[
        final_df["phase"] == phase,
        "pressure_index"
    ]

    phase_data = phase_data.replace([np.inf, -np.inf], np.nan).dropna()

    print(phase, "rows:", len(phase_data))

    if phase_data.empty:
        print(f"Skipping {phase}, no valid pressure_index values.")
        continue

    plt.figure(figsize=(8, 5))
    plt.hist(phase_data, bins=30)
    plt.xlabel("Pressure Index")
    plt.ylabel("Number of Deliveries")
    plt.title(f"Pressure Index Distribution - {phase}")
    plt.tight_layout()
    plt.savefig("outputs/pressure_distribution_hist{phase}.png", dpi=300)
    plt.show()

# Boxplot: all phases together
boxplot_data = []

for phase in phase_order:
    phase_data = final_df.loc[
        final_df["phase"] == phase,
        "pressure_index"
    ]

    phase_data = phase_data.replace([np.inf, -np.inf], np.nan).dropna()

    if not phase_data.empty:
        boxplot_data.append(phase_data)

plt.figure(figsize=(8, 5))
plt.boxplot(boxplot_data, labels=phase_order)
plt.xlabel("Match Phase")
plt.ylabel("Pressure Index")
plt.title("Pressure Index Distribution Across Match Phases")
plt.tight_layout()
plt.savefig("outputs/pressure_phase_distribution_boxplot.png", dpi=300)
plt.show()
