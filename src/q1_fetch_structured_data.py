from pathlib import Path
import json
import pandas as pd
import numpy as np

# ----------------------------
# QUESTION 1
# ----------------------------
INPUT_FILE = Path("data/processed/deliveries_with_pressure_index.csv")
OUTPUT_DIR = Path("outputs/retrieval_inputs")
OUTPUT_FILE = OUTPUT_DIR / "q1_structured_output.json"


OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def build_top_death_bowler_candidates(input_file: Path, output_file: Path, top_k: int = 3):
    df = pd.read_csv(input_file)

    required_columns = [
        "over",
        "is_legal_ball",
        "bowling_team",
        "bowler",
        "runs_off_bat",
        "wides",
        "noballs",
        "wicket_type",
        "pressure_index",
    ]

    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Death overs: overs 16 to 20 in cricket language.
    # In Cricsheet, over is usually 0-indexed, so over >= 15 means 16th over onwards.
    death_df = df[
        (df["over"] >= 15) &
        (df["is_legal_ball"] == 1)
    ].copy()

    if death_df.empty:
        raise ValueError("No death-over deliveries found.")

    # Bowling runs conceded:
    # runs_off_bat + wides + noballs
    # byes and legbyes are not charged to bowler.
    death_df["bowler_runs_conceded"] = (
        death_df["runs_off_bat"].fillna(0)
        + death_df["wides"].fillna(0)
        + death_df["noballs"].fillna(0)
    )

    # Wickets credited to bowler.
    non_bowler_wickets = [
        "run out",
        "retired hurt",
        "retired out",
        "obstructing the field",
    ]

    death_df["bowler_wicket"] = np.where(
        death_df["wicket_type"].notna()
        & ~death_df["wicket_type"].isin(non_bowler_wickets),
        1,
        0
    )

    # Team totals in death overs
    team_totals = (
        death_df
        .groupby("bowling_team")
        .agg(
            team_death_balls=("is_legal_ball", "sum"),
            team_death_wickets=("bowler_wicket", "sum"),
            team_death_runs=("bowler_runs_conceded", "sum"),
            team_avg_pressure=("pressure_index", "mean"),
        )
        .reset_index()
    )

    # Bowler totals within each bowling team
    bowler_totals = (
        death_df
        .groupby(["bowling_team", "bowler"])
        .agg(
            bowler_death_balls=("is_legal_ball", "sum"),
            bowler_death_wickets=("bowler_wicket", "sum"),
            bowler_death_runs=("bowler_runs_conceded", "sum"),
            bowler_avg_pressure=("pressure_index", "mean"),
        )
        .reset_index()
    )

    dependency_df = bowler_totals.merge(
        team_totals,
        on="bowling_team",
        how="left"
    )

    dependency_df["death_ball_share"] = (
        dependency_df["bowler_death_balls"]
        / dependency_df["team_death_balls"]
    )

    dependency_df["death_wicket_share"] = np.where(
        dependency_df["team_death_wickets"] > 0,
        dependency_df["bowler_death_wickets"] / dependency_df["team_death_wickets"],
        0
    )

    dependency_df["normalized_pressure"] = (
        dependency_df["bowler_avg_pressure"] / 100
    ).clip(0, 1)

    dependency_df["dependency_score"] = (
        0.50 * dependency_df["death_ball_share"]
        + 0.30 * dependency_df["death_wicket_share"]
        + 0.20 * dependency_df["normalized_pressure"]
    )

    # Minimum sample filter.
    # Change this depending on your dataset size.
    dependency_df = dependency_df[
        dependency_df["bowler_death_balls"] >= 60
    ].copy()

    top_candidates = (
        dependency_df
        .sort_values("dependency_score", ascending=False)
        .head(top_k)
        .copy()
    )

    results = []

    for rank, row in enumerate(top_candidates.to_dict(orient="records"), start=1):
        bowler_name = row["bowler"]
        bowling_team = row["bowling_team"]

        results.append({
            "rank": rank,
            "bowling_team": bowling_team,
            "bowler": bowler_name,

            "structured_metrics": {
                "bowler_death_balls": int(row["bowler_death_balls"]),
                "team_death_balls": int(row["team_death_balls"]),
                "death_ball_share": round(float(row["death_ball_share"]), 4),

                "bowler_death_wickets": int(row["bowler_death_wickets"]),
                "team_death_wickets": int(row["team_death_wickets"]),
                "death_wicket_share": round(float(row["death_wicket_share"]), 4),

                "bowler_death_runs": int(row["bowler_death_runs"]),
                "team_death_runs": int(row["team_death_runs"]),

                "bowler_avg_pressure": round(float(row["bowler_avg_pressure"]), 4),
                "dependency_score": round(float(row["dependency_score"]), 4),
            },

            "wikipedia_retrieval": {
                "page_type": "player",
                "preferred_page_title": bowler_name,
                "queries": [
                    f"{bowler_name} bowling style death overs IPL",
                    f"{bowler_name} yorker death bowling development",
                    f"{bowler_name} Indian Premier League bowling career"
                ],
                "top_k_chunks": 3
            }
        })

    output_payload = {
        "question_id": "q1",
        "question": (
            "Which IPL team has been most dependent on a single bowler in death overs "
            "across the 3 chosen seasons, and what does that bowler's Wikipedia page "
            "reveal about how they developed as a death-over specialist?"
        ),
        "structured_source": str(input_file),
        "method": {
            "death_overs_definition": "over >= 15 and legal ball only",
            "dependency_score_formula": (
                "0.50 * death_ball_share + "
                "0.30 * death_wicket_share + "
                "0.20 * normalized_avg_pressure_index"
            ),
            "minimum_death_balls_filter": 60,
            "top_k_candidates": top_k
        },
        "candidates": results
    }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=4, ensure_ascii=False)

    print(f"Saved top {top_k} death-over bowler candidates to: {output_file}")

    return output_payload


if __name__ == "__main__":
    payload = build_top_death_bowler_candidates(
        input_file=INPUT_FILE,
        output_file=OUTPUT_FILE,
        top_k=3
    )

    print(json.dumps(payload["candidates"], indent=4, ensure_ascii=False))


