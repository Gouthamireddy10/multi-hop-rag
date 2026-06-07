from pathlib import Path
import json
import pandas as pd
import numpy as np


INPUT_FILE = Path("data/processed/deliveries_with_pressure_index.csv")
OUTPUT_FILE = Path("outputs/retrieval_inputs/q5_structured_output.json")

QUESTION_ID = "q5"
QUESTION = (
    "Build a pressure-proof opening pair from your 3 seasons using your pressure index. "
    "Justify each selection with at least 2 data points per player one from Cricsheet stats, "
    "one from their Wikipedia page."
)

HIGH_PRESSURE_PERCENTILE = 0.75

MIN_OPENING_BALLS = 80
MIN_HIGH_PRESSURE_BALLS = 25

TOP_K_OPENERS = 10


def require_columns(df, columns):
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in input file: {missing}")


def make_json_safe(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if pd.isna(value):
        return None
    return value


def add_legal_ball_if_missing(df):
    df = df.copy()
    if "batter" not in df.columns:
        if "striker" in df.columns:
            df["batter"] = df["striker"]
        else:
            raise ValueError("Neither 'batter' nor 'striker' column found.")

    if "is_legal_ball" in df.columns:
        return df

    if "wides" in df.columns and "noballs" in df.columns:
        df["is_legal_ball"] = (
            df["wides"].isna() & df["noballs"].isna()
        ).astype(int)
    else:
        df["is_legal_ball"] = 1

    return df


def add_batting_features(df):
    df = df.copy()

    df = add_legal_ball_if_missing(df)

    df["batter_runs"] = df["runs_off_bat"].fillna(0)

    # Balls faced by batter: legal balls only
    df["batter_ball"] = df["is_legal_ball"]

    df["is_four"] = (df["batter_runs"] == 4).astype(int)
    df["is_six"] = (df["batter_runs"] == 6).astype(int)
    df["is_boundary"] = df["batter_runs"].isin([4, 6]).astype(int)

    if "player_dismissed" in df.columns:
        df["batter_dismissed"] = (
            df["player_dismissed"].notna()
            & (df["player_dismissed"] == df["batter"])
        ).astype(int)
    else:
        df["batter_dismissed"] = 0

    return df


def add_delivery_order(df):
    df = df.copy()

    sort_cols = ["match_id", "innings", "over"]

    if "ball" in df.columns:
        sort_cols.append("ball")
    elif "legal_balls_bowled_before_ball" in df.columns:
        sort_cols.append("legal_balls_bowled_before_ball")

    df = df.sort_values(sort_cols).reset_index(drop=True)

    return df


def identify_opening_batters(df):
    """
    Identifies openers per innings.

    Logic:
    For each match + innings, the first legal delivery gives the two opening batters:
    - batter
    - non_striker

    Then all deliveries in that innings faced by those two players are marked as opener deliveries.
    """

    require_columns(df, ["match_id", "innings", "batter", "non_striker"])

    df = df.copy()

    first_legal = (
        df[df["is_legal_ball"] == 1]
        .sort_values(["match_id", "innings", "over", "ball"] if "ball" in df.columns else ["match_id", "innings", "over"])
        .groupby(["match_id", "innings"], as_index=False)
        .first()
    )

    opener_records = []

    for _, row in first_legal.iterrows():
        match_id = row["match_id"]
        innings = row["innings"]

        opener_1 = row["batter"]
        opener_2 = row["non_striker"]

        opener_records.append({
            "match_id": match_id,
            "innings": innings,
            "opener": opener_1
        })

        opener_records.append({
            "match_id": match_id,
            "innings": innings,
            "opener": opener_2
        })

    openers_df = pd.DataFrame(opener_records).drop_duplicates()

    df = df.merge(
        openers_df,
        left_on=["match_id", "innings", "batter"],
        right_on=["match_id", "innings", "opener"],
        how="left"
    )

    df["is_opener_delivery"] = df["opener"].notna().astype(int)

    df = df.drop(columns=["opener"])

    return df


def summarize_opener_performance(df, high_pressure_threshold):
    opener_df = df[
        (df["is_opener_delivery"] == 1) &
        (df["batter_ball"] == 1)
    ].copy()

    if opener_df.empty:
        raise ValueError("No opener deliveries found. Check batter/non_striker columns.")

    opener_df["pressure_band"] = np.where(
        opener_df["pressure_index"] >= high_pressure_threshold,
        "high_pressure",
        "all_pressure"
    )

    all_stats = (
        opener_df
        .groupby("batter")
        .agg(
            opening_balls=("batter_ball", "sum"),
            opening_runs=("batter_runs", "sum"),
            opening_dismissals=("batter_dismissed", "sum"),
            opening_boundaries=("is_boundary", "sum"),
            opening_fours=("is_four", "sum"),
            opening_sixes=("is_six", "sum"),
            opening_avg_pressure=("pressure_index", "mean"),
            matches_as_opener=("match_id", "nunique"),
            batting_teams=("batting_team", lambda x: sorted(set(map(str, x)))),
        )
        .reset_index()
    )

    high_df = opener_df[
        opener_df["pressure_index"] >= high_pressure_threshold
    ].copy()

    high_stats = (
        high_df
        .groupby("batter")
        .agg(
            high_pressure_balls=("batter_ball", "sum"),
            high_pressure_runs=("batter_runs", "sum"),
            high_pressure_dismissals=("batter_dismissed", "sum"),
            high_pressure_boundaries=("is_boundary", "sum"),
            high_pressure_fours=("is_four", "sum"),
            high_pressure_sixes=("is_six", "sum"),
            high_pressure_avg_pressure=("pressure_index", "mean"),
        )
        .reset_index()
    )

    stats = all_stats.merge(high_stats, on="batter", how="left")

    fill_zero_cols = [
        "high_pressure_balls",
        "high_pressure_runs",
        "high_pressure_dismissals",
        "high_pressure_boundaries",
        "high_pressure_fours",
        "high_pressure_sixes",
    ]

    for col in fill_zero_cols:
        stats[col] = stats[col].fillna(0)

    stats["high_pressure_avg_pressure"] = stats["high_pressure_avg_pressure"].fillna(0)

    stats["opening_strike_rate"] = np.where(
        stats["opening_balls"] > 0,
        stats["opening_runs"] / stats["opening_balls"] * 100,
        0
    )

    stats["opening_boundary_percentage"] = np.where(
        stats["opening_balls"] > 0,
        stats["opening_boundaries"] / stats["opening_balls"] * 100,
        0
    )

    stats["high_pressure_strike_rate"] = np.where(
        stats["high_pressure_balls"] > 0,
        stats["high_pressure_runs"] / stats["high_pressure_balls"] * 100,
        0
    )

    stats["high_pressure_boundary_percentage"] = np.where(
        stats["high_pressure_balls"] > 0,
        stats["high_pressure_boundaries"] / stats["high_pressure_balls"] * 100,
        0
    )

    # Runs per dismissal: if never dismissed, use runs as a conservative not-out proxy.
    stats["high_pressure_runs_per_dismissal"] = np.where(
        stats["high_pressure_dismissals"] > 0,
        stats["high_pressure_runs"] / stats["high_pressure_dismissals"],
        stats["high_pressure_runs"]
    )

    stats["opening_runs_per_dismissal"] = np.where(
        stats["opening_dismissals"] > 0,
        stats["opening_runs"] / stats["opening_dismissals"],
        stats["opening_runs"]
    )

    eligible = stats[
        (stats["opening_balls"] >= MIN_OPENING_BALLS) &
        (stats["high_pressure_balls"] >= MIN_HIGH_PRESSURE_BALLS)
    ].copy()

    if eligible.empty:
        raise ValueError(
            "No openers met the minimum sample filters. "
            "Try reducing MIN_OPENING_BALLS or MIN_HIGH_PRESSURE_BALLS."
        )

    # Normalize metrics for pressure-proof score
    for col in [
        "high_pressure_strike_rate",
        "high_pressure_runs_per_dismissal",
        "high_pressure_boundary_percentage",
        "high_pressure_balls",
    ]:
        max_value = eligible[col].max()
        if max_value > 0:
            eligible[f"{col}_norm"] = eligible[col] / max_value
        else:
            eligible[f"{col}_norm"] = 0

    # Score emphasizes high-pressure run-scoring, survival, boundary ability, and sample size.
    eligible["pressure_proof_score"] = (
        0.40 * eligible["high_pressure_strike_rate_norm"]
        + 0.30 * eligible["high_pressure_runs_per_dismissal_norm"]
        + 0.20 * eligible["high_pressure_boundary_percentage_norm"]
        + 0.10 * eligible["high_pressure_balls_norm"]
    )

    eligible = eligible.sort_values(
        "pressure_proof_score",
        ascending=False
    ).reset_index(drop=True)

    return eligible, opener_df


def get_player_examples(opener_df, batter, high_pressure_threshold, max_examples=5):
    player_df = opener_df[
        (opener_df["batter"] == batter) &
        (opener_df["batter_ball"] == 1)
    ].copy()

    high_examples = (
        player_df[player_df["pressure_index"] >= high_pressure_threshold]
        .sort_values("pressure_index", ascending=False)
        .head(max_examples)
    )

    useful_columns = [
        "match_id",
        "season",
        "innings",
        "over",
        "ball",
        "batting_team",
        "bowling_team",
        "batter",
        "bowler",
        "runs_off_bat",
        "player_dismissed",
        "wicket_type",
        "current_score_before_ball",
        "wickets_lost_before_ball",
        "required_run_rate",
        "pressure_index",
    ]

    available_columns = [col for col in useful_columns if col in high_examples.columns]

    records = []

    for record in high_examples[available_columns].to_dict(orient="records"):
        records.append({
            key: make_json_safe(value)
            for key, value in record.items()
        })

    return records


def row_to_player_dict(row, opener_df, high_pressure_threshold):
    return {
        "player": make_json_safe(row["batter"]),
        "batting_teams": row["batting_teams"],
        "matches_as_opener": int(row["matches_as_opener"]),

        "overall_opening_stats": {
            "balls": int(row["opening_balls"]),
            "runs": int(row["opening_runs"]),
            "dismissals": int(row["opening_dismissals"]),
            "strike_rate": round(float(row["opening_strike_rate"]), 4),
            "runs_per_dismissal": round(float(row["opening_runs_per_dismissal"]), 4),
            "boundary_percentage": round(float(row["opening_boundary_percentage"]), 4),
            "avg_pressure_index": round(float(row["opening_avg_pressure"]), 4),
            "fours": int(row["opening_fours"]),
            "sixes": int(row["opening_sixes"]),
        },

        "high_pressure_opening_stats": {
            "balls": int(row["high_pressure_balls"]),
            "runs": int(row["high_pressure_runs"]),
            "dismissals": int(row["high_pressure_dismissals"]),
            "strike_rate": round(float(row["high_pressure_strike_rate"]), 4),
            "runs_per_dismissal": round(float(row["high_pressure_runs_per_dismissal"]), 4),
            "boundary_percentage": round(float(row["high_pressure_boundary_percentage"]), 4),
            "avg_pressure_index": round(float(row["high_pressure_avg_pressure"]), 4),
            "fours": int(row["high_pressure_fours"]),
            "sixes": int(row["high_pressure_sixes"]),
        },

        "pressure_proof_score": round(float(row["pressure_proof_score"]), 4),

        "high_pressure_examples": get_player_examples(
            opener_df=opener_df,
            batter=row["batter"],
            high_pressure_threshold=high_pressure_threshold,
            max_examples=5
        )
    }


def build_retrieval_hint(selected_pair, top_candidates):
    """
    Q5 requires at least one Wikipedia data point per selected player.
    Therefore retrieval should prioritize player pages for the selected opening pair.
    """

    selected_players = [player["player"] for player in selected_pair]
    candidate_players = [player["player"] for player in top_candidates[:5]]

    return {
        "target_source_type": "player",
        "preferred_page_titles": selected_players,
        "target_entities": selected_players,
        "candidate_entities": candidate_players,
        "reason": (
            "Q5 requires one Wikipedia-page data point for each selected opener. "
            "Retrieval should prioritize player pages for the selected opening pair."
        ),
        "suggested_query_focus": [
            "player batting style",
            "IPL career",
            "opening batter role",
            "Indian Premier League performance",
            "career summary"
        ]
    }


def main():
    df = pd.read_csv(INPUT_FILE)

    require_columns(
        df,
        [
            "match_id",
            "season",
            "innings",
            "over",
            "striker",
            "non_striker",
            "batting_team",
            "bowling_team",
            "runs_off_bat",
            "pressure_index",
        ]
    )

    df = add_batting_features(df)
    df = add_delivery_order(df)
    df = identify_opening_batters(df)

    high_pressure_threshold = df["pressure_index"].quantile(HIGH_PRESSURE_PERCENTILE)

    ranked_openers, opener_df = summarize_opener_performance(
        df=df,
        high_pressure_threshold=high_pressure_threshold
    )

    top_candidates = [
        row_to_player_dict(row, opener_df, high_pressure_threshold)
        for _, row in ranked_openers.head(TOP_K_OPENERS).iterrows()
    ]

    selected_pair = top_candidates[:2]

    output_payload = {
        "question_id": QUESTION_ID,
        "question": QUESTION,
        "structured_source": str(INPUT_FILE),
        "method": {
            "opener_identification": (
                "For each innings, the batter and non-striker on the first legal delivery "
                "are treated as the opening pair. All balls faced by those players in that innings "
                "are considered opener deliveries."
            ),
            "high_pressure_definition": {
                "high_pressure": f"pressure_index >= {HIGH_PRESSURE_PERCENTILE * 100:.0f}th percentile",
                "high_pressure_threshold": round(float(high_pressure_threshold), 4),
            },
            "pressure_proof_score_definition": (
                "pressure_proof_score = 0.40 * normalized high-pressure strike rate "
                "+ 0.30 * normalized high-pressure runs per dismissal "
                "+ 0.20 * normalized high-pressure boundary percentage "
                "+ 0.10 * normalized high-pressure balls."
            ),
            "minimum_sample_filter": {
                "min_opening_balls": MIN_OPENING_BALLS,
                "min_high_pressure_balls": MIN_HIGH_PRESSURE_BALLS,
            }
        },
        "selected_opening_pair": selected_pair,
        "top_candidate_openers": top_candidates,
        "retrieval_hint": build_retrieval_hint(
            selected_pair=selected_pair,
            top_candidates=top_candidates
        )
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    print(f"Saved Q5 structured output to: {OUTPUT_FILE}")
    print("\nSelected pressure-proof opening pair:")
    print(json.dumps(output_payload["selected_opening_pair"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()