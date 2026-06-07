from pathlib import Path
import json
import pandas as pd
import numpy as np


INPUT_FILE = Path("data/processed/deliveries_with_pressure_index.csv")
OUTPUT_FILE = Path("outputs/retrieval_inputs/q3_structured_output.json")

QUESTION_ID = "q3"
QUESTION = (
    "Which batsman performs most differently when your pressure index is in the top 10% "
    "versus the bottom 10% of its distribution?"
)

TOP_PERCENTILE = 0.90
BOTTOM_PERCENTILE = 0.10

# Minimum sample size in both pressure bands.
# You can reduce this if too many batters are filtered out.
MIN_BALLS_HIGH_PRESSURE = 20
MIN_BALLS_LOW_PRESSURE = 20

TOP_K_BATTERS = 10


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


def add_batting_columns(df):
    df = df.copy()
    # Cricsheet uses "striker"; the rest of this script uses "batter"
    if "batter" not in df.columns:
        if "striker" in df.columns:
            df["batter"] = df["striker"]
        else:
            raise ValueError("Neither 'batter' nor 'striker' column found.")

    # Legal ball: wides do not count as balls faced by batter.
    # No-balls also do not count as balls faced.
    if "is_legal_ball" not in df.columns:
        if "wides" in df.columns and "noballs" in df.columns:
            df["is_legal_ball"] = (
                df["wides"].isna() & df["noballs"].isna()
            ).astype(int)
        else:
            df["is_legal_ball"] = 1

    # Batter ball: legal delivery faced by batter.
    df["batter_ball"] = df["is_legal_ball"]

    # Runs credited to batter.
    if "runs_off_bat" not in df.columns:
        raise ValueError("Column 'runs_off_bat' is required for batting analysis.")

    df["batter_runs"] = df["runs_off_bat"].fillna(0)

    # Boundary by batter only.
    df["is_four"] = (df["batter_runs"] == 4).astype(int)
    df["is_six"] = (df["batter_runs"] == 6).astype(int)
    df["is_boundary"] = df["batter_runs"].isin([4, 6]).astype(int)

    # Batter dismissal.
    # Only count dismissal when the batter on strike is dismissed.
    # If player_dismissed exists but it is non-striker run out, don't count against batter.
    if "player_dismissed" in df.columns:
        df["batter_dismissed"] = (
            df["player_dismissed"].notna()
            & (df["player_dismissed"] == df["batter"])
        ).astype(int)
    else:
        df["batter_dismissed"] = 0

    return df


def classify_pressure_bands(df):
    df = df.copy()

    high_threshold = df["pressure_index"].quantile(TOP_PERCENTILE)
    low_threshold = df["pressure_index"].quantile(BOTTOM_PERCENTILE)

    df["pressure_band"] = np.where(
        df["pressure_index"] >= high_threshold,
        "high",
        np.where(
            df["pressure_index"] <= low_threshold,
            "low",
            "middle"
        )
    )

    return df, high_threshold, low_threshold


def summarize_batter_by_pressure_band(df):
    pressure_df = df[df["pressure_band"].isin(["high", "low"])].copy()

    grouped = (
        pressure_df
        .groupby(["batter", "pressure_band"])
        .agg(
            balls=("batter_ball", "sum"),
            runs=("batter_runs", "sum"),
            dismissals=("batter_dismissed", "sum"),
            boundaries=("is_boundary", "sum"),
            fours=("is_four", "sum"),
            sixes=("is_six", "sum"),
            avg_pressure=("pressure_index", "mean"),
        )
        .reset_index()
    )

    grouped["strike_rate"] = np.where(
        grouped["balls"] > 0,
        grouped["runs"] / grouped["balls"] * 100,
        0
    )

    grouped["runs_per_ball"] = np.where(
        grouped["balls"] > 0,
        grouped["runs"] / grouped["balls"],
        0
    )

    grouped["boundary_percentage"] = np.where(
        grouped["balls"] > 0,
        grouped["boundaries"] / grouped["balls"] * 100,
        0
    )

    grouped["dismissal_rate"] = np.where(
        grouped["balls"] > 0,
        grouped["dismissals"] / grouped["balls"],
        0
    )

    return grouped


def build_difference_table(grouped):
    pivot = grouped.pivot(index="batter", columns="pressure_band")

    rows = []

    for batter in pivot.index:
        try:
            high_balls = pivot.loc[batter, ("balls", "high")]
            low_balls = pivot.loc[batter, ("balls", "low")]
        except KeyError:
            continue

        if pd.isna(high_balls) or pd.isna(low_balls):
            continue

        if high_balls < MIN_BALLS_HIGH_PRESSURE or low_balls < MIN_BALLS_LOW_PRESSURE:
            continue

        high_sr = pivot.loc[batter, ("strike_rate", "high")]
        low_sr = pivot.loc[batter, ("strike_rate", "low")]

        high_rpb = pivot.loc[batter, ("runs_per_ball", "high")]
        low_rpb = pivot.loc[batter, ("runs_per_ball", "low")]

        high_boundary_pct = pivot.loc[batter, ("boundary_percentage", "high")]
        low_boundary_pct = pivot.loc[batter, ("boundary_percentage", "low")]

        high_dismissal_rate = pivot.loc[batter, ("dismissal_rate", "high")]
        low_dismissal_rate = pivot.loc[batter, ("dismissal_rate", "low")]

        high_avg_pressure = pivot.loc[batter, ("avg_pressure", "high")]
        low_avg_pressure = pivot.loc[batter, ("avg_pressure", "low")]

        sr_diff = high_sr - low_sr
        rpb_diff = high_rpb - low_rpb
        boundary_pct_diff = high_boundary_pct - low_boundary_pct
        dismissal_rate_diff = high_dismissal_rate - low_dismissal_rate

        # Main difference score.
        # Higher absolute score means performance changed more between pressure bands.
        difference_score = abs(sr_diff)

        rows.append({
            "batter": batter,

            "high_pressure": {
                "balls": int(high_balls),
                "runs": int(pivot.loc[batter, ("runs", "high")]),
                "dismissals": int(pivot.loc[batter, ("dismissals", "high")]),
                "strike_rate": round(float(high_sr), 4),
                "runs_per_ball": round(float(high_rpb), 4),
                "boundary_percentage": round(float(high_boundary_pct), 4),
                "dismissal_rate": round(float(high_dismissal_rate), 4),
                "avg_pressure_index": round(float(high_avg_pressure), 4),
            },

            "low_pressure": {
                "balls": int(low_balls),
                "runs": int(pivot.loc[batter, ("runs", "low")]),
                "dismissals": int(pivot.loc[batter, ("dismissals", "low")]),
                "strike_rate": round(float(low_sr), 4),
                "runs_per_ball": round(float(low_rpb), 4),
                "boundary_percentage": round(float(low_boundary_pct), 4),
                "dismissal_rate": round(float(low_dismissal_rate), 4),
                "avg_pressure_index": round(float(low_avg_pressure), 4),
            },

            "differences": {
                "strike_rate_diff_high_minus_low": round(float(sr_diff), 4),
                "runs_per_ball_diff_high_minus_low": round(float(rpb_diff), 4),
                "boundary_percentage_diff_high_minus_low": round(float(boundary_pct_diff), 4),
                "dismissal_rate_diff_high_minus_low": round(float(dismissal_rate_diff), 4),
                "absolute_strike_rate_difference": round(float(abs(sr_diff)), 4),
                "difference_score": round(float(difference_score), 4),
            },

            "interpretation": (
                "better_under_high_pressure"
                if sr_diff > 0
                else "worse_under_high_pressure"
            )
        })

    rows = sorted(
        rows,
        key=lambda x: x["differences"]["difference_score"],
        reverse=True
    )

    return rows


def get_batter_context_deliveries(df, batter, high_threshold, low_threshold, max_examples=5):
    batter_df = df[df["batter"] == batter].copy()

    high_examples = (
        batter_df[batter_df["pressure_index"] >= high_threshold]
        .sort_values("pressure_index", ascending=False)
        .head(max_examples)
    )

    low_examples = (
        batter_df[batter_df["pressure_index"] <= low_threshold]
        .sort_values("pressure_index", ascending=True)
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
        "total_runs",
        "player_dismissed",
        "wicket_type",
        "current_score_before_ball",
        "wickets_lost_before_ball",
        "required_run_rate",
        "pressure_index",
    ]

    available_columns = [col for col in useful_columns if col in df.columns]

    def records(frame):
        output = []
        for record in frame[available_columns].to_dict(orient="records"):
            output.append({
                key: make_json_safe(value)
                for key, value in record.items()
            })
        return output

    return {
        "highest_pressure_examples": records(high_examples),
        "lowest_pressure_examples": records(low_examples),
    }


def build_retrieval_hint(best_batter, top_batters):
    """
    Q3 can be answered mostly from Cricsheet.
    Wikipedia is optional, but useful for player background/context.
    """

    return {
        "target_source_type": "player",
        "preferred_page_title": best_batter,
        "target_entities": [item["batter"] for item in top_batters[:3]],
        "reason": (
            "Q3 is primarily answered from structured Cricsheet pressure-index data. "
            "Wikipedia retrieval, if used, should prioritize player pages only for background "
            "or batting-style context, not for the main statistical claim."
        ),
        "suggested_query_focus": [
            "player batting style",
            "IPL career",
            "role in batting order",
            "pressure batting context"
        ]
    }


def main():
    df = pd.read_csv(INPUT_FILE)

    require_columns(
        df,
        [
            "striker",
            "pressure_index",
            "runs_off_bat",
        ]
    )

    df = add_batting_columns(df)
    df, high_threshold, low_threshold = classify_pressure_bands(df)

    grouped = summarize_batter_by_pressure_band(df)
    difference_rows = build_difference_table(grouped)

    if not difference_rows:
        raise ValueError(
            "No batters met the minimum sample-size requirement. "
            "Try reducing MIN_BALLS_HIGH_PRESSURE and MIN_BALLS_LOW_PRESSURE."
        )

    top_batter = difference_rows[0]["batter"]

    output_payload = {
        "question_id": QUESTION_ID,
        "question": QUESTION,
        "structured_source": str(INPUT_FILE),
        "method": {
            "pressure_band_definition": {
                "high_pressure": f"pressure_index >= {TOP_PERCENTILE * 100:.0f}th percentile",
                "low_pressure": f"pressure_index <= {BOTTOM_PERCENTILE * 100:.0f}th percentile",
                "high_pressure_threshold": round(float(high_threshold), 4),
                "low_pressure_threshold": round(float(low_threshold), 4),
            },
            "performance_metrics": [
                "strike_rate",
                "runs_per_ball",
                "boundary_percentage",
                "dismissal_rate",
            ],
            "difference_score_definition": (
                "difference_score = absolute difference between high-pressure strike rate "
                "and low-pressure strike rate."
            ),
            "minimum_sample_filter": {
                "min_high_pressure_balls": MIN_BALLS_HIGH_PRESSURE,
                "min_low_pressure_balls": MIN_BALLS_LOW_PRESSURE,
            }
        },
        "top_batter": {
            **difference_rows[0],
            "context_deliveries": get_batter_context_deliveries(
                df=df,
                batter=top_batter,
                high_threshold=high_threshold,
                low_threshold=low_threshold,
                max_examples=5
            )
        },
        "top_candidate_batters": difference_rows[:TOP_K_BATTERS],
        "retrieval_hint": build_retrieval_hint(
            best_batter=top_batter,
            top_batters=difference_rows[:TOP_K_BATTERS]
        )
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    print(f"Saved Q3 structured output to: {OUTPUT_FILE}")
    print("\nTop pressure-difference batter:")
    print(json.dumps(output_payload["top_batter"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()