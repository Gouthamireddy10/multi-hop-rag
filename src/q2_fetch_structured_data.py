from pathlib import Path
import json
import pandas as pd
import numpy as np


INPUT_FILE = Path("data/processed/deliveries_with_pressure_index.csv")
OUTPUT_FILE = Path("outputs/retrieval_inputs/q2_structured_output.json")

QUESTION_ID = "q2"
QUESTION = (
    "Find the match where momentum shifted most dramatically according to your pressure "
    "index. What does the Wikipedia season article say about that match and does it align "
    "with what your index found?"
)

# 12 legal balls = 2 overs before and 2 overs after
WINDOW_BALLS = 12

# Top matches to save for inspection
TOP_K_MATCHES = 5


def require_columns(df, columns):
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in input file: {missing}")


def safe_value(row, column, default=None):
    if column in row.index:
        value = row[column]
        if pd.isna(value):
            return default
        return value
    return default


def make_json_safe(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if pd.isna(value):
        return None
    return value


def get_match_title(row):
    """
    Creates a readable match label.
    Works even if some metadata columns are missing.
    """

    season = safe_value(row, "season", "unknown season")
    batting_team = safe_value(row, "batting_team", "unknown batting team")
    bowling_team = safe_value(row, "bowling_team", "unknown bowling team")
    match_id = safe_value(row, "match_id", safe_value(row, "source_file", "unknown match"))

    return f"{season} IPL match {match_id}: {batting_team} vs {bowling_team}"


def add_legal_ball_if_missing(df):
    """
    If is_legal_ball is not present, infer it from wides/noballs if available.
    """

    if "is_legal_ball" in df.columns:
        return df

    if "wides" in df.columns and "noballs" in df.columns:
        df["is_legal_ball"] = (
            df["wides"].isna() & df["noballs"].isna()
        ).astype(int)
    else:
        # Fallback: assume every row is legal.
        # Less ideal, but prevents code from breaking.
        df["is_legal_ball"] = 1

    return df


def prepare_dataframe(df):
    df = df.copy()

    require_columns(
        df,
        [
            "match_id",
            "season",
            "innings",
            "over",
            "batting_team",
            "bowling_team",
            "pressure_index",
        ]
    )

    df = add_legal_ball_if_missing(df)

    # Keep only legal balls for momentum-window calculation
    df = df[df["is_legal_ball"] == 1].copy()

    if df.empty:
        raise ValueError("No legal deliveries found after filtering is_legal_ball == 1.")

    # Stable delivery order inside match and innings
    sort_columns = ["match_id", "innings", "over"]

    if "ball" in df.columns:
        sort_columns.append("ball")
    elif "legal_balls_bowled_before_ball" in df.columns:
        sort_columns.append("legal_balls_bowled_before_ball")

    df = df.sort_values(sort_columns).reset_index(drop=True)

    return df


def calculate_shift_events(df, window_balls=12):
    """
    Calculates momentum shift events inside each match innings.

    We do NOT calculate across innings boundary because pressure context changes completely.
    """

    all_events = []

    group_cols = ["match_id", "innings"]

    for (match_id, innings), group in df.groupby(group_cols, sort=False):
        group = group.copy().reset_index(drop=True)

        if len(group) < (window_balls * 2 + 1):
            continue

        pressures = group["pressure_index"].astype(float)

        # Previous window average:
        # shift(1) avoids including the current ball in the "before" window.
        group["pressure_before_window"] = (
            pressures
            .shift(1)
            .rolling(window=window_balls, min_periods=window_balls)
            .mean()
        )

        # Next window average:
        # Reverse trick to calculate next N balls average excluding current ball.
        group["pressure_after_window"] = (
            pressures
            .shift(-1)
            .iloc[::-1]
            .rolling(window=window_balls, min_periods=window_balls)
            .mean()
            .iloc[::-1]
        )

        group["momentum_shift_raw"] = (
            group["pressure_after_window"] - group["pressure_before_window"]
        )

        group["momentum_shift_score"] = group["momentum_shift_raw"].abs()

        # Label direction from batting team's point of view
        group["shift_direction"] = np.where(
            group["momentum_shift_raw"] > 0,
            "pressure_increased_on_batting_team",
            "pressure_decreased_for_batting_team"
        )

        valid_events = group.dropna(
            subset=[
                "pressure_before_window",
                "pressure_after_window",
                "momentum_shift_score",
            ]
        ).copy()

        if not valid_events.empty:
            all_events.append(valid_events)

    if not all_events:
        raise ValueError(
            "No valid momentum-shift events found. Try reducing WINDOW_BALLS."
        )

    return pd.concat(all_events, ignore_index=True)


def summarize_match_shift(events_df):
    """
    For each match, take the single strongest shift event.
    The top match is the one with the highest single momentum_shift_score.
    """

    idx = (
        events_df
        .groupby("match_id")["momentum_shift_score"]
        .idxmax()
    )

    match_summary = events_df.loc[idx].copy()

    match_summary = match_summary.sort_values(
        "momentum_shift_score",
        ascending=False
    ).reset_index(drop=True)

    return match_summary


def get_context_deliveries(df, event_row, before=6, after=6):
    """
    Returns nearby deliveries around the shift point for traceability.
    """

    match_id = event_row["match_id"]
    innings = event_row["innings"]

    match_innings = df[
        (df["match_id"] == match_id) &
        (df["innings"] == innings)
    ].copy().reset_index(drop=True)

    # Find row by matching over/ball if possible
    if "ball" in df.columns:
        mask = (
            (match_innings["over"] == event_row["over"]) &
            (match_innings["ball"] == event_row["ball"])
        )
    else:
        mask = match_innings.index == event_row.name

    matching_indices = match_innings.index[mask].tolist()

    if not matching_indices:
        return []

    center_idx = matching_indices[0]
    start_idx = max(0, center_idx - before)
    end_idx = min(len(match_innings), center_idx + after + 1)

    context = match_innings.iloc[start_idx:end_idx].copy()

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
        "total_runs",
        "player_dismissed",
        "wicket_type",
        "current_score_before_ball",
        "wickets_lost_before_ball",
        "required_run_rate",
        "pressure_index",
    ]

    available_columns = [col for col in useful_columns if col in context.columns]

    records = []

    for record in context[available_columns].to_dict(orient="records"):
        records.append({
            key: make_json_safe(value)
            for key, value in record.items()
        })

    return records


def row_to_event_dict(row, full_df):
    season = int(row["season"]) if not pd.isna(row["season"]) else None

    event = {
        "match_id": make_json_safe(row["match_id"]),
        "season": season,
        "innings": make_json_safe(row["innings"]),
        "batting_team": make_json_safe(row["batting_team"]),
        "bowling_team": make_json_safe(row["bowling_team"]),
        "over": make_json_safe(row["over"]),
        "ball": make_json_safe(row["ball"]) if "ball" in row.index else None,
        "batter": make_json_safe(safe_value(row, "batter")),
        "bowler": make_json_safe(safe_value(row, "bowler")),
        "venue": make_json_safe(safe_value(row, "venue")),
        "date": make_json_safe(safe_value(row, "date")),
        "pressure_before_window": round(float(row["pressure_before_window"]), 4),
        "pressure_after_window": round(float(row["pressure_after_window"]), 4),
        "momentum_shift_raw": round(float(row["momentum_shift_raw"]), 4),
        "momentum_shift_score": round(float(row["momentum_shift_score"]), 4),
        "shift_direction": make_json_safe(row["shift_direction"]),
        "match_title": get_match_title(row),
        "context_deliveries": get_context_deliveries(full_df, row, before=6, after=6),
    }

    return event


def main():
    df = pd.read_csv(INPUT_FILE)
    df = prepare_dataframe(df)

    events_df = calculate_shift_events(df, window_balls=WINDOW_BALLS)
    match_summary = summarize_match_shift(events_df)

    top_matches = match_summary.head(TOP_K_MATCHES)

    top_match_events = [
        row_to_event_dict(row, df)
        for _, row in top_matches.iterrows()
    ]

    best_event = top_match_events[0]

    output_payload = {
        "question_id": QUESTION_ID,
        "question": QUESTION,
        "structured_source": str(INPUT_FILE),
        "method": {
            "momentum_shift_definition": (
                "For each legal delivery, compute the absolute difference between "
                f"the average pressure index of the previous {WINDOW_BALLS} legal balls "
                f"and the next {WINDOW_BALLS} legal balls within the same innings."
            ),
            "window_balls_before": WINDOW_BALLS,
            "window_balls_after": WINDOW_BALLS,
            "match_ranking": (
                "Each match is represented by its single highest momentum-shift event. "
                "Matches are ranked by momentum_shift_score descending."
            ),
            "important_note": (
                "The pressure index is batting-team pressure. A positive raw shift means "
                "pressure increased on the batting team; a negative raw shift means pressure decreased."
            ),
        },
        "top_match": best_event,
        "top_candidate_matches": top_match_events,
        "retrieval_hint": {
        "target_source_type": "season",
        "preferred_page_title": f"{best_event['season']} Indian Premier League",
        "target_entities": [
            best_event.get("batting_team"),
            best_event.get("bowling_team")
        ],
        "match_id": best_event.get("match_id"),
        "season": best_event.get("season"),
        "venue": best_event.get("venue"),
        "date": best_event.get("date"),
        "reason": (
            "The original question asks what the Wikipedia season article says "
            "about the match, so retrieval should prioritize IPL season-page chunks."
        )
        }
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    print(f"Saved Q2 structured output to: {OUTPUT_FILE}")
    print("\nTop momentum-shift match:")
    print(json.dumps(best_event, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()