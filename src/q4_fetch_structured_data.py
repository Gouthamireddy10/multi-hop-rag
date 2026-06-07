from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


INPUT_FILE = Path("data/processed/deliveries_with_pressure_index.csv")
OUTPUT_FILE = Path("outputs/retrieval_inputs/q4_structured_output.json")
PLOT_DIR = Path("outputs/plots")
PLOT_FILE = PLOT_DIR / "q4_player_recovery_arc.png"

QUESTION_ID = "q4"
QUESTION = (
    "Find a player whose pressure index scores show a clear dip followed by a recovery arc "
    "across a single season. Plot that arc, identify the match where the dip began, and find "
    "what the Wikipedia season article says about that match."
)

# Minimum sample filters
MIN_BALLS_PER_MATCH = 8
MIN_MATCHES_PER_PLAYER_SEASON = 5

# Arc detection settings
PREVIOUS_WINDOW = 2
RECOVERY_WINDOW = 2
TOP_K_ARCS = 5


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


def add_delivery_order(df):
    df = df.copy()
    if "batter" not in df.columns:
        if "striker" in df.columns:
            df["batter"] = df["striker"]
        else:
            raise ValueError("Neither 'batter' nor 'striker' column found.")
    sort_cols = ["season", "match_id", "innings", "over"]

    if "ball" in df.columns:
        sort_cols.append("ball")

    df = df.sort_values(sort_cols).reset_index(drop=True)
    df["global_delivery_order"] = np.arange(len(df))

    return df


def build_player_match_pressure(df):
    """
    Builds one row per batter per match.

    pressure_score = average pressure_index of deliveries faced by batter in that match.
    """

    # Legal balls only if available
    if "is_legal_ball" in df.columns:
        df = df[df["is_legal_ball"] == 1].copy()

    grouped = (
        df
        .groupby(["season", "batter", "match_id"], as_index=False)
        .agg(
            pressure_score=("pressure_index", "mean"),
            balls_faced=("pressure_index", "count"),
            first_delivery_order=("global_delivery_order", "min"),
            batting_team=("batting_team", "first"),
            bowling_team=("bowling_team", "first"),
            innings=("innings", "first"),
            venue=("venue", "first") if "venue" in df.columns else ("match_id", "first"),
            date=("date", "first") if "date" in df.columns else ("match_id", "first"),
        )
    )

    grouped = grouped[grouped["balls_faced"] >= MIN_BALLS_PER_MATCH].copy()

    grouped = grouped.sort_values(
        ["season", "batter", "first_delivery_order"]
    ).reset_index(drop=True)

    grouped["player_match_number_in_season"] = (
        grouped
        .groupby(["season", "batter"])
        .cumcount() + 1
    )

    return grouped


def find_dip_recovery_arcs(player_match_df):
    """
    Finds player-season arcs where:
    - There is a dip compared to previous matches.
    - There is a recovery after the dip.

    For each player-season, we test each possible dip match.
    """

    arc_candidates = []

    for (season, batter), group in player_match_df.groupby(["season", "batter"], sort=False):
        group = group.sort_values("first_delivery_order").reset_index(drop=True)

        if len(group) < MIN_MATCHES_PER_PLAYER_SEASON:
            continue

        scores = group["pressure_score"].astype(float).values

        for i in range(PREVIOUS_WINDOW, len(group) - RECOVERY_WINDOW):
            previous_scores = scores[i - PREVIOUS_WINDOW:i]
            dip_score = scores[i]
            recovery_scores = scores[i + 1:i + 1 + RECOVERY_WINDOW]

            previous_avg = np.mean(previous_scores)
            recovery_avg = np.mean(recovery_scores)

            dip_magnitude = previous_avg - dip_score
            recovery_magnitude = recovery_avg - dip_score

            # We want an actual dip followed by recovery
            if dip_magnitude <= 0 or recovery_magnitude <= 0:
                continue

            # Combined arc strength
            arc_score = dip_magnitude + recovery_magnitude

            dip_row = group.iloc[i]

            arc_candidates.append({
                "season": int(season),
                "player": batter,
                "dip_match_id": make_json_safe(dip_row["match_id"]),
                "dip_match_number": int(dip_row["player_match_number_in_season"]),
                "dip_pressure_score": round(float(dip_score), 4),
                "previous_window_avg": round(float(previous_avg), 4),
                "recovery_window_avg": round(float(recovery_avg), 4),
                "dip_magnitude": round(float(dip_magnitude), 4),
                "recovery_magnitude": round(float(recovery_magnitude), 4),
                "arc_score": round(float(arc_score), 4),
                "batting_team": make_json_safe(dip_row["batting_team"]),
                "bowling_team": make_json_safe(dip_row["bowling_team"]),
                "innings": make_json_safe(dip_row["innings"]),
                "venue": make_json_safe(dip_row.get("venue")),
                "date": make_json_safe(dip_row.get("date")),
            })

    arc_candidates = sorted(
        arc_candidates,
        key=lambda x: x["arc_score"],
        reverse=True
    )

    return arc_candidates


def get_player_season_arc(player_match_df, player, season):
    arc_df = player_match_df[
        (player_match_df["batter"] == player) &
        (player_match_df["season"] == season)
    ].copy()

    arc_df = arc_df.sort_values("first_delivery_order").reset_index(drop=True)

    useful_columns = [
        "season",
        "batter",
        "match_id",
        "player_match_number_in_season",
        "pressure_score",
        "balls_faced",
        "batting_team",
        "bowling_team",
        "innings",
        "venue",
        "date",
    ]

    available_columns = [col for col in useful_columns if col in arc_df.columns]

    records = []

    for record in arc_df[available_columns].to_dict(orient="records"):
        records.append({
            key: make_json_safe(value)
            for key, value in record.items()
        })

    return records


def get_dip_match_context(df, dip_match_id, player, max_rows=20):
    """
    Returns deliveries from the dip match involving that player.
    """

    match_df = df[
        (df["match_id"] == dip_match_id) &
        (df["batter"] == player)
    ].copy()

    match_df = match_df.sort_values(
        ["innings", "over", "ball"] if "ball" in match_df.columns else ["innings", "over"]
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

    available_columns = [col for col in useful_columns if col in match_df.columns]

    records = []

    for record in match_df[available_columns].head(max_rows).to_dict(orient="records"):
        records.append({
            key: make_json_safe(value)
            for key, value in record.items()
        })

    return records


def plot_arc(arc_records, best_arc, output_file):
    plot_df = pd.DataFrame(arc_records)

    if plot_df.empty:
        raise ValueError("No arc records available for plotting.")

    output_file.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 5))

    plt.plot(
        plot_df["player_match_number_in_season"],
        plot_df["pressure_score"],
        marker="o"
    )

    dip_match_number = best_arc["dip_match_number"]
    dip_score = best_arc["dip_pressure_score"]

    plt.scatter(
        [dip_match_number],
        [dip_score],
        s=120
    )

    plt.title(
        f"Pressure-index arc: {best_arc['player']} in IPL {best_arc['season']}"
    )
    plt.xlabel("Player match number in season")
    plt.ylabel("Average pressure index")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_file, dpi=200)
    plt.close()


def build_retrieval_hint(best_arc):
    """
    Q4 asks what the Wikipedia season article says about the dip match.
    Therefore retrieval should prioritize season-page chunks.
    """

    season_page = f"{best_arc['season']} Indian Premier League"

    return {
        "target_source_type": "season",
        "preferred_page_title": season_page,
        "target_entities": [
            season_page,
            best_arc.get("batting_team"),
            best_arc.get("bowling_team"),
            best_arc.get("player"),
        ],
        "season": best_arc.get("season"),
        "match_id": best_arc.get("dip_match_id"),
        "venue": best_arc.get("venue"),
        "date": best_arc.get("date"),
        "reason": (
            "Q4 asks what the Wikipedia season article says about the match where "
            "the pressure-index dip began, so retrieval should prioritize IPL season-page chunks."
        ),
        "suggested_query_focus": [
            "season article match summary",
            "match result",
            "turning point",
            "league stage",
            "playoffs",
            "notable match"
        ]
    }


def main():
    df = pd.read_csv(INPUT_FILE)

    require_columns(
        df,
        [
            "season",
            "match_id",
            "innings",
            "over",
            "striker",
            "bowler",
            "batting_team",
            "bowling_team",
            "pressure_index",
        ]
    )

    df = add_delivery_order(df)

    player_match_df = build_player_match_pressure(df)

    if player_match_df.empty:
        raise ValueError(
            "No player-match pressure rows found. "
            "Try reducing MIN_BALLS_PER_MATCH."
        )

    arc_candidates = find_dip_recovery_arcs(player_match_df)

    if not arc_candidates:
        raise ValueError(
            "No dip-recovery arcs found. Try reducing MIN_MATCHES_PER_PLAYER_SEASON "
            "or MIN_BALLS_PER_MATCH."
        )

    best_arc = arc_candidates[0]

    arc_records = get_player_season_arc(
        player_match_df=player_match_df,
        player=best_arc["player"],
        season=best_arc["season"]
    )

    dip_match_context = get_dip_match_context(
        df=df,
        dip_match_id=best_arc["dip_match_id"],
        player=best_arc["player"],
        max_rows=20
    )

    plot_arc(
        arc_records=arc_records,
        best_arc=best_arc,
        output_file=PLOT_FILE
    )

    output_payload = {
        "question_id": QUESTION_ID,
        "question": QUESTION,
        "structured_source": str(INPUT_FILE),
        "method": {
            "player_pressure_score_definition": (
                "For each batter in each match, calculate the average pressure_index "
                "of legal deliveries faced by that batter."
            ),
            "dip_definition": (
                f"A dip match is a match where the player's pressure score is lower than "
                f"the average of the previous {PREVIOUS_WINDOW} matches."
            ),
            "recovery_definition": (
                f"Recovery means the average pressure score in the next {RECOVERY_WINDOW} matches "
                "is higher than the dip-match pressure score."
            ),
            "arc_score_definition": (
                "arc_score = dip_magnitude + recovery_magnitude, where "
                "dip_magnitude = previous_window_avg - dip_pressure_score and "
                "recovery_magnitude = recovery_window_avg - dip_pressure_score."
            ),
            "minimum_sample_filter": {
                "min_balls_per_match": MIN_BALLS_PER_MATCH,
                "min_matches_per_player_season": MIN_MATCHES_PER_PLAYER_SEASON,
            }
        },
        "top_arc": {
            **best_arc,
            "arc_plot_path": str(PLOT_FILE),
            "player_season_arc": arc_records,
            "dip_match_context_deliveries": dip_match_context,
        },
        "top_candidate_arcs": arc_candidates[:TOP_K_ARCS],
        "retrieval_hint": build_retrieval_hint(best_arc),
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    print(f"Saved Q4 structured output to: {OUTPUT_FILE}")
    print(f"Saved Q4 arc plot to: {PLOT_FILE}")
    print("\nTop dip-recovery arc:")
    print(json.dumps(output_payload["top_arc"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()