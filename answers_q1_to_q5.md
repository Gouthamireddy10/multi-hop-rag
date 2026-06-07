# Final Answers — Q1 to Q5 (with Retrieval Chains)

Each question below shows: the question, the model's final synthesized answer
(grounded in both structured cricket data and Wikipedia evidence), and the
**full retrieval chain** — the exact top-5 chunks (post MMR re-ranking,
λ = 0.6) that were passed to the LLM as Wikipedia evidence.

Model used for generation: `llama-3.3-70b-versatile` (Groq).

---

## Q1

**Question:** Which IPL team has been most dependent on a single bowler in
death overs across the 3 chosen seasons, and what does that bowler's Wikipedia
page reveal about how they developed as a death-over specialist?

**Final Answer:**
> The Mumbai Indians have been most dependent on a single bowler, JJ Bumrah, in
> death overs across the 3 chosen seasons, with a dependency score of 0.3151.
> Bumrah has bowled 277 death balls, accounting for 26.36% of the team's death
> balls, and taken 22 wickets, which is 25.58% of the team's death wickets.
> According to his Wikipedia page, Bumrah's unorthodox action and ability to
> generate high pace make him effective in death overs, and he often bowls
> outside the off-stump, yorkers, and short length balls.
>
> **Structured evidence used:** dependency score (0.3151), death-ball share
> (0.2636), death-wicket share (0.2558), death balls bowled (277), death
> wickets taken (22).
>
> **Wikipedia evidence used:** Chunk 1 (bowling style/action) and Chunk 4
> (additional bowling-technique context).
>
> **Confidence:** High — structured metrics are clear-cut and the Wikipedia
> chunks directly support the explanation of his death-over effectiveness.

**Retrieval chain (top 5, MMR-selected):**

| Rank | chunk_id | Source / topic |
|---|---|---|
| 1 | `q1_pages_0_44` | JJ Bumrah — bowling style: unorthodox action, hyperextended elbows, yorkers, short-length deliveries |
| 2 | `q1_pages_1_22` | Mumbai Indians — 2026 season squad/retentions (Bumrah, Pandya, Rohit, Boult) |
| 3 | `q1_pages_1_17` | Mumbai Indians — 2019 record-breaking 4th title, Malinga's last-ball win |
| 4 | `q1_pages_0_50` | JJ Bumrah — coach/peer commentary on his repeatable, unique action |
| 5 | `q1_pages_1_15` | Mumbai Indians — 2015 season turnaround, 2nd IPL title |

---

## Q2

**Question:** Find the match where momentum shifted most dramatically
according to your pressure index. What does the Wikipedia season article say
about that match and does it align with what your index found?

**Final Answer:**
> The match where momentum shifted most dramatically according to the pressure
> index is the 2025 IPL match 1473503 between Royal Challengers Bengaluru and
> Sunrisers Hyderabad, with a momentum-shift score of 27.6433. The Wikipedia
> season article does not directly mention this specific match, but it
> provides context about the 2025 Indian Premier League season — that it began
> on 22 March, was held across 13 venues, was suspended, and resumed from
> 17 May.
>
> **Structured evidence used:** `top_match` section — match_id (1473503),
> season (2025), momentum_shift_score (27.6433), and the surrounding context
> deliveries showing the pressure-index swing.
>
> **Wikipedia evidence used:** Chunk 4 (2025 Indian Premier League season
> overview) — indirect/weak; the other chunks cover team background only.
>
> **Confidence:** Medium — the structured evidence pins down the match
> precisely, but the retrieved Wikipedia text doesn't discuss that specific
> match, so it can neither confirm nor refute the index's finding.

**Retrieval chain (top 5, MMR-selected):**

| Rank | chunk_id | Source / topic |
|---|---|---|
| 1 | `q2_pages_1_0` | Royal Challengers Bengaluru — franchise overview, 2025 title win |
| 2 | `q2_pages_2_0` | Sunrisers Hyderabad — franchise overview, ownership, captain |
| 3 | `q2_pages_2_2` | Sunrisers Hyderabad — record IPL total (287), Warner/Bhuvneshwar records |
| 4 | `q2_pages_0_0` | 2025 Indian Premier League — season overview (13 venues, suspension, resumption) |
| 5 | `q2_pages_2_40` | SRH venue/relocation dispute reporting (2025 season) |

---

## Q3

**Question:** Which batsman performs most differently when your pressure index
is in the top 10% versus the bottom 10% of its distribution?

**Final Answer:**
> The batsman who performs most differently when the pressure index is in the
> top 10% versus the bottom 10% of its distribution is HH Pandya, with an
> absolute strike-rate difference of 95.6439.
>
> **Structured evidence used:** `top_batter` and `top_candidate_batters`
> sections — specifically their "differences" subsections giving each
> batter's absolute strike-rate swing between high- and low-pressure deliveries.
>
> **Wikipedia evidence used:** Chunks 1–5 — weak/indirect; mostly career
> background on Pandya, Buttler, and Pant rather than pressure-specific
> performance detail.
>
> **Confidence:** High — the structured data gives a clean, specific numeric
> answer; the Wikipedia context only adds biographical color.

**Retrieval chain (top 5, MMR-selected):**

| Rank | chunk_id | Source / topic |
|---|---|---|
| 1 | `q3_pages_0_0` | Hardik Pandya — bio, all-rounder role, captaincy (the identified top_batter) |
| 2 | `q3_pages_1_77` | Jos Buttler — The Hundred / SA20 / 2023 IPL career notes |
| 3 | `q3_pages_1_72` | Jos Buttler — 2020 IPL season stats (328 runs @ avg 33, match-winning 70*) |
| 4 | `q3_pages_2_13` | Rishabh Pant — "form slump" 2019–20 narrative |
| 5 | `q3_pages_2_0` | Rishabh Pant — bio, record IPL auction price, recent honors |

---

## Q4

**Question:** Find a player whose pressure index scores show a clear dip
followed by a recovery arc across a single season. Plot that arc, identify the
match where the dip began, and find what the Wikipedia season article says
about that match.

**Final Answer:**
> The player whose pressure index scores show a clear dip followed by a
> recovery arc across a single season is R Tewatia. The dip began in match
> 1422135, where his pressure score was 34.9223 — well below the average of
> the previous 2 matches (75.9978). The recovery arc is evident in the
> subsequent matches, with an average pressure score of 72.8062 over the next
> 2 matches. The dip-match was Gujarat Titans vs Punjab Kings at the Narendra
> Modi Stadium, Ahmedabad. Unfortunately, the Wikipedia context does not
> provide specific information about this particular match.
>
> **Structured evidence used:** `top_arc` section — `dip_match_id`,
> `dip_match_number`, `dip_pressure_score`, `previous_window_avg`,
> `recovery_window_avg`. *(See `outputs/plots/q4_player_recovery_arc.png` for
> the plotted arc.)*
>
> **Wikipedia evidence used:** Chunks 1, 4, 5 (general 2024 IPL season
> context) and Chunks 2, 3 (R Tewatia career background) — none discuss the
> specific dip-match.
>
> **Confidence:** Medium — the structured data clearly identifies the dip and
> recovery arc and the exact match, but Wikipedia coverage of that specific
> match is absent, so the "what does the article say about that match" half of
> the question is left unanswered by the retrieved evidence.

**Retrieval chain (top 5, MMR-selected):**

| Rank | chunk_id | Source / topic |
|---|---|---|
| 1 | `q4_pages_0_0` | 2024 Indian Premier League — season overview (KKR won the final) |
| 2 | `q4_pages_1_0` | R Tewatia — bio: Haryana domestic career, Gujarat Titans, all-rounder profile |
| 3 | `q4_pages_1_2` | R Tewatia — IPL highlights: 5-sixes-in-an-over record, 2022 Gujarat Titans auction |
| 4 | `q4_pages_2_0` | 2024 Indian Premier League — season overview (duplicate of rank 1; MMR penalized but still surfaced) |
| 5 | `q4_pages_0_6` | 2024 IPL — schedule announcement / fixture details |

---

## Q5

**Question:** Build a pressure-proof opening pair from your 3 seasons using
your pressure index. Justify each selection with at least 2 data points per
player — one from Cricsheet stats, one from their Wikipedia page.

**Final Answer:**
> The pressure-proof opening pair consists of Shubman Gill and JC Buttler.
> Shubman Gill has a pressure-proof score of 0.9672, with 39 balls faced in
> high-pressure situations, scoring 92 runs at a strike rate of 235.8974. JC
> Buttler has a pressure-proof score of 0.8639, with 42 balls faced in
> high-pressure situations, scoring 83 runs at a strike rate of 197.619. Both
> have shown they can perform under pressure — Gill with a high strike rate,
> Buttler with a strong runs-per-dismissal rate in high-pressure situations.
> According to Wikipedia, Shubman Gill is a right-handed batsman who has
> captained India in Tests and ODIs and plays for the Gujarat Titans in the
> IPL; JC Buttler has played for the Rajasthan Royals, opening the batting,
> with a notable rise in form after the 2018 IPL auction.
>
> **Structured evidence used:** pressure-proof scores, high-pressure opening
> stats, and overall opening stats for both Gill and Buttler.
>
> **Wikipedia evidence used:** Chunk 1 (Shubman Gill — batting style / IPL
> career) and Chunk 2 (JC Buttler — IPL career).
>
> **Confidence:** High — structured stats give strong statistical justification
> and the Wikipedia chunks corroborate each player's IPL role and track record.

**Retrieval chain (top 5, MMR-selected):**

| Rank | chunk_id | Source / topic |
|---|---|---|
| 1 | `q5_pages_0_0` | Shubman Gill — bio: captaincy, Gujarat Titans, right-handed batsman |
| 2 | `q5_pages_1_72` | Jos Buttler — 2020 IPL season stats (328 runs @ avg 33, match-winning 70*) |
| 3 | `q5_pages_1_77` | Jos Buttler — The Hundred / SA20 / 2023 IPL career notes |
| 4 | `q5_pages_2_50` | Virat Kohli — batting style and high-pressure performance traits |
| 5 | `q5_pages_1_67` | Jos Buttler — 2018 IPL auction, breakout mid-season form as opener |
