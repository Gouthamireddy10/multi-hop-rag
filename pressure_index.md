# Pressure Index — Formula, Justification, and Validation

## 1. Formula

The pressure index is computed **per delivery** as a weighted sum of five
normalized (0–1) component scores, scaled to a 0–100 range:

```
pressure_index = 100 * (
      0.25 * rrr_pressure
    + 0.10 * run_rate_gap_pressure
    + 0.25 * wicket_pressure
    + 0.20 * phase_pressure
    + 0.20 * recent_pressure
)
```

### Components

| Component | Weight | Definition | Normalization |
|---|---|---|---|
| `rrr_pressure` | 0.25 | Required run rate to reach the target (1st innings: a fixed par score of 180; 2nd innings: the actual chase target) | `required_run_rate` capped at 36, divided by 36, clipped to [0, 1] |
| `run_rate_gap_pressure` | 0.10 | How far the **required** run rate is exceeding the **current** run rate (a forward-looking "you need to accelerate" signal) | `max(required_run_rate_capped - current_run_rate, 0) / 36`, clipped to [0, 1] |
| `wicket_pressure` | 0.25 | Wickets already lost before this ball — fewer batters left in the shed = higher stakes per dismissal | `wickets_lost_before_ball / 10`, clipped to [0, 1] |
| `phase_pressure` | 0.20 | Match phase (powerplay / middle / death), reflecting the structurally rising stakes as the innings progresses | fixed values: powerplay = 0.30, middle = 0.50, death = 1.00 |
| `recent_pressure` | 0.20 | Recent momentum — dot balls and wickets in the last 6 legal deliveries (a "is the team currently under the pump" signal) | `0.5 * (recent_dots_last_6 / 6) + 0.5 * (recent_wickets_last_6 / 3)`, clipped to [0, 1] |

All components are computed **strictly from information available before the
ball is bowled** (`*_before_ball`), so the index reflects the situation a
batter/bowler actually walks into — not a result that leaks future information.

## 2. Justification

The weighting reflects a deliberate view of what drives "pressure" in a T20 run chase:

- **Run-rate pressure (0.25 + 0.10 = 0.35 combined)** is given the largest
  combined share because the required-run-rate gap is the single most
  cricket-intuitive definition of pressure — "how much harder do we now have
  to hit to win." It's split into two components: `rrr_pressure` captures the
  *absolute* difficulty of the chase, while `run_rate_gap_pressure` captures
  the *relative* shortfall against the team's current form — a team cruising
  at 12/over chasing a required 13/over is under far less pressure than one
  stuck at 6/over chasing the same 13/over, and the gap term distinguishes
  these cases.
- **Wicket pressure (0.25)** is weighted equally with `rrr_pressure` because
  losing wickets compounds run-rate pressure — fewer remaining batters means
  less room to recover from a bad over, and the risk calculus shifts toward
  conservatism right when more risk is needed.
- **Phase pressure (0.20)** encodes a structural prior: even at an identical
  required run rate, the death overs carry inherently higher stakes (fewer
  overs to course-correct, fielding restrictions gone, bowlers' best deliveries
  saved for the end) than the powerplay. The fixed phase values (0.30 / 0.50 /
  1.00) bake in this widely-accepted cricketing reality directly.
- **Recent pressure (0.20)** captures short-term momentum that the other,
  more "static" components miss — two wickets and a string of dot balls in
  the last over create acute pressure that a single end-of-innings snapshot of
  run rate and wickets-lost wouldn't reveal on its own.
- The **run-rate term is capped at 36** (an effectively impossible required
  rate) before normalization, preventing rare extreme values (e.g. "200 runs
  needed off the last ball") from dominating the index and compressing all
  other situations toward zero.

Together, the five terms balance a **forward-looking difficulty measure**
(run-rate gap to the target), a **resource-depletion measure** (wickets), a
**structural-stakes measure** (match phase), and a **short-term-momentum
measure** (recent dots/wickets) — giving a single 0–100 score that responds
both to the long-arc state of the chase and to what's happening in the very
last few balls.

## 3. Validation output

Computed across all processed deliveries (IPL seasons 2024–2026,
`data/processed/deliveries_with_pressure_index_2.csv`):

```
Total deliveries with pressure_index: 51,666

           count   mean  median    min    max    std
phase
powerplay  16,248  19.30   18.08   8.52  49.84   5.34
middle     23,846  27.42   26.35  10.00  60.58   7.48
death      11,572  45.79   42.57  20.00  94.59  14.11

Overall pressure_index distribution:
  count   51,666.00
  mean        28.98
  std         13.16
  min          8.52
  25%         19.48
  50%         25.90
  75%         34.65
  max         94.59
```

Distribution plots are saved at:
- `outputs/pressure_distribution_hist{phase}.png` — per-phase histograms
- `outputs/pressure_phase_distribution_boxplot.png` — cross-phase boxplot comparison

### What the validation confirms

- **Monotonic phase ordering** (powerplay < middle < death, both in mean and
  median) confirms the index behaves as cricket intuition would predict —
  death overs are the highest-pressure phase, powerplay the lowest — without
  this ordering being hard-coded anywhere except via the `phase_pressure`
  weight (the other four components are phase-agnostic and still produce this
  ordering on their own merits, e.g. wickets accumulate and run-rate gaps
  widen as an innings progresses).
- **Increasing spread with phase** (std: 5.34 → 7.48 → 14.11) reflects that
  death overs contain both the calmest situations (chase already won) and the
  most desperate ones (last-ball thrillers), which is exactly the kind of
  high-variance, high-stakes phase a pressure metric should be sensitive to.
- **No invalid values**: all `inf`/`-inf` results from the run-rate
  calculations are replaced and pressure-index rows with missing values are
  dropped before scoring, so the final 51,666-row distribution contains only
  valid 0–100 scores (observed range: 8.52–94.59).
