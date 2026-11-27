# Session Trend (Experimental)

Run EXP-100 · Code: `src/temporal.py`, `src/temporal_simulation.py` · Evidence: `evidence/temporal/` · Dashboard: **Session trend** tab

> **Experimental, tuned on synthetic sessions.** The dataset contains independent forum posts, not histories of the same person. The settings below were chosen on sessions *assembled* from independent posts, so they show how the method trades responsiveness against false alarms. They say nothing about how well it tracks a real person's writing over time. Not clinically validated.

Every number below is copied from `evidence/temporal/temporal_simulation.json`.

## 1. What it does

Each text classified in a dashboard session gets a risk score (`docs/RISK_LAYER.md`). The trend view:

1. **Smooths** the scores with an exponentially weighted moving average: s₁ = x₁, sₜ = α·xₜ + (1 − α)·sₜ₋₁, with **α = 0.2**.
2. **Flags a rise** when the smoothed score is at least **δ = 0.25** above its lowest value since the session start or the last flag, and a **fall** when it is δ below its highest. After a flag, the reference resets to the current value. Nothing is flagged before the 3rd entry.
3. Shows the entries, the trend line, the band zones and the flags in a chart and table, with a one-sentence summary.

Entries live in the browser session's memory only. Nothing is written to disk, and there is no session id or database (the backend, Phase 7, is not built).

## 2. How the settings were chosen

**Synthetic sessions.** Each session has 20 entries. Each entry is the risk score of a randomly drawn post with a given dataset label. Seven scenarios, 2,000 sessions each (seed 42):

| Scenario | Entries 1–10 | Entries 11–20 | Measured |
|---|---|---|---|
| Stable Normal / Anxiety / Depression / Suicidal | one label | same label | False alarm: any rise flagged |
| Normal → Depression | Normal | Depression | Entries after the switch until a rise is flagged (a miss counts as 11) |
| Normal → Suicidal | Normal | Suicidal | same |
| Depression → Suicidal | Depression | Suicidal | same |

**Data used for the choice.** Out-of-fold risk scores over train+val (5-fold, as in EXP-060), so no score comes from a model that saw that post. The test split was used once afterwards, only to check the chosen setting.

**Rule.** Grid: α from 0.1 to 1.0, δ from 0.15 to 0.40. Keep settings whose false-alarm rate is ≤ 10% in each of the stable Normal, Anxiety and Depression scenarios (12 of 60 qualify). Among those, pick the lowest mean delay over the three shift scenarios. Result: **α = 0.2, δ = 0.25**.

**Design history.** The first rule, fixed before any run, flagged a change when the *smoothed band* rose (for example Low → Moderate). On out-of-fold data it could not work. A stable Normal session crossed into Moderate by chance in 10.9% to 85.9% of sessions, depending on α. At the only α near the 10% limit (0.1), a Normal → Suicidal switch never reached High within 10 entries. The cause is that Suicidal-labelled posts average a score of about 0.77, barely above the 0.75 High threshold. The rise-from-baseline rule above replaced it. Both rules were evaluated on out-of-fold data only, and the rejected rule's results are kept in the evidence file (`rejected_band_crossing`).

![Trade-off between false alarms and detection delay](../evidence/temporal/alpha_tradeoff.png)

## 3. Results for α = 0.2, δ = 0.25

| Session | Out-of-fold (selection) | Test (check) | No smoothing, same δ (out-of-fold) |
|---|---:|---:|---:|
| Stable Normal: false alarm | 1.5% | 2.6% | 82.0% |
| Stable Anxiety: false alarm | 5.7% | 3.8% | 78.1% |
| Stable Depression: false alarm | 8.7% | 8.3% | 99.3% |
| Stable Suicidal: false alarm | 15.1% | 14.4% | 100.0% |
| Normal → Depression: flagged / mean entries | 100.0% / 2.8 | 99.9% / 2.8 | 99.9% / 1.2 |
| Normal → Suicidal: flagged / mean entries | 100.0% / 2.2 | 100.0% / 2.1 | 100.0% / 1.1 |
| Depression → Suicidal: flagged / mean entries | 41.6% / 9.0 | 48.5% / 8.6 | 98.6% / 2.4 |

(Mean entries count a miss as 11. Percentages are rounded from the evidence file.)

## 4. Findings

1. **Smoothing is what makes a trend usable.** Without it, almost every stable session raises a false alert (78–100%), because single posts are noisy. With α = 0.2, false alerts drop to 1.5–8.7% for Normal, Anxiety and Depression sessions.
2. **Large shifts are caught quickly.** A switch from Normal to Depression or Suicidal text is flagged within about 2–3 entries, nearly always.
3. **Depression → Suicidal is mostly missed** (flagged in 42–49% of sessions, median 6 entries when it is). The two labels' scores overlap heavily (mean 0.60 vs 0.77 on test; EXP-061), and this is the classifier's main confusion (EXP-120). Smoothing cannot recover a difference the model barely sees.
4. **Stable Suicidal sessions still raise rises 14–15% of the time.** Their scores spread widely (some posts read as Moderate), so a climb from a low start counts as a rise. This is not constrained by the rule and is reported as a limitation.
5. Test results are close to out-of-fold, so the choice did not overfit the selection data.

## 5. Limitations

- **No real sequences.** Real people's writing is correlated over time and changes gradually. The synthetic sessions draw independent posts and switch abruptly.
- The 10% false-alarm limit, the 20-entry length and the switch point are design choices.
- Flags depend on the experimental risk score and inherit all its limitations (`docs/RISK_LAYER.md`).
- No storage across visits, no hashed session id, and no reviewer workflow. These belong to the backend phase.

## 6. Reproducing

```bash
python src/temporal_simulation.py   # EXP-100: a few minutes on an Apple M1
python -m pytest tests/test_temporal.py -q
```

In the dashboard, open **Session trend** and press **Load illustrative sequence** (the five demo examples ordered from everyday to distressed text), or classify texts one by one.
