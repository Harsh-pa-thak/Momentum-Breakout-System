# Dashboard and formula verification

Verified December 26, 2026 against the saved development run. This report records
internal consistency checks; it does not certify a trading edge or independent-vendor accuracy.

## Saved-artifact audit

| Check | Status | Evidence |
|---|---|---|
| Provider → canonical reconciliation | passed | 141,066 bars; 51 snapshots; adjustments, sessions, OHLC, volume, and split masks reconciled. |
| Breakout formulas and complete event set | passed | All 2,276 hits independently reconstructed; no current-bar high/volume in reference windows. |
| All 17 feature formulas and warm-up eligibility | passed | 1,748 events × 17 formulas independently checked with explicit NumPy slices. |
| Labels, execution timing, fees, and censoring | passed | 1,748 horizons, entry/exit sessions, costs, labels, and censored outcomes checked; no 2024–2025 returns read. |
| Saved model, probabilities, temporal split, and metrics | passed | 1,548 training events and 200 probabilities; scaling, purging, logits, CSVs, and metrics reconciled. |

The reference audit uses explicit NumPy slices and separate formulas. It does
not call the production detector, feature builder, label builder, or model
prediction methods to obtain its expected results. CSV version identifiers and
timestamp resolutions are normalized for semantic comparison.

## Automated and browser checks

- 67 offline tests passed, including a fully synthetic ingestion-to-dashboard fixture.
- Ruff lint and formatting passed; source distribution and wheel built successfully.
- All six dashboard views rendered without application errors.
- Tests deliberately altered features, labels, and probabilities; the independent audit rejected them.
- Before reveal, chart payloads contain no candles after the signal session and exclude outcome/fill fields.
- Before/after browser check: January 6, 2023 signal ends at January 6 before reveal, then January 23 after reveal: ten holding sessions.
- Browser date-change check: reveal resets and the prior outcome disappears.
- Saved prediction contributions reconcile to raw log odds and the displayed logistic probability.
- Browser prediction/calibration views worked with no JavaScript or application exceptions.
- Desktop screenshots were inspected; a mobile viewport was also exercised.

## Current scope

The dashboard loads the existing logistic prototype. It does not refit models,
download data, choose thresholds, or evaluate the
proposed 2024–2025 final holdout. The saved 2023 scores remain uncalibrated.
The later **Portfolios** feature adds verified baseline simulations; see
[its separate verification result](portfolio_baseline.md).

The full rule-hit set includes 153 hits in the 2015 warm-up year. There are
2,123 hits in the proposed 2016–2025 study. Research eligibility is checked
separately before model use. Of 200 scored 2023 events, 192 have complete
development-window outcomes and eight remain censored at that boundary.

The model average precision is 0.5795 versus a 0.5260 positive-label rate;
its Brier score is 0.2535 versus 0.2495 for the constant baseline. The probability
error result is unfavorable and remains visible. No strategy profitability claim follows.

## Research review

See [the literature review](../docs/research_review.md) and the dashboard learning
view. Foundational peer-reviewed work, recent 2025–2026 working-paper abstracts,
and practitioner formula references were consulted. The exact 20-session high,
1.5-times-volume, ten-session-hold combination remains a prespecified experiment.
A simple fourteen-session mean of true range is explicitly distinguished from
Wilder-style ATR smoothing. No feature or threshold was silently changed.

## Reproduce

```sh
uv sync --locked
uv run momentum-breakout verify-run
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run streamlit run app/dashboard.py
```

The machine-readable audit is saved locally at `artifacts/verification/latest.json`.
Downloaded market histories and local models remain ignored by Git.

## Own-data workflow verification

The combined CSV upload and scoring workflow was verified with six new offline
tests covering no-refit scoring, missing sessions and benchmark failures, protected
dates, 2026 replay, empty eligible sets, and wizard validation/scoring/open actions.
Changing scoring dates hides an old result until the matching window is scored.
A visible browser round-trip re-imported the existing SBUX and SPY snapshots,
validated 5,532 bars, saved seven scores, and reproduced the SBUX January 6, 2023
probability of 0.5091730850866535. This demo uses existing histories, not new data.

The full specification remains incomplete; see [milestone status](../docs/project_status.md).
