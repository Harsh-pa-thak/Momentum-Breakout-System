# Momentum and breakout methodology review

Reviewed December 26, 2026. This targeted search covered publisher records,
author-posted working papers, and practitioner documentation, including recent
2025–2026 work. It is not an exhaustive systematic review or a claim to have found
the single newest paper. Access levels are recorded in `research_sources.json`;
recent working-paper conclusions below are limited to accessible abstracts.

## What the literature supports

Cross-sectional momentum ranks assets by past performance. Jegadeesh and Titman
study strategies with three- to twelve-month holding periods. That is a different
experiment from buying one daily breakout for ten sessions. Their results motivate
past-return features; they do not validate this project's exact trading rule.
[Original paper](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.1993.tb04702.x).

Trading-range breaks have a research precedent: Brock, Lakonishok, and LeBaron
test moving averages and range breaks on a historical index. Their range-break
windows include 50, 150, and 200 days. A twenty-session individual-stock rule is
our declared adaptation, not a replication of that paper.
[Original paper](https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1540-6261.1992.tb04681.x).

George and Hwang study price relative to a 52-week high. This supports examining
the position of price relative to prior highs, but proximity to a long-term high
is not the same signal as closing above the preceding twenty-session high.
[Original paper](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.2004.00695.x).

Lee and Swaminathan find interactions between past turnover and momentum,
including differences in persistence and reversal. This motivates volume features,
but it does not establish that a larger one-day relative-volume ratio is always
better. Their turnover measure also differs from our volume ratio.
[Original paper](https://onlinelibrary.wiley.com/doi/full/10.1111/0022-1082.00280).

## Recent work checked

Scott and Geels' 2025 working-paper abstract reports different results for six-
versus twelve-month momentum, price-to-high effects, and long-only versus long–short
portfolios. That is a reason to test our own long-only setup rather than import a
factor portfolio's reported performance. This review did not access the full paper.
[Author-posted working paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5418174).

Calluzzo, Moneta, and Topaloglu's working paper, revised April 8, 2026, examines
the skipped-month convention, long holding periods, turnover, capacity, and costs.
Its abstract reinforces that implementation and horizon matter. It is neither a
test nor validation of this project's ten-session target. This review did not
access the full paper or independently reproduce its empirical results.
[Author-posted working paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5199701).

## What we actually detect

1. After completed session `t`, find the maximum **high** over `t−20` through `t−1`.
2. Divide today's volume by mean volume over those same twenty prior sessions.
3. A price/volume rule hit requires `close[t] > prior_high` and `relative_volume >= 1.5`.
4. A research event additionally needs warm-up history, all features, and data
   eligibility. Warm-up-year rule hits remain visible but are not model events.
5. Entry is the next exchange-session open; exit is the tenth holding-session
   close, with entry counted as holding session one. Fees and adverse slippage
   are included in the target. Positive labels require a strictly positive net return.

**20 sessions, 1.5 times volume, and 10 holding sessions are prespecified research
assumptions. None of the sources reviewed validates that exact combination as
optimal or profitable.** No parameter was changed to make the existing results
look better. Alternative windows, skipped-month momentum, or new filters belong
in named development experiments, with final-holdout protection.

Practitioner examples illustrate resistance breaks accompanied by increased
volume, but educational illustrations cannot establish the performance of a rule.
[Fidelity entry-strategy slides](https://www.fidelity.com/bin-public/060_www_fidelity_com/documents/learning-center/Getting-Started-Tech-Analysis.pdf#page=37).

ATR describes volatility rather than direction. Our true range matches the
standard maximum-of-three definition. The saved model uses a **simple** mean of
fourteen true ranges divided by close; the commonly used Wilder recurrence is a
different smoothing convention. We retain and label the saved convention rather
than silently changing existing feature values.
[Fidelity ATR definition](https://www.fidelity.com/learning-center/trading-investing/technical-analysis/technical-indicator-guide/atr).

## What verification can establish

An independent implementation checks provider-to-canonical adjustment arithmetic,
sessions, OHLC, split masks, the complete detector output, all seventeen saved
feature formulas, labels and costs, training-only scaling, probability arithmetic,
and saved evaluation metrics. Synthetic tests check boundary cases and future-data
isolation. Replay checks verify that future bars and outcomes are omitted before reveal.

These checks establish internal consistency within the stated conventions. They
do not certify Yahoo data against an independent vendor, reconstruct historical
data vintages, remove survivorship bias, or prove profitability. The uncalibrated
prototype's Brier score remains worse than the constant baseline. The later
[four-fold development evaluation](expanding_evaluation.md) adds broader temporal
evidence with mixed ranking/probability results. Controlled model searches, ML
portfolio comparisons, robustness studies and final-holdout evaluation are still
required. Baseline portfolio accounting is implemented; see
[the simulator guide](portfolio_simulator.md).
