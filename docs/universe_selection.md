# Initial universe selection record

Recorded December 26, 2026, before the first provider download, signal scan, or
strategy-outcome inspection in this project. The authoritative machine-readable
list is `data.universe` in `configs/base.yaml`; SPY is context only.

This is a manually chosen convenience sample of 50 familiar US-listed names.
Selection aims for manageable local research and variety of businesses. It is
not a ranking by market cap, liquidity, expected performance, or past breakouts.
No current numerical metadata screen was used. The group labels below are
informal descriptions, not point-in-time sector data or model inputs.

| Business group | Symbols | Count |
|---|---|---|
| Technology | AAPL, MSFT, NVDA, INTC, CSCO, ORCL, IBM, ADBE, QCOM, TXN | 10 |
| Communication and media | GOOGL, META, DIS, CMCSA, VZ | 5 |
| Consumer discretionary | AMZN, HD, MCD, NKE, SBUX | 5 |
| Consumer staples | PG, KO, PEP, WMT, COST | 5 |
| Health care | JNJ, MRK, PFE, UNH, AMGN | 5 |
| Financial services | JPM, BAC, WFC, GS, AXP | 5 |
| Industrials | CAT, HON, UPS, UNP | 4 |
| Energy | XOM, CVX, COP | 3 |
| Materials | LIN, APD, SHW | 3 |
| Utilities | NEE, DUK, SO | 3 |
| Real estate | AMT, PLD | 2 |
| **Stock total** | **SPY excluded** | **50** |

Surviving, familiar names create selection and survivorship bias. This list is
not historical index membership, includes no delisted-stock coverage, and does
not support broad investable-universe claims. Ticker continuity and corporate
actions still require data validation. A failed symbol remains recorded; it is
not silently replaced after inspecting returns.

## Download window and pilot

Request January 1, 2015 inclusive through January 1, 2026 exclusive. The proposed
study covers the ten complete years 2016–2025, with 2015 for feature warm-up;
2024–2025 are proposed final holdout years. The subsequent
[development audit](expanding_evaluation.md) records 2016–2023 coverage/support and
four expanding validation folds, with 2024–2025 still reserved. The full research
contract remains draft pending model-search, calibration and threshold decisions.

Pilot: AAPL and NVDA exercise split handling; JPM gives another business group;
SPY exercises benchmark alignment. Pilot checks concern data quality, not which
stocks have favorable strategy outcomes. Once the ingestion checks work, the
same adapter can fetch the remaining recorded universe.

The adapter explicitly requests un-auto-adjusted provider OHLC, adjusted close,
and actions, retaining the returned frame locally. Canonical OHLC uses
`Adj Close / Close` once. Provider volume is retained with its basis unverified;
the split session and next twenty sessions are ineligible for volume-window
features. No future split flag is used to mask an earlier signal.

Provider behavior and data-use references:
[yfinance download documentation](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html)
and [official README](https://github.com/ranaroussi/yfinance/blob/main/README.md).
Downloaded histories stay in ignored local storage. They are not publishable
fixtures or a point-in-time vintage of what was available on each signal date.
