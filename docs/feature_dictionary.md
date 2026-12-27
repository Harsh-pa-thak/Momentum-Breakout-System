# Feature dictionary — version 1

All values use completed bars through signal session `t`, adjusted synthetic
OHLC, and matching completed SPY sessions. Windows require all observations.
No missing session is compressed away, and no price or volume is forward-filled.
The prototype requires at least 252 earlier stock sessions, all 17 finite feature
values, and an eligible split-safe volume window.

`C`, `O`, `H`, `L`, and `V` denote canonical close, open, high, low, and volume.
`SMA_n` is the simple mean of the last n observations including t. Returns are
fractional simple returns, not percentages or log returns. Standard deviations
use `ddof=1`. No ticker identity or current metadata enters the model.

| Feature | Formula |
|---|---|
| return_5 | C[t] / C[t−5] − 1 |
| return_20 | C[t] / C[t−20] − 1 |
| return_60 | C[t] / C[t−60] − 1 |
| close_sma20 | C[t] / SMA20[t] − 1 |
| close_sma50 | C[t] / SMA50[t] − 1 |
| sma20_change_10 | SMA20[t] / SMA20[t−10] − 1 |
| breakout_distance | C[t] / max(H[t−20:t−1]) − 1 |
| prior_range_width | (max(H[t−20:t−1]) − min(L[t−20:t−1])) / C[t−1] |
| relative_volume | V[t] / mean(V[t−20:t−1]) |
| volume_5_prior20 | mean(V[t−4:t]) / mean(V[t−20:t−1]) |
| return_std20 | Sample standard deviation of the last 20 one-session returns |
| atr14_close | Mean of the last 14 true ranges / C[t] |
| opening_gap | O[t] / C[t−1] − 1 |
| close_location | (C[t] − L[t]) / (H[t] − L[t]); zero-range candle → 0.5 |
| market_return_20 | SPY close[t] / SPY close[t−20] − 1 |
| market_std20 | Sample standard deviation of the last 20 SPY one-session returns |
| relative_return_20 | return_20 − market_return_20 |

Each bracketed range is inclusive. True range is
`max(H−L, abs(H−previous close), abs(L−previous close))`. ATR uses a simple
14-session rolling mean, not Wilder smoothing. Invalid volume denominators are
missing/ineligible rather than infinite. The configured reference window can be
changed only in a named development experiment; the base uses 20.

Logistic `StandardScaler` fits only the purged training events. There is no
full-dataset scaling, imputation, clipping, or feature selection. The first model
uses all 17 features with regularization. Coefficients are changes in raw log odds
per training-standardized feature unit, not calibrated probability contributions
or causal effects.
