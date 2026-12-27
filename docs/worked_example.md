# A breakout, worked by hand

All OHLC and volume values below are **synthetic**. Only the session calendar is
real. This example demonstrates the signal/entry/exit contract; it does not test
investment performance. No dividend cash or extra split adjustment is applied.

## 1. Observe the completed signal bar

The twenty XNYS sessions from November 21 through December 19, 2024 each have:

| Open | High | Low | Close | Volume |
|---|---|---|---|---|
| 98 | 100 | 97 | 99 | 1,000 |

On December 20 the completed bar is:

| Open | High | Low | Close | Volume |
|---|---|---|---|---|
| 100 | 103 | 99 | 102 | 1,500 |

The reference high is 100 and the reference mean volume is 1,000. Today's
high and volume are excluded from those two references.

```text
102 > 100                 price condition passes
1,500 / 1,000 = 1.5        volume condition passes, including equality
```

We can identify the candidate only after the December 20 close. We cannot enter
at that close using information from the completed bar.

## 2. Count exchange sessions

| Holding session | Date |
|---|---|
| 1 — entry at open | Monday, December 23, 2024 |
| 2 | Tuesday, December 24 |
| 3 | Thursday, December 26 |
| 4 | Friday, December 27 |
| 5 | Monday, December 30 |
| 6 | Tuesday, December 31 |
| 7 | Thursday, January 2, 2025 |
| 8 | Friday, January 3 |
| 9 | Monday, January 6 |
| 10 — exit at close | Tuesday, January 7 |

Weekends, Christmas Day, and New Year's Day are excluded. December 24 is a
shortened session and still counts as one daily holding session. The synthetic
entry open is 103 and the synthetic exit close is 108.

## 3. Apply adverse costs

One basis point is 0.0001. Thus 5 bps = 0.0005 and 2 bps = 0.0002.

```text
Entry effective price = 103 × 1.0005 = 103.0515
Entry fee per unit    = 103.0515 × 0.0002 = 0.0206103
Entry outlay per unit = 103.0515 × 1.0002 = 103.0721103

Exit effective price  = 108 × 0.9995 = 107.946
Exit fee per unit     = 107.946 × 0.0002 = 0.0215892
Exit proceeds/unit    = 107.946 × 0.9998 = 107.9244108

Gross return = 108 / 103 − 1
Net return   = 107.9244108 / 103.0721103 − 1
Label        = 1 because the net return is strictly positive
```

The gross return is approximately **4.8544%**. The net return is approximately
**4.7077%**. Entry cost is the return denominator, including the entry fee.

This is the return on one isolated trade. Portfolio returns also depend on
sizing, available cash, capacity, other positions, and daily valuation; they
cannot be obtained by simply adding event returns.

## 4. Run and inspect

```sh
uv run momentum-breakout worked-example
uv run pytest
```

The CLI prints the dates, reference values, cost components, return, and label.
Tests also cover strict price comparison, the inclusive volume threshold,
invalid volume denominators, future-bar isolation, and a flat-price trade that
loses money after costs. Complete data eligibility, incomplete/censored labels,
and missing-bar handling will be implemented with the production data pipeline.
