"""Explicit daily-return and trade metric conventions, including undefined cases."""

import numpy as np

from momentum_breakout.portfolio.simulator import SimulationResult


def portfolio_metrics(result: SimulationResult, initial_cash: float) -> dict:
    daily, trades, transactions = result.daily, result.trades, result.transactions
    returns = daily["daily_return"]
    volatility = float(returns.std(ddof=1) * np.sqrt(252)) if len(returns) > 1 else None
    sharpe = (
        float(returns.mean() * 252 / volatility)
        if volatility is not None and volatility > 1e-12
        else None
    )
    trade_returns = trades["net_return"].astype(float)
    winners, losers = trade_returns[trade_returns > 0], trade_returns[trade_returns < 0]
    notional = float(transactions["notional"].sum()) if len(transactions) else 0.0
    turnover = notional / float(daily["equity"].mean())
    final_equity = float(daily["equity"].iloc[-1])
    return {
        "initial_cash": initial_cash,
        "final_equity": final_equity,
        "sessions": len(daily),
        "net_total_return": final_equity / initial_cash - 1,
        "annualized_return": float((final_equity / initial_cash) ** (252 / len(daily)) - 1),
        "maximum_drawdown": float(daily["drawdown"].min()),
        "annualized_daily_volatility": volatility,
        "sharpe_zero_risk_free": sharpe,
        "mean_close_exposure": float(daily["exposure"].mean()),
        "turnover_two_sided": turnover,
        "annualized_turnover_two_sided": turnover * 252 / len(daily),
        "trade_count": len(trades),
        "hit_rate": float((trade_returns > 0).mean()) if len(trades) else None,
        "mean_trade_return": float(trade_returns.mean()) if len(trades) else None,
        "median_trade_return": float(trade_returns.median()) if len(trades) else None,
        "mean_winning_return": float(winners.mean()) if len(winners) else None,
        "mean_losing_return": float(losers.mean()) if len(losers) else None,
        "trade_return_quantiles": {
            str(q): float(trade_returns.quantile(q)) if len(trades) else None
            for q in (0.05, 0.25, 0.5, 0.75, 0.95)
        },
        "total_fees": float(daily["cumulative_fees"].iloc[-1]),
        "total_slippage_cost": float(daily["cumulative_slippage"].iloc[-1]),
        "skipped_signals": int(result.decisions["status"].eq("skipped").sum()),
        "skip_reasons": {
            str(k): int(v)
            for k, v in result.decisions.loc[result.decisions["status"].eq("skipped"), "reason"]
            .value_counts()
            .items()
        },
        "undefined_metrics": [
            name
            for name, value in {
                "annualized_daily_volatility": volatility,
                "sharpe_zero_risk_free": sharpe,
                "trade_statistics": len(trades) or None,
                "mean_winning_return": len(winners) or None,
                "mean_losing_return": len(losers) or None,
            }.items()
            if value is None
        ],
    }
