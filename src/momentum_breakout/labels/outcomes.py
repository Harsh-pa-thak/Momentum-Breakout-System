"""Ten-session labels share the reference trade-cost function."""

import exchange_calendars as xcals
import pandas as pd

from momentum_breakout.config import ResearchConfig
from momentum_breakout.execution import calculate_trade_return


def build_labels(
    bars: pd.DataFrame, events: pd.DataFrame, config: ResearchConfig, *, cutoff: pd.Timestamp
) -> pd.DataFrame:
    if bars.duplicated(["symbol", "session"]).any():
        raise ValueError("Labels require unique canonical symbol/session keys.")
    calendar = xcals.get_calendar(
        "XNYS",
        start=bars["session"].min() - pd.Timedelta(days=30),
        end=max(bars["session"].max(), cutoff) + pd.Timedelta(days=60),
    )
    indexed = {symbol: frame.set_index("session") for symbol, frame in bars.groupby("symbol")}
    records = []
    for event in events.itertuples(index=False):
        entry = calendar.session_offset(event.signal_session, 1)
        exit_ = calendar.session_offset(event.signal_session, config.execution.holding_sessions)
        record = {
            "event_id": event.event_id,
            "entry_session": entry,
            "exit_session": exit_,
            "status": "unresolved",
            "reason": "horizon_after_cutoff",
            "gross_return": None,
            "net_return": None,
            "label": None,
        }
        if exit_ <= cutoff:
            stock = indexed.get(event.symbol)
            horizon = calendar.sessions_in_range(entry, exit_)
            if stock is None or not horizon.isin(stock.index).all():
                record["reason"] = "missing_executable_bar"
            elif not stock.loc[horizon, "bar_valid"].all():
                record["reason"] = "invalid_executable_bar"
            else:
                outcome = calculate_trade_return(
                    stock.loc[entry, "open"], stock.loc[exit_, "close"], config.execution
                )
                record.update(
                    status="complete",
                    reason=None,
                    gross_return=outcome.gross_return,
                    net_return=outcome.net_return,
                    label=outcome.label,
                )
        records.append(record)
    columns = [
        "event_id",
        "entry_session",
        "exit_session",
        "status",
        "reason",
        "gross_return",
        "net_return",
        "label",
    ]
    return pd.DataFrame(records, columns=columns)
