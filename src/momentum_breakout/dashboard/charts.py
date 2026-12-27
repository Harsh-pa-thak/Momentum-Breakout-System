"""Plotly charts consume already-masked replay data."""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

GREEN = "#197b70"
RED = "#c56a63"
GOLD = "#ba8a35"
INK = "#243546"


def price_chart(
    frame: pd.DataFrame, *, markers: pd.DataFrame | None = None, signal=None, outcome=None
) -> go.Figure:
    figure = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.76, 0.24]
    )
    figure.add_trace(
        go.Candlestick(
            x=frame["session"],
            open=frame["open"],
            high=frame["high"],
            low=frame["low"],
            close=frame["close"],
            increasing_line_color=GREEN,
            decreasing_line_color=RED,
            name="Adjusted OHLC",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=frame["session"],
            y=frame["prior_high"],
            line={"color": GOLD, "width": 1.7, "dash": "dot"},
            name="Prior 20-session high",
        ),
        row=1,
        col=1,
    )
    if markers is not None and len(markers):
        figure.add_trace(
            go.Scatter(
                x=markers["signal_session"],
                y=markers["signal_close"],
                mode="markers",
                marker={"symbol": "triangle-up", "size": 11, "color": INK},
                name="Breakout rule hit",
            ),
            row=1,
            col=1,
        )
    colors = [
        GREEN if close >= open_ else RED
        for close, open_ in zip(frame["close"], frame["open"], strict=True)
    ]
    figure.add_trace(
        go.Bar(
            x=frame["session"], y=frame["volume"], marker_color=colors, opacity=0.65, name="Volume"
        ),
        row=2,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=frame["session"],
            y=frame["prior_mean_volume"] * 1.5,
            line={"color": GOLD, "width": 1.4},
            name="1.5 × prior mean volume",
        ),
        row=2,
        col=1,
    )
    if signal is not None:
        figure.add_shape(
            type="line",
            x0=signal,
            x1=signal,
            y0=0,
            y1=1,
            yref="paper",
            line={"color": INK, "width": 1, "dash": "dash"},
        )
    if outcome is not None and outcome.get("status") == "complete":
        figure.add_trace(
            go.Scatter(
                x=[outcome["entry_session"], outcome["exit_session"]],
                y=[outcome["entry_open"], outcome["exit_close"]],
                mode="markers",
                marker={"size": 12, "color": [GREEN, GOLD], "symbol": ["circle", "diamond"]},
                name="Hypothetical entry / exit",
            ),
            row=1,
            col=1,
        )
    figure.update_layout(
        height=520,
        margin={"l": 8, "r": 12, "t": 12, "b": 0},
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"color": INK, "size": 12},
        legend={"orientation": "h", "y": 1.08, "x": 0},
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
    )
    figure.update_xaxes(showgrid=False, rangebreaks=[{"bounds": ["sat", "mon"]}])
    figure.update_yaxes(gridcolor="#edf0f2", zeroline=False)
    figure.update_yaxes(title_text="Adjusted price", row=1, col=1)
    figure.update_yaxes(title_text="Volume", row=2, col=1)
    return figure
