"""Run from the repository root: uv run streamlit run app/dashboard.py."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from momentum_breakout.dashboard.artifacts import (
    artifact_fingerprint,
    available_runs,
    load_saved_run,
)
from momentum_breakout.dashboard.charts import GOLD, GREEN, INK, RED, price_chart
from momentum_breakout.dashboard.replay import SAFE_PREDICTION_COLUMNS, replay_payload
from momentum_breakout.dashboard.verification import verify_run

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("MOMENTUM_PROJECT_ROOT", CODE_ROOT))
PAGES = [
    "Overview",
    "Market explorer",
    "Breakout replay",
    "Predictions",
    "Portfolios",
    "Research Results",
    "Data quality",
    "Learn the method",
    "Upload CSVs",
]

st.set_page_config(
    page_title="Momentum Lab", page_icon="↗", layout="wide", initial_sidebar_state="auto"
)
st.markdown(
    """
<style>
 .block-container {padding-top:2rem; padding-bottom:3rem; max-width:1500px;}
 h1 {font-size:2.5rem !important; letter-spacing:-1.4px; font-weight:650 !important;}
 h2 {font-size:1.35rem !important; letter-spacing:-.4px;}
 h3 {font-size:1.07rem !important;}
 [data-testid="stSidebar"] {background:#f3f5f7; border-right:1px solid #e3e8eb;}
 [data-testid="stMetric"] {background:#f6f8f9; padding:18px 20px; border:1px solid #e7ecee; border-radius:10px;}
 [data-testid="stMetricValue"] {font-size:2rem; letter-spacing:-1px;}
 .eyebrow {color:#197b70; font-size:11px; font-weight:750; letter-spacing:2px; margin-bottom:7px;}
 .subhead {color:#6b7884; font-size:16px; margin-top:-8px; margin-bottom:24px;}
 .brand {font-size:22px; font-weight:750; letter-spacing:-.9px; color:#243546; margin-bottom:2px;}
 .brand-sub {font-size:11px; color:#71808c; letter-spacing:1.3px; margin-bottom:24px;}
 .status {color:#197b70; font-size:12px; background:#e8f4ef; padding:6px 10px; border-radius:6px; display:inline-block;}
 div[data-testid="stVerticalBlockBorderWrapper"] {border-radius:10px;}
 #MainMenu {visibility:hidden;}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_run(root: str, path: str, fingerprint: tuple):
    run = load_saved_run(Path(root), Path(path))
    verification = verify_run(run)
    return run, verification


def heading(title, subtitle):
    st.markdown(
        '<div class="eyebrow">HISTORICAL RESEARCH / DEVELOPMENT PROTOTYPE</div>',
        unsafe_allow_html=True,
    )
    st.title(title)
    st.markdown(f'<div class="subhead">{subtitle}</div>', unsafe_allow_html=True)


def table(frame, **kwargs):
    st.dataframe(frame, hide_index=True, width="stretch", **kwargs)


def export(frame, filename, label="Download CSV"):
    st.download_button(
        label,
        frame.to_csv(index=False).encode(),
        file_name=filename,
        mime="text/csv",
        key=f"export-{filename}",
    )


def probability_table(frame):
    table(
        frame,
        column_config={
            "probability": st.column_config.ProgressColumn(
                "P(positive net return)", min_value=0, max_value=1, format="%.3f"
            ),
            "relative_volume": st.column_config.NumberColumn("Relative volume", format="%.2f×"),
            "signal_session": st.column_config.DateColumn("Signal session"),
        },
    )


def overview(run):
    heading(
        "Momentum, made inspectable.",
        "Follow the evidence from a completed price bar to a breakout signal and a saved model estimate.",
    )
    research_events = run.events.loc[run.events["signal_session"].ge("2016-01-01")]
    columns = st.columns(4)
    for column, (label, value, help_) in zip(
        columns,
        [
            ("Canonical bars", f"{len(run.bars):,}", "2015–2025 · 50 stocks + SPY"),
            (
                "Breakout rule hits",
                f"{len(research_events):,}",
                "2016–2025 · warm-up year excluded",
            ),
            ("Saved predictions", f"{len(run.predictions):,}", "2023 development signals only"),
            (
                "Training events",
                f"{run.manifest['training_events']:,}",
                "2016–2022 · labels purged at boundary",
            ),
        ],
        strict=True,
    ):
        column.metric(label, value)
        column.caption(help_)
    st.write("")
    left, right = st.columns([1.65, 1], gap="large")
    with left:
        st.subheader("Where the signals appear")
        counts = (
            research_events.assign(year=research_events["signal_session"].dt.year)
            .groupby("year")
            .size()
            .reset_index(name="Breakouts")
        )
        figure = px.bar(counts, x="year", y="Breakouts", color_discrete_sequence=[GREEN])
        figure.update_layout(
            height=280,
            margin={"l": 0, "r": 0, "t": 0, "b": 0},
            xaxis_title=None,
            yaxis_title=None,
            plot_bgcolor="white",
            font_color=INK,
        )
        figure.update_xaxes(dtick=1, showgrid=False)
        figure.update_yaxes(gridcolor="#edf0f2")
        st.plotly_chart(figure, key="annual-counts")
    with right:
        st.subheader("What exists today")
        st.markdown(
            "**01 · Market data**  \nSaved provider snapshots, adjusted research bars, and source-to-artifact checks."
        )
        st.markdown(
            "**02 · Breakout detection**  \nA close above the prior 20-session high, with at least 1.5× prior mean volume."
        )
        st.markdown(
            "**03 · Historical predictions**  \nOne logistic model; no retraining happens in this dashboard."
        )
        st.markdown(
            "**04 · Baseline portfolios**  \nCash, holdings, costs, equity curves and execution decisions on the Portfolios page."
        )
        st.markdown(
            "**05 · Development research**  \nSupport audits and purged expanding folds on the Research Results page."
        )
        st.caption(
            "ML portfolio filtering, XGBoost, and final-holdout evaluation remain future work."
        )
    st.divider()
    left, right = st.columns([1.65, 1], gap="large")
    with left:
        st.subheader("Recent scored signals · 2023")
        recent = run.events.merge(
            run.predictions[SAFE_PREDICTION_COLUMNS],
            on=["event_id", "symbol", "signal_session"],
            how="inner",
        )
        probability_table(
            recent.sort_values(["signal_session", "symbol"], ascending=[False, True])[
                ["signal_session", "symbol", "relative_volume", "probability"]
            ].head(8)
        )
    with right:
        st.subheader("Keep the result in context")
        st.info(
            "These are historical, uncalibrated estimates—not current forecasts. The proposed 2024–2025 holdout has not been used for model labels or fitting."
        )
        st.write(
            f"The model's 2023 Brier score is **{run.manifest['brier_score']:.4f}**, versus **{run.manifest['constant_brier_score']:.4f}** for the constant baseline. Lower is better; the prototype is worse on this measure."
        )


def market_explorer(run):
    heading(
        "Explore the market data.",
        "Inspect saved bars, the prior-high reference, and every price/volume rule hit.",
    )
    a, b, c = st.columns([1, 1, 2])
    symbol = a.selectbox("Symbol", sorted(run.bars["symbol"].unique()), key="market-symbol")
    years = sorted(run.bars["session"].dt.year.unique())
    year = b.selectbox(
        "Year",
        years,
        index=years.index(2023) if 2023 in years else len(years) - 1,
        key="market-year",
    )
    stock = run.bars.loc[run.bars["symbol"].eq(symbol)].sort_values("session").copy()
    stock["prior_high"] = stock["high"].shift(1).rolling(20, min_periods=20).max()
    stock["prior_mean_volume"] = stock["volume"].shift(1).rolling(20, min_periods=20).mean()
    annual = stock.loc[stock["session"].dt.year.eq(year)]
    dates = c.date_input(
        "Visible sessions",
        value=(annual["session"].min().date(), annual["session"].max().date()),
        min_value=annual["session"].min().date(),
        max_value=annual["session"].max().date(),
        key=f"market-range-{symbol}-{year}",
    )
    if len(dates) != 2:
        st.info("Choose both a start and an end date.")
        return
    frame = annual.loc[annual["session"].between(pd.Timestamp(dates[0]), pd.Timestamp(dates[1]))]
    markers = run.events.loc[
        run.events["symbol"].eq(symbol)
        & run.events["signal_session"].between(pd.Timestamp(dates[0]), pd.Timestamp(dates[1]))
    ]
    if frame.empty:
        st.info("There are no exchange sessions in this range.")
        return
    st.caption(
        f"{len(frame)} sessions · {len(markers)} rule hits · prices are adjusted synthetic research units, not executable historical dollar quotes."
    )
    if symbol == run.config.data.benchmark:
        st.info("SPY supplies market context and is excluded from stock candidates.")
    st.plotly_chart(price_chart(frame, markers=markers), key="market-chart")
    st.subheader("Detections in this window")
    if markers.empty:
        st.info("No stock breakout rule hits in the selected range.")
    else:
        detections = markers.merge(
            run.predictions[["event_id", "probability"]], on="event_id", how="left"
        )
        probability_table(
            detections[
                [
                    "signal_session",
                    "symbol",
                    "signal_close",
                    "reference_high",
                    "relative_volume",
                    "probability",
                ]
            ]
        )
        export(detections, f"{symbol}-{year}-detections.csv")
    with st.expander("Inspect and export the underlying bars"):
        table(
            frame[
                [
                    "session",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "volume_window_eligible",
                    "snapshot_id",
                ]
            ],
            height=280,
        )
        export(frame, f"{symbol}-{year}-bars.csv")
    st.caption(
        "Missing probabilities mean unscored signals. See this run’s scoring dates and eligibility checks. Browsing raw bars does not calculate model performance."
    )


def breakout_replay(run):
    heading(
        "Replay a breakout.",
        "See the decision as of its signal close. Reveal the next ten sessions only when you choose.",
    )
    if run.predictions.empty:
        st.info("This run has no eligible scored events to replay.")
        return
    dates = sorted(run.predictions["signal_session"].unique())
    a, b = st.columns([1, 2])
    selected_date = a.selectbox(
        "Signal date",
        dates,
        format_func=lambda value: pd.Timestamp(value).strftime("%d %b %Y"),
        key="replay-date",
    )
    candidates = run.predictions.loc[
        run.predictions["signal_session"].eq(selected_date)
    ].sort_values(["probability", "symbol"], ascending=[False, True])
    event_id = b.selectbox(
        "Signal",
        candidates["event_id"].tolist(),
        format_func=lambda value: (
            f"{candidates.set_index('event_id').loc[value, 'symbol']} · {candidates.set_index('event_id').loc[value, 'probability']:.1%} estimated probability"
        ),
        key=f"replay-event-{pd.Timestamp(selected_date).date()}",
    )
    replay_key = (run.manifest["model_id"], event_id)
    if st.session_state.get("last_replay_event") != replay_key:
        st.session_state["reveal_future"] = False
        st.session_state["last_replay_event"] = replay_key
    reveal = st.checkbox("Reveal next 10 sessions", key="reveal_future")
    payload = replay_payload(run, event_id, reveal=reveal)
    columns = st.columns(4)
    columns[0].metric("Signal close", f"{payload['signal_close']:.3f}")
    columns[1].metric("Prior 20-session high", f"{payload['reference_high']:.3f}")
    columns[2].metric("Relative volume", f"{payload['relative_volume']:.2f}×")
    columns[3].metric("P(positive net return)", f"{payload['prediction']['probability']:.1%}")
    st.caption(
        "Uncalibrated estimate · fixed model trained on earlier years · fractional adjusted price units."
    )
    st.plotly_chart(
        price_chart(payload["chart"], signal=payload["signal_session"], outcome=payload["outcome"]),
        key="replay-chart",
    )
    if not reveal:
        st.info(
            "Future candles, fill prices, and the outcome are omitted from this replay until reveal."
        )
    elif payload["outcome"]["status"] != "complete":
        st.warning(
            "This event has no complete outcome within the run’s permitted data cutoff. It remains unresolved."
        )
    else:
        outcome = payload["outcome"]
        st.subheader("Revealed outcome · hypothetical isolated trade")
        a, b, c = st.columns(3)
        a.metric(
            "Entry · next open",
            f"{outcome['entry_open']:.3f}",
            help=str(outcome["entry_session"].date()),
        )
        b.metric(
            "Exit · session 10 close",
            f"{outcome['exit_close']:.3f}",
            help=str(outcome["exit_session"].date()),
        )
        c.metric("Net event return", f"{outcome['net_return']:.2%}")
        st.caption(
            "This is one event's return. The Portfolios page accounts for position sizing, cash, capacity and overlapping signals."
        )
        with st.expander("Entry, exit, slippage, and fee calculation"):
            table(
                pd.DataFrame(
                    [
                        {"component": key.replace("_", " "), "value": outcome[key]}
                        for key in (
                            "entry_effective_price",
                            "entry_fee_per_unit",
                            "entry_outlay_per_unit",
                            "exit_effective_price",
                            "exit_fee_per_unit",
                            "exit_proceeds_per_unit",
                        )
                    ]
                )
            )
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("Why this qualified")
        st.write(f"**Price:** {payload['signal_close']:.4f} > {payload['reference_high']:.4f}.")
        st.write(
            f"**Volume:** {payload['signal_volume']:,.0f} ÷ {payload['prior_mean_volume']:,.2f} = **{payload['relative_volume']:.3f}×**, meeting the 1.5× threshold."
        )
        st.caption(
            "Both references use the previous 20 sessions. The current session's high and volume never enter those reference windows."
        )
        with st.expander("Show the exact 20 reference sessions"):
            table(payload["prior_window"])
        st.subheader("Other candidates that day")
        probability_table(
            payload["candidates"][["rank", "symbol", "relative_volume", "probability"]]
        )
    with right:
        st.subheader("What moved this model's estimate")
        contributions = payload["contributions"].copy()
        top = (
            contributions.iloc[
                contributions["contribution_log_odds"].abs().sort_values(ascending=False).index
            ]
            .head(7)
            .sort_values("contribution_log_odds")
        )
        figure = go.Figure(
            go.Bar(
                x=top["contribution_log_odds"],
                y=top["feature"],
                orientation="h",
                marker_color=[
                    GREEN if value >= 0 else RED for value in top["contribution_log_odds"]
                ],
            )
        )
        figure.update_layout(
            height=280,
            margin={"l": 0, "r": 8, "t": 0, "b": 0},
            plot_bgcolor="white",
            font_color=INK,
            xaxis_title="Contribution to raw log odds",
        )
        st.plotly_chart(figure, key="contributions-chart")
        st.caption(
            "Standardized feature × coefficient. Contributions plus the intercept sum to the raw log odds, not the probability. They describe this model, not causal effects."
        )
        with st.expander("All 17 values and contributions"):
            table(contributions)
            st.write(
                f"Intercept: {payload['intercept_log_odds']:.6f}; saved raw margin: {payload['prediction']['raw_margin']:.6f}."
            )


def predictions_page(run):
    heading(
        "Inspect the model estimates.",
        "Every eligible 2023 event is included, including unresolved year-end horizons.",
    )
    metrics = run.manifest
    columns = st.columns(4)
    for column, label, value in zip(
        columns,
        ["Average precision", "Positive-label rate", "Model Brier ↓", "Constant Brier ↓"],
        [
            metrics["average_precision"],
            metrics["evaluation_prevalence"],
            metrics["brier_score"],
            metrics["constant_brier_score"],
        ],
        strict=True,
    ):
        column.metric(label, f"{value:.4f}")
    st.caption(
        f"Saved full-2023 development metrics · {metrics['evaluation_events']} completed outcomes · "
        f"{metrics['scored_events'] - metrics['evaluation_events']} unresolved events. "
        "Filters below change the displayed table only."
    )
    st.info(
        "The model ranks above the constant-score AP baseline, but its probability error is worse than the constant baseline. One development year is not a final validation."
    )
    a, b = st.columns([2, 1])
    symbols = a.multiselect(
        "Filter symbols", sorted(run.predictions["symbol"].unique()), key="prediction-symbols"
    )
    minimum = b.slider(
        "Minimum displayed probability", min_value=0.0, max_value=1.0, value=0.0, step=0.05
    )
    show_outcomes = st.checkbox(
        "Show observed development outcomes", value=False, key="prediction-outcomes"
    )
    frame = run.predictions.loc[run.predictions["probability"].ge(minimum)].copy()
    if symbols:
        frame = frame.loc[frame["symbol"].isin(symbols)]
    columns = ["signal_session", "symbol", "probability", "training_label_end"]
    if show_outcomes:
        columns += ["status", "net_return", "label"]
    frame = frame.sort_values(["signal_session", "symbol"])[columns]
    st.write(f"**{len(frame)} displayed events**")
    probability_table(frame)
    export(frame, "development-predictions.csv")
    if show_outcomes:
        complete = run.predictions.loc[run.predictions["status"].eq("complete")].copy()
        complete["bin"] = pd.cut(
            complete["probability"], bins=np.linspace(0, 1, 6), include_lowest=True
        )
        reliability = (
            complete.groupby("bin", observed=True)
            .agg(
                estimated=("probability", "mean"),
                observed=("label", "mean"),
                support=("label", "size"),
            )
            .reset_index(drop=True)
        )
        figure = go.Figure(
            go.Scatter(
                x=reliability["estimated"],
                y=reliability["observed"],
                mode="lines+markers",
                marker_color=GREEN,
                text=reliability["support"],
                name="2023 empirical bins",
                hovertemplate="Mean estimate %{x:.2f}<br>Observed positive rate %{y:.2f}<br>Events %{text}<extra></extra>",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line={"color": GOLD, "dash": "dash"},
                name="Perfect calibration reference",
            )
        )
        figure.update_layout(
            height=300,
            xaxis_title="Mean estimated probability",
            yaxis_title="Observed positive rate",
            plot_bgcolor="white",
            font_color=INK,
            margin={"t": 25, "b": 0},
        )
        st.subheader("Calibration evidence · complete 2023 set")
        st.plotly_chart(figure, key="calibration-chart")
        st.caption(
            "Five fixed probability bins; some have limited sample support. This diagnostic does not calibrate or refit the model."
        )


def data_quality(run, verification):
    heading(
        "Check the evidence chain.",
        "Provider snapshots → canonical bars → signals → features → saved estimates.",
    )
    st.success("Internal consistency checks passed for this saved run.")
    table(pd.DataFrame(verification["checks"]))
    st.caption(
        f"Verified {verification['verified_at_utc']}. Verification is cached until a referenced artifact changes."
    )
    st.subheader("Symbol coverage and corporate actions")
    coverage = pd.DataFrame(
        [
            {
                "symbol": record["symbol"],
                "status": record["status"],
                "rows": record["rows"],
                "first_session": record["first_session"],
                "last_session": record["last_session"],
                "missing_sessions": len(record["missing_sessions"]),
                "invalid_sessions": len(record["invalid_sessions"]),
                "split_events": len(record["split_events"]),
                "ineligible_volume_windows": record["volume_window_ineligible_rows"],
            }
            for record in run.audit["results"]
        ]
    )
    table(coverage, height=350)
    symbol = st.selectbox("Inspect split events", coverage["symbol"].tolist(), key="split-symbol")
    actions = next(
        record["split_events"] for record in run.audit["results"] if record["symbol"] == symbol
    )
    if actions:
        table(pd.DataFrame(actions))
    else:
        st.info("No split events reported for this symbol in the saved window.")
    st.write(
        "**Split policy:** volume stays on the provider's unverified basis. A split session and the following 20 sessions are excluded from volume-window signals. The first 20 download sessions are also ineligible."
    )
    st.warning(
        "These checks confirm internal arithmetic and consistency. They do not verify the provider against an independent vendor or remove survivorship bias and retrospective-adjustment limitations."
    )
    with st.expander("Run provenance and exact file locations"):
        st.json(
            {
                "run": str(run.path),
                "batch": str(run.batch),
                "model_id": run.manifest["model_id"],
                "data_sha256": run.manifest["data_sha256"],
                "training_label_end": run.manifest["training_label_end"],
                "training_sklearn_version": run.manifest["sklearn_version"],
                "training_code_sha256": run.manifest["code_sha256"],
                "training_dependencies_sha256": run.manifest["dependencies_sha256"],
            }
        )
    st.download_button(
        "Download verification JSON",
        json.dumps(verification, indent=2),
        file_name="verification.json",
        mime="application/json",
    )


def learn_method():
    heading(
        "Learn what the signal means.",
        "Separate the momentum hypothesis, the breakout rule, and the model's prediction.",
    )
    st.subheader("1 · Momentum is a hypothesis about persistence")
    st.write(
        "Past-return momentum asks whether earlier winners tend to keep outperforming. A breakout instead asks whether today's completed close has crossed a prior price range. They are related research ideas, with different definitions and horizons."
    )
    st.subheader("2 · Our exact price and volume test")
    st.latex(r"B_t = \max(H_{t-20},\ldots,H_{t-1})")
    st.latex(r"RV_t = \frac{V_t}{\frac{1}{20}\sum_{j=1}^{20}V_{t-j}}")
    st.latex(r"\mathrm{rule\ hit}_t = (C_t > B_t)\;\land\;(RV_t \geq 1.5)")
    st.write(
        "The current session is excluded from both references. A close equal to the prior high fails; volume exactly at 1.5× passes. Invalid denominators, gaps, and affected split windows cannot create eligible signals."
    )
    st.info(
        "20 sessions, 1.5× volume, and a ten-session hold are declared experimental settings. The papers reviewed do not prove this exact combination is optimal or profitable."
    )
    st.subheader("3 · Observe first, enter next session")
    st.markdown(
        "**Signal:** after session t closes → **Entry:** open at t+1 → **Exit:** close at t+10. Count exchange sessions, including shortened sessions; skip weekends and exchange holidays."
    )
    st.latex(r"r_{net}=\frac{C_{exit}(1-s)(1-f)}{O_{entry}(1+s)(1+f)}-1")
    st.caption(
        "s = 0.0005 adverse slippage and f = 0.0002 proportional fee per side. Label = 1 only if net return > 0. Incomplete outcomes stay unresolved."
    )
    st.subheader("4 · Features describe the signal; the model estimates an outcome")
    st.write(
        "The 17 features describe momentum, trend, breakout distance, volume, volatility, candle structure, and the market. Scaling is fitted on earlier training events only. A logistic probability estimates a positive net event return; it does not estimate expected profit size."
    )
    with st.expander("All 17 formulas and exact rolling conventions", expanded=False):
        st.markdown((CODE_ROOT / "docs/feature_dictionary.md").read_text())
    st.caption(
        "ATR convention: our saved feature uses a simple 14-session average of true range divided by close, not Wilder's recursive smoothing. ATR measures volatility, not bullish direction."
    )
    st.divider()
    st.subheader("Research checked · foundations and recent work")
    sources = json.loads((CODE_ROOT / "docs/research_sources.json").read_text())
    for source in sorted(sources, key=lambda row: row["year"] or 0, reverse=True):
        with st.expander(f"{source['year'] or 'Education'} · {source['title']}"):
            st.markdown(f"**{source['authors']}** · {source['type']}  \n{source['finding']}")
            st.write(source["application"])
            st.caption(f"Review access: {source['access']}")
            st.markdown(f"[Read the original source]({source['url']})")
    with st.expander("Full methodology review and verification limits"):
        st.markdown((CODE_ROOT / "docs/research_review.md").read_text())


with st.sidebar:
    st.markdown(
        '<div class="brand">↗ Momentum Lab</div><div class="brand-sub">RESEARCH YOU CAN REPLAY</div>',
        unsafe_allow_html=True,
    )
    page = st.radio("Navigate", PAGES, label_visibility="collapsed", key="navigation")
    st.divider()
    runs = available_runs(ROOT)
    if not runs:
        st.error("No supported saved prediction run was found.")
        st.code(
            "uv run momentum-breakout fetch --full\nuv run momentum-breakout build-events\nuv run momentum-breakout prototype"
        )
        st.stop()
    run_path = st.selectbox(
        "Saved experiment", runs, format_func=lambda path: path.name, key="selected-run"
    )
    st.caption("Saved logistic model · no live trading or UI retraining.")

if page == "Upload CSVs":
    from momentum_breakout.dashboard.upload_ui import render_upload

    render_upload(ROOT)
    st.stop()

try:
    with st.spinner("Verifying source data, formulas, and saved predictions…"):
        run, verification = get_run(str(ROOT), str(run_path), artifact_fingerprint(ROOT, run_path))
except (ValueError, OSError, KeyError) as error:
    st.error(f"Cannot load this saved experiment: {error}")
    st.stop()
if verification["status"] != "passed":
    st.error("Verification failed. Resolve the inconsistencies before this run is displayed.")
    table(pd.DataFrame(verification["checks"]))
    st.stop()
with st.sidebar:
    st.markdown('<div class="status">✓ Internal consistency verified</div>', unsafe_allow_html=True)
    st.caption(
        f"{len(run.config.data.universe)}-stock convenience universe\n\n"
        "Adjusted synthetic price units\n\nNot a validated trading edge"
    )

if run.manifest.get("kind") == "own_data_scoring" and page in ("Overview", "Predictions"):
    from momentum_breakout.dashboard.scoring_view import render_scored

    render_scored(run, page)
elif page == "Overview":
    overview(run)
elif page == "Market explorer":
    market_explorer(run)
elif page == "Breakout replay":
    breakout_replay(run)
elif page == "Predictions":
    predictions_page(run)
elif page == "Portfolios":
    from momentum_breakout.dashboard.portfolio_view import render_portfolio

    render_portfolio(run)
elif page == "Research Results":
    from momentum_breakout.dashboard.research_view import render_research

    render_research(run)
elif page == "Data quality":
    data_quality(run, verification)
else:
    learn_method()
