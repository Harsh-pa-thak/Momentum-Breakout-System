"""Read saved support and OOS results; dashboard navigation never fits models."""

from pathlib import Path
from shlex import quote

import pandas as pd
import plotly.express as px
import streamlit as st

from momentum_breakout.dashboard.artifacts import (
    SavedRun,
    artifact_fingerprint,
    load_saved_run,
    local_path,
)
from momentum_breakout.evaluation.artifacts import available_evaluations, load_evaluation
from momentum_breakout.features.core import FEATURE_COLUMNS


@st.cache_resource(show_spinner=False)
def _saved_evaluation(root: str, source: str, path: str, fingerprint: tuple):
    return load_evaluation(load_saved_run(Path(root), Path(source)), Path(path))


def _table(frame, name):
    st.dataframe(frame, hide_index=True, width="stretch")
    st.download_button(
        "Download CSV",
        frame.to_csv(index=False).encode(),
        file_name=f"research_{name}.csv",
        mime="text/csv",
        key=f"research-{name}",
    )


def render_research(run: SavedRun):
    st.title("Research Results")
    if run.manifest.get("kind") == "own_data_scoring":
        st.info(
            "This page shows development model evaluations for original research experiments. "
            "Your uploaded experiment keeps its existing frozen-model scores."
        )
        source = local_path(run.root, run.manifest["source_model_run"])

        def select_source():
            st.session_state["selected-run"] = source

        st.button(
            "View source experiment’s research results",
            on_click=select_source,
            key="research-source",
        )
        return
    mode = st.radio(
        "Research experiment",
        ["Fixed logistic evaluation", "Bounded model search"],
        key="research-mode",
        horizontal=True,
    )
    if mode == "Bounded model search":
        from momentum_breakout.dashboard.search_view import render_search

        render_search(run)
        return
    paths = available_evaluations(run)
    if not paths:
        st.info("No saved support audit or expanding-window evaluation for this experiment yet.")
        relative = run.path.relative_to(run.root) if run.path.is_relative_to(run.root) else run.path
        st.code(
            f"uv run momentum-breakout evaluate --run {quote(str(relative))} --audit-only\n"
            f"uv run momentum-breakout evaluate --run {quote(str(relative))}"
        )
        st.caption(
            "The first command audits without fitting. The second fits only after support "
            "checks pass. The dashboard reads saved results."
        )
        return
    if st.session_state.get("research-evaluation") not in paths:
        st.session_state["research-evaluation"] = paths[0]
    path = st.selectbox(
        "Saved development evaluation",
        paths,
        format_func=lambda item: item.name,
        key="research-evaluation",
    )
    fingerprint = artifact_fingerprint(run.root, run.path) + tuple(
        (str(file), file.stat().st_size, file.stat().st_mtime_ns)
        for file in sorted(path.glob("*"))
        if file.is_file()
    )
    try:
        with st.spinner(
            "Checking saved audit tables, temporal boundaries and prediction arithmetic…"
        ):
            result = _saved_evaluation(str(run.root), str(run.path), str(path), fingerprint)
    except (OSError, ValueError, KeyError, AssertionError) as error:
        st.error(f"Cannot verify these research results: {error}")
        return
    report, tables, plan = result.manifest, result.tables, result.plan
    st.caption(
        f"{plan.training_start}–{plan.development_end} development · "
        f"{plan.holdout_start}–{plan.holdout_end} holdout reserved · {report['status']}"
    )
    st.write(
        "Each fold trains on earlier years across all stocks, then scores the next "
        "validation year. Training labels must end before validation begins. "
        "One C=1 logistic setting uses training-only scaling; the constant comparator "
        "uses that fold’s training prevalence."
    )
    st.info(
        "These are development results. The earlier 2023 prototype had already been inspected. "
        "No hyperparameter search, calibration fit or selection threshold is chosen here."
    )
    columns = st.columns(4)
    for column, label, value in zip(
        columns,
        ["Development rule hits", "Feature eligible", "Usable folds", "Completed models"],
        [
            report["raw_development_events"],
            report["eligible_events"],
            report["usable_folds"],
            report["completed_folds"],
        ],
        strict=True,
    ):
        column.metric(label, f"{value:,}")
    if report["blockers"]:
        st.warning(
            "Model fitting blocked: "
            + "; ".join(report["blockers"])
            + ". All requested folds and support failures remain in the audit."
        )
    elif report["status"] == "audit_only":
        st.info("Audit-only run: no models were fitted. Select an evaluated run to see metrics.")
    elif report["status"] == "partial_evaluation":
        st.warning("Some fitting attempts failed. Results are partial; inspect every trial below.")
    timeline = []
    for row in tables["folds"].itertuples(index=False):
        timeline.extend(
            [
                {
                    "fold": row.fold,
                    "partition": "Training history (labels purged)",
                    "start": row.training_start,
                    "end": row.validation_start,
                },
                {
                    "fold": row.fold,
                    "partition": "Validation",
                    "start": row.validation_start,
                    "end": row.validation_end + pd.Timedelta(days=1),
                },
            ]
        )
    figure = px.timeline(
        pd.DataFrame(timeline),
        x_start="start",
        x_end="end",
        y="fold",
        color="partition",
        title="Expanding training history and shared annual boundaries",
    )
    figure.update_yaxes(autorange="reversed", type="category")
    st.plotly_chart(figure, width="stretch")
    _table(tables["folds"], "fold_support")
    tabs = st.tabs(["Fold results", "Data support", "Feature audit", "Predictions and provenance"])
    with tabs[0]:
        metrics = result.metrics
        if not metrics["folds"]:
            st.info("No fitted fold results in this run. Support tables remain available.")
        else:
            comparison = pd.DataFrame(
                [{"fold": name, **values} for name, values in metrics["folds"].items()]
            )
            _table(comparison, "fold_metrics")
            st.plotly_chart(
                px.bar(
                    comparison,
                    x="fold",
                    y=["average_precision", "constant_average_precision"],
                    barmode="group",
                    title="Average precision · higher is better",
                ),
                width="stretch",
            )
            st.plotly_chart(
                px.bar(
                    comparison,
                    x="fold",
                    y=["brier_score", "constant_brier_score"],
                    barmode="group",
                    title="Brier score · lower is better",
                ),
                width="stretch",
            )
            fold = st.selectbox(
                "Inspect validation predictions", [*metrics["folds"], "pooled"], key="research-fold"
            )
            curves = tables["pr_curves"].loc[tables["pr_curves"]["fold"].eq(fold)]
            st.plotly_chart(
                px.line(
                    curves,
                    x="recall",
                    y="precision",
                    color="model",
                    line_shape="hv",
                    title="Precision–recall curve",
                ),
                width="stretch",
            )
            calibration = tables["calibration"].loc[
                tables["calibration"]["fold"].eq(fold) & tables["calibration"]["count"].gt(0)
            ]
            figure = px.scatter(
                calibration,
                x="mean_probability",
                y="positive_rate",
                color="model",
                size="count",
                hover_data=["count", "lower", "upper"],
                title="Reliability · fixed bins, sample counts shown",
            )
            figure.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dash"})
            figure.update_xaxes(range=[0, 1])
            figure.update_yaxes(range=[0, 1])
            st.plotly_chart(figure, width="stretch")
            st.caption(
                "AP is non-interpolated average precision. Within a fold, the constant model’s "
                "AP equals validation prevalence. Pooled constant scores can differ across folds "
                "because training prevalence changes. Reliability plots are diagnostics, "
                "not fitted calibration."
            )
            with st.expander("Macro and pooled metrics"):
                st.json({"macro": metrics["macro"], "pooled": metrics["pooled"]})
                st.caption(
                    "Macro averages weight folds equally. Pooled metrics combine all completed "
                    "validation events; they are not averages of fold AP values. Outcomes "
                    "overlap across stocks and sessions; these are descriptive metrics."
                )
    with tabs[1]:
        st.caption(
            "Yearly support censors outcomes at that signal year’s end. Only feature-eligible "
            "events enter class counts. Missing/unresolved outcomes remain explicit."
        )
        st.plotly_chart(
            px.bar(
                tables["year_support"],
                x="year",
                y=["raw_events", "feature_eligible"],
                barmode="group",
                title="Detection and feature support by year",
            ),
            width="stretch",
        )
        _table(tables["year_support"], "year_support")
        symbols = st.multiselect(
            "Inspect audited symbols", sorted(run.config.data.universe), key="research-symbols"
        )
        support, coverage = tables["symbol_support"], tables["coverage"]
        if symbols:
            support = support.loc[support["symbol"].isin(symbols)]
            coverage = coverage.loc[coverage["symbol"].isin([*symbols, run.config.data.benchmark])]
        _table(support, "symbol_support")
        _table(coverage, "coverage")
        st.plotly_chart(
            px.line(
                tables["clustering"],
                x="signal_session",
                y="eligible_events",
                title="Daily event clustering · zero-event sessions included",
            ),
            width="stretch",
        )
        _table(tables["membership"], "membership")
    with tabs[2]:
        st.caption(
            "Exploratory statistics use development events only. "
            "Label correlations are descriptive "
            "and do not determine feature selection or preprocessing in these fits."
        )
        _table(tables["feature_profile"], "feature_profile")
        correlations = tables["feature_correlations"].set_index("feature")[FEATURE_COLUMNS]
        st.plotly_chart(
            px.imshow(
                correlations,
                zmin=-1,
                zmax=1,
                color_continuous_scale="RdBu_r",
                aspect="auto",
                title="Development feature correlations",
            ),
            width="stretch",
        )
    with tabs[3]:
        st.caption(
            "Historical OOS predictions. Year-end unresolved rows retain scores "
            "and have blank outcomes."
        )
        _table(tables["predictions"], "predictions")
        _table(tables["trials"], "trials")
        with st.expander("Recorded protocol and verification"):
            st.json(report)
