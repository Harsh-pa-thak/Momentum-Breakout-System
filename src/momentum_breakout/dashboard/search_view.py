"""Inspect saved bounded search; rendering never fits or selects new models."""

from pathlib import Path
from shlex import quote

import pandas as pd
import plotly.express as px
import streamlit as st

from momentum_breakout.dashboard.artifacts import artifact_fingerprint, load_saved_run
from momentum_breakout.evaluation.search_artifacts import available_searches, load_search


@st.cache_resource(show_spinner=False)
def _saved_search(root, source, path, fingerprint):
    return load_search(load_saved_run(Path(root), Path(source)), Path(path))


def _table(frame, name):
    st.dataframe(frame, hide_index=True, width="stretch")
    st.download_button(
        "Download CSV",
        frame.to_csv(index=False).encode(),
        file_name=f"search_{name}.csv",
        mime="text/csv",
        key=f"search-export-{name}",
    )


def render_search(run):
    st.title("Model search")
    st.info(
        "Development model and calibration selection. Thresholds, ML portfolio comparisons, "
        "robustness checks and the 2024–2025 holdout are pending."
    )
    paths = available_searches(run)
    if not paths:
        st.write("No saved bounded search for this experiment yet.")
        relative = run.path.relative_to(run.root) if run.path.is_relative_to(run.root) else run.path
        command = f"uv run momentum-breakout search-models --run {quote(str(relative))}"
        st.code(f"{command} --audit-only\n{command}")
        return
    if st.session_state.get("search-run") not in paths:
        st.session_state["search-run"] = paths[0]
    path = st.selectbox(
        "Saved bounded search", paths, format_func=lambda value: value.name, key="search-run"
    )
    fingerprint = artifact_fingerprint(run.root, run.path) + tuple(
        (str(file), file.stat().st_size, file.stat().st_mtime_ns)
        for file in sorted(path.glob("*"))
        if file.is_file()
    )
    try:
        with st.spinner("Verifying saved partitions, models, calibration and selection…"):
            saved = _saved_search(str(run.root), str(run.path), str(path), fingerprint)
    except (OSError, ValueError, KeyError, AssertionError) as error:
        st.error(f"Cannot verify this model search: {error}")
        return
    result, report = saved.result, saved.manifest
    tables, selection = result.tables, result.selection
    st.caption(
        f"Protocol {saved.protocol.protocol_version} · {report['status']} · development 2020–2023"
    )
    st.write(
        "Base models use earlier years; the immediately preceding year is reserved for sigmoid "
        "calibration. Both label boundaries are purged across stocks. Calibration is chosen by "
        "equal-fold Brier score; settings and families by average-precision lift, "
        "then Brier score. "
        "These selections reuse development outcomes and may be optimistic."
    )
    if selection["blockers"]:
        st.warning("Fitting blocked: " + "; ".join(selection["blockers"]))
    if not selection["sigmoid_enabled"]:
        st.warning("Sigmoid calibration disabled globally by calibration-year support checks.")
    if selection["status"] == "blocked_missing_family":
        st.warning("At least one family has no eligible setting. Inspect all failed trials.")
    if selection["families"]:
        _table(
            pd.DataFrame(
                [{"family": name, **values} for name, values in selection["families"].items()]
            ),
            "selected_models",
        )
        st.write(
            f"Primary development family: {selection['primary_family'] or 'selection blocked'}"
        )
    tabs = st.tabs(["Candidates", "Chronology and support", "Diagnostics", "Trials and provenance"])
    with tabs[0]:
        _table(tables["candidates"], "candidates")
    with tabs[1]:
        timeline = []
        for row in tables["folds"].itertuples(index=False):
            for label in ("fit", "calibration", "evaluation"):
                timeline.append(
                    {
                        "fold": row.fold,
                        "partition": label,
                        "start": getattr(row, f"{label}_start"),
                        "end": getattr(row, f"{label}_end") + pd.Timedelta(days=1),
                    }
                )
        figure = px.timeline(
            pd.DataFrame(timeline), x_start="start", x_end="end", y="fold", color="partition"
        )
        figure.update_yaxes(autorange="reversed", type="category")
        st.plotly_chart(figure, width="stretch")
        _table(tables["folds"], "folds")
        _table(tables["membership"], "membership")
        _table(tables["coverage"], "coverage")
    with tabs[2]:
        available = [key for key, value in result.metrics.items() if value["folds"]]
        if not available:
            st.write("No fitted predictions in this run.")
        else:
            if st.session_state.get("search-candidate") not in available:
                st.session_state["search-candidate"] = available[0]
            candidate = st.selectbox("Inspect candidate", available, key="search-candidate")
            sid, method = candidate.split("/")
            metrics = result.metrics[candidate]
            _table(
                pd.DataFrame(
                    [{"fold": name, **values} for name, values in metrics["folds"].items()]
                ),
                "fold_metrics",
            )
            fold = st.selectbox(
                "Diagnostic period", [*metrics["folds"], "pooled"], key="search-fold"
            )
            pr, calibration = [
                table.loc[table.setting_id.eq(sid) & table.method.eq(method) & table.fold.eq(fold)]
                for table in (tables["pr_curves"], tables["calibration"])
            ]
            st.plotly_chart(
                px.line(pr, x="recall", y="precision", color="model", line_shape="hv"),
                width="stretch",
            )
            observed = calibration.loc[calibration["count"].gt(0)]
            figure = px.scatter(
                observed, x="mean_probability", y="positive_rate", color="model", size="count"
            )
            figure.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dash"})
            figure.update_xaxes(range=[0, 1])
            figure.update_yaxes(range=[0, 1])
            st.plotly_chart(figure, width="stretch")
            st.json({"macro": metrics["macro"], "pooled": metrics["pooled"]})
            _table(calibration, "calibration")
        _table(tables["predictions"], "predictions")
    with tabs[3]:
        _table(tables["trials"], "trials")
        with st.expander("Protocol and verification"):
            st.json(saved.protocol.model_dump(mode="json"))
            st.json(report)
