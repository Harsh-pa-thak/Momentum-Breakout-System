"""Local upload wizard; validated inputs are isolated from the research dataset."""

import json
from datetime import date
from hashlib import sha256
from io import BytesIO

import pandas as pd
import streamlit as st

from momentum_breakout.dashboard.artifacts import available_runs
from momentum_breakout.data.canonical import REQUIRED
from momentum_breakout.data.uploads import score_uploads, validate_uploads


def activate(path):
    st.session_state["selected-run"] = path
    st.session_state["navigation"] = "Overview"


def render_upload(root):
    st.title("Upload your own data")
    st.write(
        "Combine stock CSVs and the SPY benchmark, validate them, then score with a saved model. No model is retrained."
    )
    models = [path for path in available_runs(root) if path.parent.name == "prototypes"]
    model = st.selectbox(
        "Source model", models, format_func=lambda path: path.name, key="upload-model"
    )
    stocks = st.file_uploader(
        "Stock CSV files (one symbol per file)",
        type=["csv"],
        accept_multiple_files=True,
        key="upload-stocks",
    )
    benchmark = st.file_uploader("SPY benchmark CSV", type=["csv"], key="upload-benchmark")
    st.caption(
        "Use daily US regular-session bars. Dates should be YYYY-MM-DD. At least 252 earlier stock sessions are needed for model eligibility."
    )
    st.code("Date,Open,High,Low,Close,Adj Close,Volume,Dividends,Stock Splits", language=None)
    if not stocks or benchmark is None:
        st.info("Choose at least one stock CSV and the SPY benchmark to continue.")
        return
    files = {}
    for index, upload in enumerate(stocks):
        symbol = st.text_input(
            f"Symbol for {upload.name}",
            value=upload.name.rsplit(".", 1)[0].upper(),
            key=f"upload-symbol-{index}-{upload.name}-{sha256(upload.getvalue()).hexdigest()}",
        )
        if symbol in files or symbol == "SPY":
            st.error("Stock symbols must be unique and exclude SPY.")
            return
        files[symbol] = upload.getvalue()
    files["SPY"] = benchmark.getvalue()
    try:
        previews = {symbol: pd.read_csv(BytesIO(raw)) for symbol, raw in files.items()}
        common = sorted(set.intersection(*(set(frame.columns) for frame in previews.values())))
        st.subheader("Map your CSV columns")
        mapping = {}
        columns = st.columns(3)
        aliases = {
            "date": "date",
            "session": "date",
            "adjclose": "adjclose",
            "stocksplits": "stocksplits",
        }

        def normalize(value):
            return aliases.get(
                "".join(filter(str.isalnum, value.lower())),
                "".join(filter(str.isalnum, value.lower())),
            )

        for index, field in enumerate(["Date", *REQUIRED]):
            matches = [name for name in common if normalize(name) == normalize(field)]
            options = ["Choose a column", *common]
            mapping[field] = columns[index % 3].selectbox(
                field,
                options,
                index=options.index(matches[0]) if matches else 0,
                key=f"upload-map-{field}",
            )
        if "Choose a column" in mapping.values():
            st.info(
                "Map every field. Adjusted close and action fields must be supplied explicitly."
            )
            return
        if len(set(mapping.values())) != len(mapping):
            st.error("Each field must map to a distinct CSV column.")
            return
        ranges = [
            (
                pd.to_datetime(frame[mapping["Date"]], errors="raise").min().date(),
                pd.to_datetime(frame[mapping["Date"]], errors="raise").max().date(),
            )
            for frame in previews.values()
        ]
        earliest, latest = max(item[0] for item in ranges), min(item[1] for item in ranges)
        if earliest >= latest:
            st.error("The stock and benchmark files have no common date window.")
            return
        a, b = st.columns(2)
        date_key = sha256(b"".join(files.values()) + str(mapping).encode()).hexdigest()[:16]
        start = a.date_input(
            "Data start",
            earliest,
            min_value=earliest,
            max_value=latest,
            key=f"upload-start-{date_key}",
        )
        end = b.date_input(
            "Data end (inclusive)",
            latest,
            min_value=earliest,
            max_value=latest,
            key=f"upload-end-{date_key}",
        )
        st.dataframe(next(iter(previews.values())).head(5), hide_index=True)
        source = st.text_input(
            "Data source / export description", value="User CSV export", key="upload-source"
        )
        convention = st.checkbox(
            "I confirm OHLC and adjusted close use compatible bases, and dividends/splits are provided accurately.",
            key="upload-convention",
        )
        signature = sha256(
            json.dumps(
                {
                    "files": {key: sha256(value).hexdigest() for key, value in files.items()},
                    "mapping": mapping,
                    "start": str(start),
                    "end": str(end),
                    "source": source,
                    "convention": convention,
                    "model": str(model),
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        if st.button("Validate dataset", disabled=not convention, key="validate-upload"):
            with st.spinner("Saving original CSVs and auditing every expected session…"):
                batch, audit = validate_uploads(root, model, files, mapping, start, end, source)
            st.session_state["upload-validation"] = (signature, batch, audit)
        validated = st.session_state.get("upload-validation")
        if not validated or validated[0] != signature:
            st.info(
                "Validate this exact selection before scoring. Changing files, mapping, or dates requires a new validation."
            )
            return
        _, batch, audit = validated
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "symbol": row["symbol"],
                        "status": row["status"],
                        "rows": row.get("rows", 0),
                        "missing_sessions": len(row.get("missing_sessions", [])),
                        "error": row.get("error", ""),
                    }
                    for row in audit["results"]
                ]
            ),
            hide_index=True,
        )
        if audit["status"] != "passed":
            st.error(
                "Validation failed. Correct gaps, column mappings, invalid bars, or corporate actions before scoring."
            )
            st.download_button(
                "Download validation report", json.dumps(audit, indent=2), "upload-audit.json"
            )
            return
        st.success("All stock and benchmark files passed validation.")
        manifest = json.loads((model / "report.json").read_text())
        first_allowed = max(
            start, pd.Timestamp(manifest["training_label_end"]).date() + pd.Timedelta(days=1)
        )
        default_end = min(end, date(2023, 12, 31)) if end < date(2026, 1, 1) else end
        default_start = (
            max(first_allowed, date(2026, 1, 1)) if end >= date(2026, 1, 1) else first_allowed
        )
        if default_start > default_end:
            st.warning(
                "There is no scoring period after training and outside the reserved 2024–2025 holdout."
            )
            return
        a, b = st.columns(2)
        score_start = a.date_input("Score from", default_start, key=f"score-start-{signature}")
        score_end = b.date_input("Score through", default_end, key=f"score-end-{signature}")
        st.caption(
            "Scores must follow the training cutoff. 2024–2025 remain reserved; 2023 or 2026 onward can be scored. Missing future outcomes remain unresolved."
        )
        score_signature = (signature, str(score_start), str(score_end))
        if st.button("Score validated data", key="score-upload"):
            with st.spinner(
                "Building features, scoring without fitting, and verifying the saved run…"
            ):
                destination = score_uploads(root, model, batch, score_start, score_end)
                from momentum_breakout.dashboard.artifacts import load_saved_run
                from momentum_breakout.dashboard.verification import verify_run, write_verification

                report = verify_run(load_saved_run(root, destination))
                write_verification(report, destination / "verification.json")
                if report["status"] != "passed":
                    st.error("Saved-run verification failed.")
                    st.json(report)
                    return
            st.session_state["upload-result"] = (score_signature, destination)
        result = st.session_state.get("upload-result")
        if result and result[0] == score_signature:
            info = json.loads((result[1] / "report.json").read_text())
            st.success(
                f"Saved {info['scored_events']} predictions. The source model and original research data were not changed."
            )
            st.button(
                "Open scored experiment", on_click=activate, args=(result[1],), key="open-upload"
            )
    except (ValueError, OSError, KeyError, TypeError) as error:
        st.error(str(error))
