"""Presentation of user data scores without borrowing training-evaluation metrics."""

import streamlit as st


def render_scored(run, page):
    st.title("Your uploaded experiment" if page == "Overview" else "Your model scores")
    st.caption(
        f"Frozen model · {run.manifest['scoring_start']} through {run.manifest['scoring_end']} · no retraining"
    )
    columns = st.columns(4)
    for column, label, value in zip(
        columns,
        [
            "Uploaded bars",
            "Rule hits",
            "Eligible scores",
            "Insufficient feature history / eligibility",
        ],
        [
            len(run.bars),
            len(run.events),
            len(run.predictions),
            int((~run.features["feature_eligible"]).sum()),
        ],
        strict=True,
    ):
        column.metric(label, f"{value:,}")
    st.info(
        "These are experimental estimates from the existing model on user-provided data. Source-model validation metrics do not measure this dataset’s performance."
    )
    symbols = st.multiselect(
        "Filter scored symbols", sorted(run.config.data.universe), key="own-score-symbols"
    )
    show = st.checkbox("Show observed uploaded-data outcomes", key="own-show-outcomes")
    frame = run.predictions.copy()
    if symbols:
        frame = frame.loc[frame["symbol"].isin(symbols)]
    fields = ["signal_session", "symbol", "probability", "training_label_end"]
    if show:
        fields += ["status", "net_return", "label"]
    st.dataframe(
        frame[fields].sort_values(["signal_session", "symbol"]), hide_index=True, width="stretch"
    )
    st.download_button(
        "Download these predictions",
        frame[fields].to_csv(index=False),
        "own-data-predictions.csv",
        "text/csv",
    )
    if frame.empty:
        st.info(
            "No eligible scored events in this selection. Inspect raw rule hits in Market explorer; model scoring needs 252 earlier stock sessions."
        )
    st.subheader("Detected price/volume rule hits")
    st.dataframe(
        run.events[
            ["signal_session", "symbol", "signal_close", "reference_high", "relative_volume"]
        ],
        hide_index=True,
        width="stretch",
    )
    st.download_button(
        "Download all detections",
        run.events.to_csv(index=False),
        "own-data-detections.csv",
        "text/csv",
    )
