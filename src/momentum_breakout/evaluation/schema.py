"""Stable timestamp resolution across pandas and Parquet round trips."""

import pandas as pd


def normalize_dates(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for name in frame.select_dtypes(include=["datetime64"]).columns:
        frame[name] = frame[name].dt.as_unit("ns")
    return frame
