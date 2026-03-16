from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from twin_config import RAW_DATA_DIR, PROCESSED_DATA_DIR


@dataclass
class MacroDataIngestor:
    """
    Fetch and preprocess macroeconomic and logistics data.

    This is written to support both live (FRED/Kaggle) and offline CSV modes.
    The actual API keys and dataset downloads are expected to be configured
    outside the library (e.g., via environment variables and CLI scripts).
    """

    data_dir: Path

    def fred_to_csv(self, series_ids: list[str], start: str, end: str, api_key: Optional[str] = None) -> Path:
        """
        Download FRED time series and save as a CSV under data/processed.
        """
        from fredapi import Fred

        fred = Fred(api_key=api_key)
        frames = []
        for series_id in series_ids:
            s = fred.get_series(series_id, observation_start=start, observation_end=end)
            df = s.to_frame(name=series_id)
            df.index.name = "date"
            frames.append(df)

        merged = pd.concat(frames, axis=1)
        processed_path = self.data_dir / "processed" / "fred_macro.csv"
        processed_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(processed_path)
        return processed_path

    def load_local_macro(self) -> pd.DataFrame:
        """
        Load preprocessed macro dataset from data/processed.
        """
        path = self.data_dir / "processed" / "fred_macro.csv"
        return pd.read_csv(path, parse_dates=["date"])


def load_fred_series(series_ids: list[str], start: str, end: str, api_key: Optional[str] = None) -> pd.DataFrame:
    """
    Convenience wrapper that downloads FRED series and returns a DataFrame.
    """
    ingestor = MacroDataIngestor(data_dir=PROCESSED_DATA_DIR.parent)
    csv_path = ingestor.fred_to_csv(series_ids=series_ids, start=start, end=end, api_key=api_key)
    return pd.read_csv(csv_path, parse_dates=["date"])


def load_kaggle_logistics_data(filename: str) -> pd.DataFrame:
    """
    Load a Kaggle logistics CSV from data/raw.
    """
    path = RAW_DATA_DIR / filename
    return pd.read_csv(path)


def build_shock_training_dataset(macro_df: pd.DataFrame, logistics_df: pd.DataFrame) -> pd.DataFrame:
    """
    Lightweight placeholder joining macro and logistics data on a 'date' column.
    """
    logistics_df = logistics_df.copy()
    macro_df = macro_df.copy()
    if "date" in logistics_df.columns:
        logistics_df["date"] = pd.to_datetime(logistics_df["date"])
    if "date" in macro_df.columns:
        macro_df["date"] = pd.to_datetime(macro_df["date"])
    merged = pd.merge(logistics_df, macro_df, on="date", how="left")
    out_path = PROCESSED_DATA_DIR / "shock_training_data.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False)
    return merged

