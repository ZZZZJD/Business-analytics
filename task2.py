from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt



@dataclass
class Config:
    input_csv: str = "412JourneyDataExtract15Jan2025-31Jan2025.csv"
    out_dir: str = "outputs"
    min_duration_sec: int = 60
    max_duration_sec: int = 6 * 60 * 60
    privacy_minimise: bool = True


def find_first_existing(col_candidates: List[str], columns: List[str]) -> Optional[str]:
    for c in col_candidates:
        if c in columns:
            return c
    return None


def detect_start_end_columns(df: pd.DataFrame) -> Tuple[str, str]:
    cols = df.columns.tolist()

    start_col = find_first_existing(
        ["Start date", "Start Date", "start_date", "StartDate", "Start_Time", "Start time", "start_time"],
        cols
    )
    end_col = find_first_existing(
        ["End date", "End Date", "end_date", "EndDate", "End_Time", "End time", "end_time"],
        cols
    )

    if start_col is None or end_col is None:
        raise ValueError(
            "Could not detect Start/End datetime columns.\n"
            f"Columns found: {cols}\n"
            "Please edit detect_start_end_columns() candidates to match your file."
        )
    return start_col, end_col


def init_report() -> Dict[str, Any]:
    return {
        "rows_raw": None,
        "rows_after_dropna_time": None,
        "rows_after_dedup": None,
        "rows_after_duration_filter": None,
        "missing_values": {},
        "duplicates": {},
        "timestamp_parse": {},
        "duration_checks": {},
        "feature_engineering": {},
        "privacy_minimisation": {},
        "notes": []
    }


def load_data(cfg: Config, report: Dict[str, Any]) -> pd.DataFrame:
    df = pd.read_csv(cfg.input_csv)
    report["rows_raw"] = int(len(df))
    report["missing_values"]["raw_missing_by_column"] = df.isna().sum().sort_values(ascending=False).to_dict()
    return df


def parse_timestamps(df: pd.DataFrame, start_col: str, end_col: str, report: Dict[str, Any]) -> pd.DataFrame:
    df[start_col] = pd.to_datetime(df[start_col], errors="coerce")
    df[end_col] = pd.to_datetime(df[end_col], errors="coerce")

    n_start_bad = int(df[start_col].isna().sum())
    n_end_bad = int(df[end_col].isna().sum())

    report["timestamp_parse"] = {
        "start_col": start_col,
        "end_col": end_col,
        "unparseable_start": n_start_bad,
        "unparseable_end": n_end_bad,
    }

    before = len(df)
    df = df.dropna(subset=[start_col, end_col]).copy()
    after = len(df)
    report["rows_after_dropna_time"] = int(after)
    report["notes"].append(
        f"Dropped {before - after} rows with missing/unparseable Start/End timestamps."
    )
    return df


def remove_duplicates(df: pd.DataFrame, start_col: str, end_col: str, report: Dict[str, Any]) -> pd.DataFrame:
    before = len(df)

    dedup_subset = [start_col, end_col]

    optional_cols = [
        "StartStation", "Start station", "Start station name", "Start Station",
        "EndStation", "End station", "End station name", "End Station",
        "Bike ID", "BikeId", "Bike", "Bike model"
    ]
    for c in optional_cols:
        if c in df.columns and c not in dedup_subset:
            dedup_subset.append(c)

    df = df.drop_duplicates(subset=dedup_subset).copy()
    after = len(df)

    report["duplicates"] = {
        "dedup_subset": dedup_subset,
        "rows_removed_as_duplicates": int(before - after),
    }
    report["rows_after_dedup"] = int(after)
    return df


def compute_and_filter_duration(df: pd.DataFrame, start_col: str, end_col: str, cfg: Config, report: Dict[str, Any]) -> pd.DataFrame:
    df["duration_sec"] = (df[end_col] - df[start_col]).dt.total_seconds()

    neg = int((df["duration_sec"] < 0).sum())
    zero = int((df["duration_sec"] == 0).sum())
    short = int((df["duration_sec"] < cfg.min_duration_sec).sum())
    long = int((df["duration_sec"] > cfg.max_duration_sec).sum())

    report["duration_checks"] = {
        "negative_duration": neg,
        "zero_duration": zero,
        "below_min_duration_sec": short,
        "above_max_duration_sec": long,
        "min_duration_sec": cfg.min_duration_sec,
        "max_duration_sec": cfg.max_duration_sec,
    }

    before = len(df)
    df = df[
        (df["duration_sec"] >= cfg.min_duration_sec) &
        (df["duration_sec"] <= cfg.max_duration_sec)
    ].copy()
    after = len(df)

    report["rows_after_duration_filter"] = int(after)
    report["notes"].append(
        f"Removed {before - after} rows outside duration bounds "
        f"[{cfg.min_duration_sec}s, {cfg.max_duration_sec}s]."
    )
    return df


def engineer_time_features(df: pd.DataFrame, start_col: str, report: Dict[str, Any]) -> pd.DataFrame:
    df["start_hour_ts"] = df[start_col].dt.floor("H")
    df["hour"] = df[start_col].dt.hour
    df["day_of_week"] = df[start_col].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    report["feature_engineering"] = {
        "created_features": ["start_hour_ts", "hour", "day_of_week", "is_weekend", "duration_sec"],
        "hour_range": [int(df["hour"].min()), int(df["hour"].max())],
        "date_range": [str(df[start_col].min()), str(df[start_col].max())],
    }
    return df


def privacy_minimise(df: pd.DataFrame, start_col: str, end_col: str, cfg: Config, report: Dict[str, Any]) -> pd.DataFrame:
    if not cfg.privacy_minimise:
        report["privacy_minimisation"] = {"enabled": False}
        return df

    keep = [
        start_col, end_col, "duration_sec", "start_hour_ts", "hour", "day_of_week", "is_weekend"
    ]

    keep_existing = [c for c in keep if c in df.columns]
    dropped = [c for c in df.columns if c not in keep_existing]

    report["privacy_minimisation"] = {
        "enabled": True,
        "kept_columns": keep_existing,
        "dropped_column_count": int(len(dropped)),
        "note": (
            "Privacy-by-design: removed non-essential columns from trip-level export to reduce "
            "re-identification risk; analysis focuses on aggregated temporal demand."
        )
    }

    return df[keep_existing].copy()


def make_hourly_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    hourly = (
        df.groupby("start_hour_ts")
          .size()
          .reset_index(name="trips")
          .sort_values("start_hour_ts")
          .reset_index(drop=True)
    )
    hourly["hour"] = hourly["start_hour_ts"].dt.hour
    hourly["day_of_week"] = hourly["start_hour_ts"].dt.dayofweek
    hourly["is_weekend"] = (hourly["day_of_week"] >= 5).astype(int)
    return hourly


def save_outputs(df_clean: pd.DataFrame, hourly: pd.DataFrame, report: Dict[str, Any], cfg: Config) -> None:
    os.makedirs(cfg.out_dir, exist_ok=True)

    df_clean.to_csv(os.path.join(cfg.out_dir, "clean_trips_minimal.csv"), index=False)
    hourly.to_csv(os.path.join(cfg.out_dir, "hourly_trips.csv"), index=False)

    with open(os.path.join(cfg.out_dir, "data_quality_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Saved: {cfg.out_dir}/clean_trips_minimal.csv")
    print(f"Saved: {cfg.out_dir}/hourly_trips.csv")
    print(f"Saved: {cfg.out_dir}/data_quality_report.json")


def export_task2_charts(hourly: pd.DataFrame, cfg: Config) -> None:
    os.makedirs(cfg.out_dir, exist_ok=True)

    by_hour = hourly.groupby("hour")["trips"].mean().reindex(range(24))
    plt.figure(figsize=(8, 4))
    plt.plot(by_hour.index, by_hour.values, marker="o")
    plt.xlabel("Hour of day")
    plt.ylabel("Mean trips per hour")
    plt.title("Mean bicycle demand by hour of day")
    plt.xticks(range(24))
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.out_dir, "fig_mean_trips_by_hour.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(10, 4))
    plt.plot(hourly["start_hour_ts"], hourly["trips"])
    plt.xlabel("Start hour timestamp")
    plt.ylabel("Trips per hour")
    plt.title("Trips per hour over time (Form 412 extract)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.out_dir, "fig_trips_over_time.png"), dpi=200)
    plt.close()

    print(f"Saved charts to: {cfg.out_dir}/fig_*.png")


def main():
    cfg = Config()
    report = init_report()

    df = load_data(cfg, report)
    start_col, end_col = detect_start_end_columns(df)

    df = parse_timestamps(df, start_col, end_col, report)
    df = remove_duplicates(df, start_col, end_col, report)
    df = compute_and_filter_duration(df, start_col, end_col, cfg, report)
    df = engineer_time_features(df, start_col, report)

    df_min = privacy_minimise(df, start_col, end_col, cfg, report)

    hourly = make_hourly_aggregate(df)

    save_outputs(df_min, hourly, report, cfg)
    export_task2_charts(hourly, cfg)

    print("\n--- Task 2 Quick Summary ---")
    print("Rows raw:", report["rows_raw"])
    print("Rows after timestamp validity:", report["rows_after_dropna_time"])
    print("Rows after de-duplication:", report["rows_after_dedup"])
    print("Rows after duration filtering:", report["rows_after_duration_filter"])
    print("Unparseable start/end:", report["timestamp_parse"]["unparseable_start"], report["timestamp_parse"]["unparseable_end"])
    print("Duration issues:", report["duration_checks"])

if __name__ == "__main__":
    main()
