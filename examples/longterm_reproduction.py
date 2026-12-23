#!/usr/bin/env python3
"""Reproduce the FLAIR column of the README's long-term forecasting table.

Requirements:
    pip install flaircast pandas

Usage:
    python examples/longterm_reproduction.py --data-dir /path/to/data --download
    python examples/longterm_reproduction.py --data-dir /path/to/data --datasets ETTh1 ETTh2
    python examples/longterm_reproduction.py --data-dir /path/to/data --max-windows 0 --max-vars 0

Data (not shipped with this repository; ``--download`` fetches both sources):
    * ETTh1, ETTh2, ETTm1, ETTm2: the CSV files of
      https://github.com/zhouhaoyi/ETDataset (``ETT-small/``), all 7 variables.
    * Weather, ECL, Traffic, Exchange: the ``df_y.csv`` files of the long-horizon
      archive distributed with N-HiTS / ``datasetsforecast``
      (https://nhits-experiments.s3.amazonaws.com/datasets.zip).

    Layout under ``--data-dir``::

        ETTh1.csv  ETTh2.csv  ETTm1.csv  ETTm2.csv
        weather/M/df_y.csv  ECL/M/df_y.csv  traffic/M/df_y.csv  Exchange/M/df_y.csv

Protocol:
    * Horizons 96, 192, 336 and 720.  Each variable is forecast on its own.
    * Each variable is standardised with the mean and standard deviation of its
      training split; MSE and MAE are computed on the standardised values.
    * Splits follow the usual long-term forecasting loaders: 12/4/4 months for
      ETT, 70% / 10% / 20% for the others.  Test windows start in the test split.
    * FLAIR has no look-back parameter: each forecast uses the whole series
      before the window start.
    * The point forecast is the median of ``--n-samples`` sample paths.
    * To keep the run short, about 200 evenly spaced window starts are evaluated
      per horizon (``--max-windows``), and datasets with more than 100 variables
      (ECL, Traffic) are evaluated on 50 evenly spaced variables (``--max-vars``).
      Passing 0 to either option evaluates every window / every variable, which
      is what the published numbers of the deep-learning baselines use.  With
      flaircast 0.7.0, every window on ETTh1, ETTh2 and Exchange gives the same
      four-horizon averages to three decimals as the default 200.

Expected results (flaircast v0.8.0, default options), average MSE over the
four horizons:
    ETTh1 0.466   ETTh2 0.394   ETTm1 0.438   ETTm2 0.306
    Weather 0.239   ECL 0.198   Traffic 0.449   Exchange 0.500

Output:
    ``<out-dir>/longterm_flair.csv`` with one row per dataset and horizon, and a
    printed table of the per-dataset average over the four horizons.
"""

from __future__ import annotations

import argparse
import io
import os
import time
import urllib.request
import zipfile
import zlib
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

import flaircast
from flaircast import forecast

HORIZONS = [96, 192, 336, 720]

ETT_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{name}.csv"
ARCHIVE_URL = "https://nhits-experiments.s3.amazonaws.com/datasets.zip"

# name -> (frequency, source, split).  ``split`` is (train_end, test_start, end)
# in observations, or None for 70% / 10% / 20%.
DATASETS: dict[str, tuple[str, str, tuple[int, int, int] | None]] = {
    "ETTh1": ("H", "ETTh1.csv", (8640, 11520, 14400)),
    "ETTh2": ("H", "ETTh2.csv", (8640, 11520, 14400)),
    "ETTm1": ("15T", "ETTm1.csv", (34560, 46080, 57600)),
    "ETTm2": ("15T", "ETTm2.csv", (34560, 46080, 57600)),
    "Weather": ("10T", "weather/M/df_y.csv", None),
    "ECL": ("H", "ECL/M/df_y.csv", None),
    "Traffic": ("H", "traffic/M/df_y.csv", None),
    "Exchange": ("D", "Exchange/M/df_y.csv", None),
}


def download(data_dir: Path) -> None:
    """Fetch the ETT CSV files and the long-horizon archive into ``data_dir``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in ("ETTh1", "ETTh2", "ETTm1", "ETTm2"):
        target = data_dir / f"{name}.csv"
        if not target.exists():
            print(f"  downloading {name}.csv")
            urllib.request.urlretrieve(ETT_URL.format(name=name), target)
    wanted = [src for _, src, _ in DATASETS.values() if src.endswith("df_y.csv")]
    if all((data_dir / src).exists() for src in wanted):
        return
    print("  downloading the long-horizon archive (about 300 MB)")
    with urllib.request.urlopen(ARCHIVE_URL) as resp:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))
    for src in wanted:
        member = next(m for m in archive.namelist() if m.endswith(src))
        target = data_dir / src
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(member))


def load(name: str, data_dir: Path) -> tuple[np.ndarray, int, int, int]:
    """Return ``(data[n_vars, T], train_end, test_start, end)`` for one dataset."""
    _, src, split = DATASETS[name]
    path = data_dir / src
    if src.endswith("df_y.csv"):
        df = pd.read_csv(path, dtype={"unique_id": str})
        df = df.sort_values(["unique_id", "ds"], kind="stable")
        series = [g["y"].to_numpy(dtype=float) for _, g in df.groupby("unique_id", sort=True)]
        length = min(len(s) for s in series)
        data = np.array([s[:length] for s in series])
    else:
        df = pd.read_csv(path)
        data = df[[c for c in df.columns if c != "date"]].to_numpy(dtype=float).T
    total = data.shape[1]
    if split is None:
        return data, int(total * 0.7), total - int(total * 0.2), total
    train_end, test_start, end = split
    return data, train_end, test_start, min(end, total)


_SERIES: np.ndarray
_FREQ: str
_N_SAMPLES: int


def _init(series: np.ndarray, freq: str, n_samples: int) -> None:
    global _SERIES, _FREQ, _N_SAMPLES
    _SERIES, _FREQ, _N_SAMPLES = series, freq, n_samples


def _score(task: tuple[str, int, int, list[int]]) -> tuple[float, float]:
    """MSE and MAE of one variable at one horizon, averaged over its windows."""
    name, var, horizon, starts = task
    y = _SERIES[var]
    mse, mae = [], []
    for start in starts:
        seed = zlib.crc32(f"{name}|{var}|{horizon}|{start}".encode())
        samples = forecast(y[:start], horizon, _FREQ, n_samples=_N_SAMPLES, seed=seed)
        err = np.median(samples, axis=0) - y[start : start + horizon]
        mse.append(float(np.mean(err**2)))
        mae.append(float(np.mean(np.abs(err))))
    return float(np.mean(mse)), float(np.mean(mae))


def evaluate(
    name: str, data_dir: Path, n_samples: int, jobs: int, max_windows: int, max_vars: int
) -> list[dict]:
    freq = DATASETS[name][0]
    data, train_end, test_start, end = load(name, data_dir)
    train = data[:, :train_end]
    std = train.std(axis=1, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    series = (data[:, :end] - train.mean(axis=1, keepdims=True)) / std

    n_vars = series.shape[0]
    if max_vars > 0 and n_vars > 100:
        variables = np.linspace(0, n_vars - 1, max_vars, dtype=int).tolist()
    else:
        variables = list(range(n_vars))

    rows = []
    with Pool(jobs, initializer=_init, initargs=(series, freq, n_samples)) as pool:
        for horizon in HORIZONS:
            t0 = time.perf_counter()
            n_windows = end - test_start - horizon + 1
            if n_windows <= 0:
                continue
            subsample = max_windows > 0 and n_windows > 500
            stride = max(1, n_windows // max_windows) if subsample else 1
            starts = list(range(test_start, test_start + n_windows, stride))
            scores = pool.map(_score, [(name, v, horizon, starts) for v in variables])
            row = {
                "dataset": name,
                "horizon": horizon,
                "mse": float(np.mean([s[0] for s in scores])),
                "mae": float(np.mean([s[1] for s in scores])),
                "n_vars": len(variables),
                "n_windows": len(starts),
                "seconds": round(time.perf_counter() - t0, 1),
            }
            rows.append(row)
            print(
                f"  {name:9s} H={horizon:3d}  MSE={row['mse']:.4f}  MAE={row['mae']:.4f}  "
                f"({row['n_vars']} vars x {row['n_windows']} windows, {row['seconds']}s)",
                flush=True,
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="fetch the data first")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--n-samples", type=int, default=200)
    parser.add_argument(
        "--max-windows",
        type=int,
        default=200,
        help="window starts per horizon when a test split has more than 500 (0: all)",
    )
    parser.add_argument(
        "--max-vars",
        type=int,
        default=50,
        help="variables per dataset when it has more than 100 (0: all)",
    )
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    args = parser.parse_args()

    if args.download:
        download(args.data_dir)
    print(f"flaircast {flaircast.__version__}, n_samples={args.n_samples}, jobs={args.jobs}")

    rows: list[dict] = []
    for name in args.datasets:
        rows.extend(
            evaluate(
                name, args.data_dir, args.n_samples, args.jobs, args.max_windows, args.max_vars
            )
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "longterm_flair.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)

    print("\nAverage over the four horizons:")
    for name, g in df.groupby("dataset", sort=False):
        print(f"  {name:9s} MSE={g['mse'].mean():.3f}  MAE={g['mae'].mean():.3f}")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
