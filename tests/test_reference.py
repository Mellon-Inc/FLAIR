"""The pipeline on stacks against snapshots of the former one-series implementation.

See ``golden/generate_reference.py``.  ``forecast`` is a call of
``forecast_many``, so comparing the two says nothing about the arithmetic;
these snapshots are the independent check.
"""

from pathlib import Path

import numpy as np
import pytest

from flaircast import forecast, forecast_many

FILES = sorted((Path(__file__).parent / "golden" / "reference").glob("*.npz"))


def _load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _assert_close(out, ref):
    scale = max(float(np.abs(ref).max()), 1.0)
    np.testing.assert_allclose(out / scale, ref / scale, rtol=0, atol=1e-7)


def test_snapshots_exist():
    assert len(FILES) == 13


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_matches_reference(path):
    d = _load(path)
    out = forecast(
        d["y"],
        int(d["horizon"]),
        str(d["freq"]),
        n_samples=len(d["samples"]),
        seed=42,
        X_hist=d.get("X_hist"),
        X_future=d.get("X_future"),
    )
    _assert_close(out, d["samples"])


def test_matches_reference_in_one_call():
    # Same frequency and horizon: series with and without a rare branch together.
    data = [d for d in map(_load, FILES) if str(d["freq"]) == "M" and int(d["horizon"]) == 12]
    assert len(data) >= 4
    outs = forecast_many(
        [d["y"] for d in data],
        12,
        "M",
        n_samples=20,
        seeds=42,
        X_hist=[d.get("X_hist") for d in data],
        X_future=[d.get("X_future") for d in data],
    )
    for out, d in zip(outs, data):
        _assert_close(out, d["samples"])
