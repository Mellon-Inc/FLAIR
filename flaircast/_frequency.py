"""Calendar periods of a pandas-style frequency string.

There is no table of periods.  A cycle of the clock or the calendar is a
candidate if one turn of it spans at least four observations, and the two
shortest such cycles are taken (`_get_periods`).

`_resolve_freq`, `_get_period`, `_get_periods` are private helpers used
by `_forecast` and the test suite.
"""

from __future__ import annotations

import re

_DAY = 86400
_YEAR = 365 * _DAY
# Cycles of the clock and the calendar, in seconds: minute, hour, day, week, year.
_CYCLES = (60, 3600, _DAY, 7 * _DAY, _YEAR)
# Seconds between observations for one unit of each frequency letter.  Other
# units, such as business days, are not evenly spaced and get no calendar period.
_UNITS = {
    "S": 1,
    "T": 60,
    "H": 3600,
    "D": _DAY,
    "W": 7 * _DAY,
    "M": _YEAR // 12,
    "Q": _YEAR // 4,
    "A": _YEAR,
    "Y": _YEAR,
}
# Fewest observations per turn for a cycle to have a shape worth folding by.
_MIN_STEPS = 4


def _resolve_freq(freq: str) -> str:
    """Normalize a pandas-style frequency string to a count and a unit letter.

    Handles three classes of aliases of the same frequency:

    1. Modern ``MIN`` suffix → legacy ``T`` (e.g. ``30min`` → ``30T``).
    2. pandas 2.2+ end-of-period (``ME``, ``QE``, ``YE``) and
       start-of-period (``MS``, ``QS``, ``YS``, ``AS``, ``BMS`` etc.)
       aliases → their legacy single-letter equivalents.
    3. Offset anchors (``W-SUN``, ``Q-DEC``, ``QE-DEC``) → base letter.
    """
    f = freq.upper().replace("MIN", "T")
    # 1. Strip offset anchors first: "QE-DEC" → "QE", "W-SUN" → "W".
    if "-" in f:
        f = f.split("-")[0]
    # 2. Strip pandas 2.2+ end/start-of-period suffixes:
    #    "ME" → "M", "QE" → "Q", "MS" → "M", etc.
    for suffix, base in (
        ("ME", "M"),
        ("QE", "Q"),
        ("YE", "Y"),
        ("MS", "M"),
        ("QS", "Q"),
        ("YS", "Y"),
        ("AS", "A"),
    ):
        if f == suffix:
            return base
        if len(f) > len(suffix) and f.endswith(suffix):
            f = f[: -len(suffix)] + base
            break
    return f


def _get_periods(freq: str) -> list[int]:
    """Calendar periods of a frequency, in observations, shortest first.

    The two shortest of the minute, hour, day, week and year that span at
    least ``_MIN_STEPS`` observations: ``H`` gives ``[24, 168]``, ``2H``
    ``[12, 84]``, ``M`` ``[12]`` and ``A`` nothing.  A cycle that is not a
    whole number of observations is rounded (52 weeks in a year).  Returns
    an empty list for a unit that is not in ``_UNITS``.
    """
    match = re.fullmatch(r"(\d*)([A-Z]+)", _resolve_freq(freq))
    if match is None:
        return []
    count, unit = int(match[1] or 1), match[2]
    if unit not in _UNITS and unit[-1] in "MQAY":
        unit = unit[-1]  # business and custom month ends: BM, CBM, BQ, BA
    step = count * _UNITS.get(unit, 0)
    if step == 0:
        return []
    return [round(c / step) for c in _CYCLES if c >= _MIN_STEPS * step][:2]


def _get_period(freq: str) -> int:
    """The shortest calendar period of a frequency, ``1`` if there is none."""
    return next(iter(_get_periods(freq)), 1)
