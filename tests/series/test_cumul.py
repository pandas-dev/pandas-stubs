from typing import assert_type

import numpy as np
import pandas as pd

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
)


def test_cumul_any_float() -> None:
    series = pd.DataFrame({"A": [1.0, float("nan"), 2.0]})["A"]
    check(assert_type(series.cumprod(), pd.Series), pd.Series, np.floating)
    check(assert_type(series.cumsum(), pd.Series), pd.Series, np.floating)


def test_cumul_bool() -> None:
    series = pd.Series([True, False, True])
    check(assert_type(series.cumprod(), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(series.cumsum(), "pd.Series[int]"), pd.Series, np.integer)
    check(
        assert_type(series.cumsum(skipna=False), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )


def test_cumul_int() -> None:
    series = pd.Series([3, 1, 2])
    check(assert_type(series.cumprod(), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(series.cumsum(), "pd.Series[int]"), pd.Series, np.integer)


def test_cumul_float() -> None:
    series = pd.Series([3.0, float("nan"), 2.0])
    check(assert_type(series.cumprod(), "pd.Series[float]"), pd.Series, np.floating)
    check(assert_type(series.cumsum(), "pd.Series[float]"), pd.Series, np.floating)


def test_cumul_complex() -> None:
    series = pd.Series([3j, 3 + 4j, 2j])
    check(
        assert_type(series.cumprod(), "pd.Series[complex]"),
        pd.Series,
        np.complexfloating,
    )
    check(
        assert_type(series.cumsum(), "pd.Series[complex]"),
        pd.Series,
        np.complexfloating,
    )


def test_cumul_str() -> None:
    series = pd.Series(["1", "a", "pd"])
    check(assert_type(series.cumsum(), "pd.Series[str]"), pd.Series, str)

    if TYPE_CHECKING_INVALID_USAGE:
        series.cumprod()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType] # pyrefly: ignore[no-matching-overload]


def test_cumul_ts() -> None:
    series = pd.Series(pd.to_datetime(["2025-09-18", "2025-09-18", "2025-09-18"]))
    check(assert_type(series, "pd.Series[pd.Timestamp]"), pd.Series, pd.Timestamp)

    if TYPE_CHECKING_INVALID_USAGE:
        series.cumprod()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType] # pyrefly: ignore[no-matching-overload]
        series.cumsum()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType] # pyrefly: ignore[no-matching-overload]


def test_cumul_td() -> None:
    series = pd.Series(pd.to_timedelta(["1 days", "2 days", "3 days"]))
    check(assert_type(series, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)
    check(
        assert_type(series.cumsum(), "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta
    )

    if TYPE_CHECKING_INVALID_USAGE:
        series.cumprod()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType] # pyrefly: ignore[no-matching-overload]
