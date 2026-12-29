from typing import Any  # noqa: F401
from typing import assert_type

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import DtypeObj  # noqa: F401

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check_series,
)


def test_cumul_any_float() -> None:
    series = pd.DataFrame({"A": [1.0, float("nan"), 2.0]})["A"]
    check_series(
        assert_type(series.cumprod(), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )


def test_cumul_bool() -> None:
    series = pd.Series([True, False, True])
    check_series(
        assert_type(series.cumprod(), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_cumul_int() -> None:
    series = pd.Series([3, 1, 2])
    check_series(
        assert_type(series.cumprod(), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_cumul_float() -> None:
    series = pd.Series([3.0, float("nan"), 2.0])
    check_series(
        assert_type(series.cumprod(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )


def test_cumul_complex() -> None:
    series = pd.Series([3j, 3 + 4j, 2j])
    check_series(
        assert_type(series.cumprod(), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )


def test_cumul_str() -> None:
    series = pd.Series(["1", "a", "pd"])
    if TYPE_CHECKING_INVALID_USAGE:
        series.cumprod()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_cumul_ts() -> None:
    series = pd.Series(pd.to_datetime(["2025-09-18", "2025-09-18", "2025-09-18"]))
    check_series(
        assert_type(series, "pd.Series[pd.Timestamp, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        series.cumprod()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_cumul_td() -> None:
    series = pd.Series(pd.to_timedelta(["1 days", "2 days", "3 days"]))
    check_series(
        assert_type(series, "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        series.cumprod()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
