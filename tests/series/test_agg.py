from typing import (
    Never,
    assert_type,
)

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import DtypeObj  # noqa: F401

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
    check_series,
    pytest_warns_complex_pandas4,
)


def test_agg_any_float() -> None:
    series = pd.DataFrame({"A": [1.0, float("nan"), 2.0]})["A"]
    # TODO: remove the ignore astral-sh/ty#4055
    check(
        assert_type(series.mean(), float),  # ty: ignore[type-assertion-failure]
        np.float64,
    )
    # TODO: remove the ignore astral-sh/ty#4055
    check(
        assert_type(series.median(), float),  # ty: ignore[type-assertion-failure]
        np.float64,
    )
    # TODO: remove the ignore astral-sh/ty#4055
    check(
        assert_type(series.std(), float),  # ty: ignore[type-assertion-failure]
        np.float64,
    )
    # TODO: remove the ignore astral-sh/ty#4055
    check(
        assert_type(series.var(), float),  # ty: ignore[type-assertion-failure]
        np.float64,
    )


def test_agg_bool() -> None:
    series = pd.Series([True, False, True])
    check(assert_type(series.mean(), float), np.float64)
    check(assert_type(series.median(), float), np.float64)
    check(assert_type(series.std(), float), np.float64)
    check(assert_type(series.var(), float), np.float64)


def test_agg_int() -> None:
    series = pd.Series([3, 1, 2])
    check(assert_type(series.mean(), float), np.float64)
    check(assert_type(series.median(), float), np.float64)
    check(assert_type(series.std(), float), np.float64)
    check(assert_type(series.var(), float), np.float64)


def test_agg_float() -> None:
    series = pd.Series([3.0, float("nan"), 2.0])
    check(assert_type(series.mean(), float), np.float64)
    check(assert_type(series.median(), float), np.float64)
    check(assert_type(series.std(), float), np.float64)
    check(assert_type(series.var(), float), np.float64)


def test_agg_complex() -> None:
    series = pd.Series([3j, 3 + 4j, 2j])
    check_series(
        assert_type(series, "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complex128,
    )

    check(assert_type(series.mean(), complex), np.complex128)
    with pytest_warns_complex_pandas4():
        check(assert_type(series.median(), complex), np.complex128)

    check(assert_type(series.std(), np.float64), np.float64)

    check(assert_type(series.var(), float), np.float64)


def test_agg_str() -> None:
    series = pd.Series(["1", "a", "pd"])
    if TYPE_CHECKING_INVALID_USAGE:
        series.mean()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        series.median()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        series.std()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        series.var()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_agg_ts() -> None:
    series = pd.Series(pd.to_datetime(["2025-09-18", "2025-09-18", "2025-09-18"]))
    check_series(
        assert_type(series, "pd.Series[pd.Timestamp, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )

    check(assert_type(series.mean(), pd.Timestamp), pd.Timestamp)
    check(assert_type(series.median(), pd.Timestamp), pd.Timestamp)
    check(assert_type(series.std(), pd.Timedelta), pd.Timedelta)

    if TYPE_CHECKING_INVALID_USAGE:

        def _0() -> None:  # pyright: ignore[reportUnusedFunction]
            assert_type(series.var(), Never)


def test_agg_td() -> None:
    series = pd.Series(pd.to_timedelta(["1 days", "2 days", "3 days"]))
    check_series(
        assert_type(series, "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )

    check(assert_type(series.mean(), pd.Timedelta), pd.Timedelta)
    check(assert_type(series.median(), pd.Timedelta), pd.Timedelta)
    check(assert_type(series.std(), pd.Timedelta), pd.Timedelta)

    if TYPE_CHECKING_INVALID_USAGE:

        def _0() -> None:  # pyright: ignore[reportUnusedFunction]
            assert_type(series.var(), Never)
