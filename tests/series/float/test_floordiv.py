from datetime import (
    datetime,
    timedelta,
)
from typing import (
    Any,
    Never,
    assert_type,
)

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import DtypeObj  # noqa: F401
import pytest

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check_series,
)
from tests._typing import np_ndarray_int64


@pytest.fixture
def left() -> "pd.Series[float]":
    """Left operand"""
    lo = pd.Series([1.2, 2.4, 3.6])
    return check_series(
        assert_type(lo, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )


def test_floordiv_py_scalar(left: "pd.Series[float]") -> None:
    """Test pd.Series[float] // Python native scalars"""
    b, i, f, c = True, 1, 1.0, 1j
    s, d = datetime(2025, 9, 27), timedelta(seconds=1)

    check_series(
        assert_type(left // b, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left // i, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left // f, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _03 = left // c  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _04 = left // s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _05 = left // d  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]

    check_series(
        assert_type(b // left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(i // left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(f // left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _13 = c // left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _14 = s // left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
    check_series(
        assert_type(d // left, "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )

    check_series(
        assert_type(left.floordiv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.floordiv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.floordiv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.floordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        left.floordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        left.floordiv(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

    check_series(
        assert_type(left.rfloordiv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rfloordiv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rfloordiv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.rfloordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        left.rfloordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
    check_series(
        assert_type(left.rfloordiv(d), "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )


def test_floordiv_py_sequence(left: "pd.Series[float]") -> None:
    """Test pd.Series[float] // Python native sequences"""
    b, i, f, c = [True, False, True], [2, 3, 5], [1.0, 2.0, 3.0], [1j, 1j, 4j]
    s = [datetime(2025, 10, 27 + d) for d in range(3)]
    d = [timedelta(seconds=s) for s in range(3)]

    check_series(
        assert_type(left // b, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left // i, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left // f, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _03 = left // c  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _04 = left // s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _05 = left // d  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]

    check_series(
        assert_type(b // left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(i // left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(f // left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _13 = c // left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _14 = s // left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
    # check(assert_type(d // left, pd.Series), pd.Series, timedelta) TODO: uncomment after pandas-dev/pandas#63007

    check_series(
        assert_type(left.floordiv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.floordiv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.floordiv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.floordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        left.floordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        left.floordiv(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

    check_series(
        assert_type(left.rfloordiv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rfloordiv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rfloordiv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.rfloordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        left.rfloordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
    check_series(
        assert_type(left.rfloordiv(d), "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )


def test_floordiv_numpy_array(left: "pd.Series[float]") -> None:
    """Test pd.Series[float] // numpy arrays"""
    b = np.array([True, False, True], np.bool_)
    i = np.array([2, 3, 5], np.int64)
    f = np.array([1.0, 2.0, 3.0], np.float64)
    c = np.array([1.1j, 2.2j, 4.1j], np.complex128)
    s = np.array(
        [np.datetime64(f"2025-10-{d:02d}") for d in (23, 24, 25)], np.datetime64
    )
    d = np.array([np.timedelta64(s + 1, "s") for s in range(3)], np.timedelta64)

    check_series(
        assert_type(left // b, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left // i, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left // f, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        assert_type(left // c, Never)
        assert_type(left // s, Never)
        assert_type(left // d, Never)

    # TODO: numpy/numpy#33367 (numpy 2.6) lets `ndarray` defer to our `__rfloordiv__`.
    # Until then, numpy's typing gives `ndarray`s here; at runtime these are errors
    # or pd.Series.
    check_series(b // left, np.dtypes.Float64DType, np.floating)
    check_series(i // left, np.dtypes.Float64DType, np.floating)
    check_series(f // left, np.dtypes.Float64DType, np.floating)
    if TYPE_CHECKING_INVALID_USAGE:
        assert_type(c // left, Any)
        assert_type(s // left, Any)
    check_series(
        assert_type(d // left, np_ndarray_int64),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )
    check_series(
        assert_type(left.__rfloordiv__(d), "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )

    check_series(
        assert_type(left.floordiv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.floordiv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.floordiv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.floordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.floordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.floordiv(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check_series(
        assert_type(left.rfloordiv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rfloordiv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rfloordiv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.rfloordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.rfloordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check_series(
        assert_type(left.rfloordiv(d), "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )


def test_floordiv_pd_index(left: "pd.Series[float]") -> None:
    """Test pd.Series[float] // pandas Indexes"""
    b = pd.Index([True, False, True])
    i = pd.Index([2, 3, 5])
    f = pd.Index([1.0, 2.0, 3.0])
    c = pd.Index([1.1j, 2.2j, 4.1j])
    s = pd.Index([datetime(2025, 10, d) for d in (27, 28, 29)])
    d = pd.Index([timedelta(seconds=s + 1) for s in range(3)])

    check_series(
        assert_type(left // b, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left // i, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left // f, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _03 = left // c  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _04 = left // s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _05 = left // d  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]

    check_series(
        assert_type(b // left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(i // left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(f // left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _13 = c // left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _14 = s // left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
    check_series(
        assert_type(d // left, "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )

    check_series(
        assert_type(left.floordiv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.floordiv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.floordiv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.floordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        left.floordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        left.floordiv(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

    check_series(
        assert_type(left.rfloordiv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rfloordiv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rfloordiv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.rfloordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        left.rfloordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
    check_series(
        assert_type(left.rfloordiv(d), "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )


def test_floordiv_pd_series(left: "pd.Series[float]") -> None:
    """Test pd.Series[float] // pandas Series"""
    b = pd.Series([True, False, True])
    i = pd.Series([2, 3, 5])
    f = pd.Series([1.0, 2.0, 3.0])
    c = pd.Series([1.1j, 2.2j, 4.1j])
    s = pd.Series([datetime(2025, 10, d) for d in (27, 28, 29)])
    d = pd.Series([timedelta(seconds=s + 1) for s in range(3)])

    check_series(
        assert_type(left // b, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left // i, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left // f, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _03 = left // c  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _04 = left // s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _05 = left // d  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]

    check_series(
        assert_type(b // left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(i // left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(f // left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _13 = c // left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _14 = s // left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
    check_series(
        assert_type(d // left, "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )

    check_series(
        assert_type(left.floordiv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.floordiv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.floordiv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.floordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        left.floordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        left.floordiv(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

    check_series(
        assert_type(left.rfloordiv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rfloordiv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rfloordiv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.rfloordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        left.rfloordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
    check_series(
        assert_type(left.rfloordiv(d), "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )
