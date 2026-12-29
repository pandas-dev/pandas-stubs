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
from numpy import typing as npt  # noqa: F401
import pandas as pd
from pandas.api.typing.aliases import DtypeObj  # noqa: F401
import pytest

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check_series,
)


@pytest.fixture
def left() -> "pd.Series[float]":
    """Left operand"""
    lo = pd.Series([1.0, 2.0, 3.0])
    return check_series(
        assert_type(lo, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )


def test_truediv_py_scalar(left: "pd.Series[float]") -> None:
    """Test pd.Series[float] / Python native scalars"""
    b, i, f, c = True, 1, 1.0, 1j
    s, d = datetime(2025, 9, 27), timedelta(seconds=1)

    check_series(
        assert_type(left / b, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left / i, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left / f, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left / c, "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _04 = left / s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _05 = left / d  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]

    check_series(
        assert_type(b / left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(i / left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(f / left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(c / left, "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _14 = s / left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check_series(
        assert_type(d / left, "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )

    check_series(
        assert_type(left.truediv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.truediv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.truediv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.truediv(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.truediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.truediv(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check_series(
        assert_type(left.div(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.div(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.div(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.div(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.div(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.div(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check_series(
        assert_type(left.rtruediv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rtruediv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rtruediv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rtruediv(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.rtruediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check_series(
        assert_type(left.rtruediv(d), "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )

    check_series(
        assert_type(left.rdiv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rdiv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rdiv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rdiv(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.rdiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check_series(
        assert_type(left.rdiv(d), "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )


def test_truediv_py_sequence(left: "pd.Series[float]") -> None:
    """Test pd.Series[float] / Python native sequences"""
    b, i, f, c = [True, False, True], [2, 3, 5], [1.0, 2.0, 3.0], [1j, 1j, 4j]
    s = [datetime(2025, 10, 27 + d) for d in range(3)]
    d = [timedelta(seconds=s) for s in range(3)]

    check_series(
        assert_type(left / b, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left / i, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left / f, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left / c, "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _04 = left / s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _05 = left / d  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]

    check_series(
        assert_type(b / left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(i / left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(f / left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(c / left, "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _14 = s / left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check_series(
        assert_type(d / left, "pd.Series[Any, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        timedelta,
    )  # dtype object

    check_series(
        assert_type(left.truediv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.truediv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.truediv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.truediv(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.truediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.truediv(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check_series(
        assert_type(left.div(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.div(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.div(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.div(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.div(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.div(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check_series(
        assert_type(left.rtruediv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rtruediv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rtruediv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rtruediv(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.rtruediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check_series(
        assert_type(left.rtruediv(d), "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )

    check_series(
        assert_type(left.rdiv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rdiv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rdiv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rdiv(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.rdiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check_series(
        assert_type(left.rdiv(d), "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )


def test_truediv_numpy_array(left: "pd.Series[float]") -> None:
    """Test pd.Series[float] / numpy arrays"""
    b = np.array([True, False, True], np.bool_)
    i = np.array([2, 3, 5], np.int64)
    f = np.array([1.0, 2.0, 3.0], np.float64)
    c = np.array([1.1j, 2.2j, 4.1j], np.complex128)
    s = np.array(
        [np.datetime64(f"2025-10-{d:02d}") for d in (28, 29, 30)], np.datetime64
    )
    d = np.array([np.timedelta64(s + 1, "s") for s in range(3)], np.timedelta64)

    check_series(
        assert_type(left / b, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left / i, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left / f, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left / c, "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        assert_type(left / s, Never)
        assert_type(left / d, Never)

    # `numpy` typing gives the corresponding `ndarray`s in the static type
    # checking, where our `__rtruediv__` cannot override. At runtime, they return
    # `Series` with the correct element type.
    check_series(
        assert_type(b / left, "npt.NDArray[np.float64]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(i / left, "npt.NDArray[np.float64]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(f / left, "npt.NDArray[np.float64]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(c / left, "npt.NDArray[np.complex128]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        assert_type(s / left, Any)
    check_series(
        assert_type(d / left, "npt.NDArray[np.float64]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )

    check_series(
        assert_type(left.truediv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.truediv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.truediv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.truediv(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.truediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.truediv(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check_series(
        assert_type(left.div(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.div(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.div(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.div(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.div(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.div(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check_series(
        assert_type(left.rtruediv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rtruediv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rtruediv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rtruediv(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.rtruediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check_series(
        assert_type(left.rtruediv(d), "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )

    check_series(
        assert_type(left.rdiv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rdiv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rdiv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rdiv(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.rdiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check_series(
        assert_type(left.rdiv(d), "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )


def test_truediv_pd_scalar(left: "pd.Series[float]") -> None:
    """Test pd.Series[float] / pandas scalars"""
    s, d = pd.Timestamp(2025, 9, 24), pd.Timedelta(seconds=1)

    if TYPE_CHECKING_INVALID_USAGE:
        _00 = left / s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _01 = left / d  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]

    if TYPE_CHECKING_INVALID_USAGE:
        _10 = s / left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check_series(
        assert_type(d / left, "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        left.truediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.truediv(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    if TYPE_CHECKING_INVALID_USAGE:
        left.div(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.div(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    if TYPE_CHECKING_INVALID_USAGE:
        left.rtruediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check_series(
        assert_type(left.rtruediv(d), "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        left.rdiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check_series(
        assert_type(left.rdiv(d), "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )


def test_truediv_pd_index(left: "pd.Series[float]") -> None:
    """Test pd.Series[float] / pandas Indexes"""
    b = pd.Index([True, False, True])
    i = pd.Index([2, 3, 5])
    f = pd.Index([1.0, 2.0, 3.0])
    c = pd.Index([1.1j, 2.2j, 4.1j])
    s = pd.Index([datetime(2025, 10, d) for d in (28, 29, 30)])
    d = pd.Index([timedelta(seconds=s + 1) for s in range(3)])

    check_series(
        assert_type(left / b, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left / i, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left / f, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left / c, "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _04 = left / s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _05 = left / d  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]

    check_series(
        assert_type(b / left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(i / left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(f / left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(c / left, "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _14 = s / left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check_series(
        assert_type(d / left, "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )

    check_series(
        assert_type(left.truediv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.truediv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.truediv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.truediv(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.truediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.truediv(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check_series(
        assert_type(left.div(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.div(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.div(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.div(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.div(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.div(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check_series(
        assert_type(left.rtruediv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rtruediv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rtruediv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rtruediv(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.rtruediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check_series(
        assert_type(left.rtruediv(d), "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )

    check_series(
        assert_type(left.rdiv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rdiv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rdiv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rdiv(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.rdiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check_series(
        assert_type(left.rdiv(d), "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )


def test_truediv_pd_series(left: "pd.Series[float]") -> None:
    """Test pd.Series[float] / pandas Series"""
    b = pd.Series([True, False, True])
    i = pd.Series([2, 3, 5])
    f = pd.Series([1.0, 2.0, 3.0])
    c = pd.Series([1.1j, 2.2j, 4.1j])
    s = pd.Series([datetime(2025, 10, d) for d in (28, 29, 30)])
    d = pd.Series([timedelta(seconds=s + 1) for s in range(3)])

    check_series(
        assert_type(left / b, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left / i, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left / f, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left / c, "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _04 = left / s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _05 = left / d  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]

    check_series(
        assert_type(b / left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(i / left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(f / left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(c / left, "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _14 = s / left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check_series(
        assert_type(d / left, "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )

    check_series(
        assert_type(left.truediv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.truediv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.truediv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.truediv(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.truediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.truediv(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check_series(
        assert_type(left.div(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.div(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.div(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.div(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.div(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.div(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check_series(
        assert_type(left.rtruediv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rtruediv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rtruediv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rtruediv(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.rtruediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check_series(
        assert_type(left.rtruediv(d), "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )

    check_series(
        assert_type(left.rdiv(b), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rdiv(i), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rdiv(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rdiv(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.rdiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check_series(
        assert_type(left.rdiv(d), "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )
