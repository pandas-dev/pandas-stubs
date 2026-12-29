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
from tests._typing import (
    np_ndarray_bool,
    np_ndarray_int64,
    np_ndarray_td,
)


@pytest.fixture
def left() -> "pd.Series[bool]":
    """Left operand"""
    lo = pd.Series([True, True, False])
    return check_series(
        assert_type(lo, "pd.Series[bool, DtypeObj]"), np.dtypes.BoolDType, np.bool_
    )


def test_mul_py_scalar(left: "pd.Series[bool]") -> None:
    """Test pd.Series[bool] * Python native scalars"""
    b, i, f, c = True, 1, 1.0, 1j
    s, d = datetime(2025, 10, 1), timedelta(seconds=1)

    check_series(
        assert_type(left * b, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left * i, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(left * f, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left * c, "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _04 = left * s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _05 = left * d  # type: ignore[type-var] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]

    check_series(
        assert_type(b * left, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(i * left, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(f * left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(c * left, "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _14 = s * left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _15 = d * left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]

    check_series(
        assert_type(left.mul(b), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left.mul(i), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(left.mul(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.mul(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.mul(s)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.mul(d)  # type: ignore[type-var] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check_series(
        assert_type(left.rmul(b), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left.rmul(i), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(left.rmul(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rmul(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.rmul(s)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.rmul(d)  # type: ignore[type-var] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]


def test_mul_py_sequence(left: "pd.Series[bool]") -> None:
    """Test pd.Series[bool] * Python native sequences"""
    b, i, f, c = [True, False, True], [2, 3, 5], [1.0, 2.0, 3.0], [1j, 1j, 4j]
    s = [datetime(2025, 10, d) for d in (1, 2, 3)]
    d = [timedelta(seconds=s + 1) for s in range(3)]

    check_series(
        assert_type(left * b, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left * i, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(left * f, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left * c, "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _04 = left * s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _05 = left * d  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]

    check_series(
        assert_type(b * left, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(i * left, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(f * left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(c * left, "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _14 = s * left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _15 = d * left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]

    check_series(
        assert_type(left.mul(b), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left.mul(i), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(left.mul(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.mul(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.mul(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.mul(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check_series(
        assert_type(left.rmul(b), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left.rmul(i), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(left.rmul(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rmul(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.rmul(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.rmul(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]


def test_mul_numpy_array(left: "pd.Series[bool]") -> None:
    """Test pd.Series[bool] * numpy arrays"""
    b = np.array([True, False, True], np.bool_)
    i = np.array([2, 3, 5], np.int64)
    f = np.array([1.0, 2.0, 3.0], np.float64)
    c = np.array([1.1j, 2.2j, 4.1j], np.complex128)
    s = np.array([np.datetime64(f"2025-10-{d:02d}") for d in (1, 2, 3)], np.datetime64)
    d = np.array([np.timedelta64(s + 1, "s") for s in range(3)], np.timedelta64)

    check_series(
        assert_type(left * b, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left * i, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(left * f, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left * c, "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        assert_type(left * s, Never)
        assert_type(left * d, Never)

    # `numpy` typing gives the corresponding `ndarray`s in the static type
    # checking, where our `__rmul__` cannot override. At runtime, they return
    # `Series` with the correct element type.
    check_series(assert_type(b * left, np_ndarray_bool), np.dtypes.BoolDType, np.bool_)
    check_series(
        assert_type(i * left, np_ndarray_int64), np.dtypes.Int64DType, np.integer
    )
    check_series(
        assert_type(f * left, "npt.NDArray[np.float64]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(c * left, "npt.NDArray[np.complex128]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        assert_type(s * left, Any)
        assert_type(d * left, np_ndarray_td)

    check_series(
        assert_type(left.mul(b), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left.mul(i), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(left.mul(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.mul(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.mul(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.mul(d)  # type: ignore[type-var] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check_series(
        assert_type(left.rmul(b), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left.rmul(i), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(left.rmul(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rmul(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.rmul(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.rmul(d)  # type: ignore[type-var] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]


def test_mul_pd_index(left: "pd.Series[bool]") -> None:
    """Test pd.Series[bool] * pandas Indexes"""
    b = pd.Index([True, False, True])
    i = pd.Index([2, 3, 5])
    f = pd.Index([1.0, 2.0, 3.0])
    c = pd.Index([1.1j, 2.2j, 4.1j])
    s = pd.Index([datetime(2025, 10, d) for d in (1, 2, 3)])
    d = pd.Index([timedelta(seconds=s + 1) for s in range(3)])

    check_series(
        assert_type(left * b, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left * i, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(left * f, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left * c, "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _04 = left * s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _05 = left * d  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]

    check_series(
        assert_type(b * left, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(i * left, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(f * left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(c * left, "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _14 = s * left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _15 = d * left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]

    check_series(
        assert_type(left.mul(b), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left.mul(i), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(left.mul(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.mul(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.mul(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.mul(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check_series(
        assert_type(left.rmul(b), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left.rmul(i), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(left.rmul(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rmul(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.rmul(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.rmul(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]


def test_mul_pd_series(left: "pd.Series[bool]") -> None:
    """Test pd.Series[bool] * pandas Series"""
    b = pd.Series([True, False, True])
    i = pd.Series([2, 3, 5])
    f = pd.Series([1.0, 2.0, 3.0])
    c = pd.Series([1.1j, 2.2j, 4.1j])
    s = pd.Series([datetime(2025, 10, d) for d in (1, 2, 3)])
    d = pd.Series([timedelta(seconds=s + 1) for s in range(3)])

    check_series(
        assert_type(left * b, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left * i, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(left * f, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left * c, "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _04 = left * s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _05 = left * d  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]

    check_series(
        assert_type(b * left, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(i * left, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(f * left, "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(c * left, "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _14 = s * left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _15 = d * left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]

    check_series(
        assert_type(left.mul(b), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left.mul(i), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(left.mul(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.mul(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.mul(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.mul(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check_series(
        assert_type(left.rmul(b), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left.rmul(i), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(left.rmul(f), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(left.rmul(c), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        np.complexfloating,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left.rmul(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left.rmul(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
