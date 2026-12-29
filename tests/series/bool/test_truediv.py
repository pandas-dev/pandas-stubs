from typing import (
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
def left() -> "pd.Series[bool]":
    """Left operand"""
    lo = pd.Series([True, False, True])
    return check_series(
        assert_type(lo, "pd.Series[bool, DtypeObj]"), np.dtypes.BoolDType, np.bool_
    )


def test_truediv_py_scalar(left: "pd.Series[bool]") -> None:
    """Test pd.Series[bool] / Python native scalars"""
    b, i, f, c = True, 1, 1.0, 1j

    if TYPE_CHECKING_INVALID_USAGE:
        # TODO: python/mypy#20061, facebook/pyrefly#5089
        _00 = left / b  # pyright: ignore[reportOperatorIssue,reportUnknownVariableType]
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
        # TODO: python/mypy#20061, facebook/pyrefly#5089
        _10 = b / left  # pyright: ignore[reportOperatorIssue,reportUnknownVariableType]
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
        # TODO: python/mypy#20061, facebook/pyrefly#5089
        left.truediv(b)  # pyright: ignore[reportArgumentType,reportCallIssue]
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
        # TODO: python/mypy#20061, facebook/pyrefly#5089
        left.div(b)  # pyright: ignore[reportArgumentType,reportCallIssue]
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
        # TODO: python/mypy#20061, facebook/pyrefly#5089
        left.rtruediv(b)  # pyright: ignore[reportArgumentType,reportCallIssue]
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
        # TODO: python/mypy#20061, facebook/pyrefly#5089
        left.rdiv(b)  # pyright: ignore[reportArgumentType,reportCallIssue]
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


def test_truediv_py_sequence(left: "pd.Series[bool]") -> None:
    """Test pd.Series[bool] / Python native sequences"""
    b, i, f, c = [True, False, True], [2, 3, 5], [1.0, 2.0, 3.0], [1j, 1j, 4j]

    if TYPE_CHECKING_INVALID_USAGE:
        # TODO: python/mypy#20061, facebook/pyrefly#5089
        _00 = left / b  # pyright: ignore[reportOperatorIssue,reportUnknownVariableType]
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
        # TODO: python/mypy#20061, facebook/pyrefly#5089
        _10 = b / left  # pyright: ignore[reportOperatorIssue,reportUnknownVariableType]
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


def test_truediv_numpy_array(left: "pd.Series[bool]") -> None:
    """Test pd.Series[bool] / numpy arrays"""
    b = np.array([True, False, True], np.bool_)
    i = np.array([2, 3, 5], np.int64)
    f = np.array([1.0, 2.0, 3.0], np.float64)
    c = np.array([1.1j, 2.2j, 4.1j], np.complex128)

    if TYPE_CHECKING_INVALID_USAGE:
        assert_type(left / b, Never)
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

    # `numpy` typing gives the corresponding `ndarray`s in the static type
    # checking, where our `__rtruediv__` cannot override. At runtime, they return
    # `Series` with the correct element type.
    if TYPE_CHECKING_INVALID_USAGE:
        assert_type(b / left, "npt.NDArray[np.float64]")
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
        left.truediv(b)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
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
        left.div(b)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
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
        left.rtruediv(b)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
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
        left.rdiv(b)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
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


def test_truediv_pd_index(left: "pd.Series[bool]") -> None:
    """Test pd.Series[bool] / pandas Indexes"""
    b = pd.Index([True, False, True])
    i = pd.Index([2, 3, 5])
    f = pd.Index([1.0, 2.0, 3.0])
    c = pd.Index([1.1j, 2.2j, 4.1j])

    if TYPE_CHECKING_INVALID_USAGE:
        _00 = left / b  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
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
        _10 = b / left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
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
        left.truediv(b)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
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
        left.div(b)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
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
        left.rtruediv(b)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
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
        left.rdiv(b)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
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


def test_truediv_pd_series(left: "pd.Series[bool]") -> None:
    """Test pd.Series[bool] / pandas Series"""
    b = pd.Series([True, False, True])
    i = pd.Series([2, 3, 5])
    f = pd.Series([1.0, 2.0, 3.0])
    c = pd.Series([1.1j, 2.2j, 4.1j])

    if TYPE_CHECKING_INVALID_USAGE:
        _00 = left / b  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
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
        _10 = b / left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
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
        left.truediv(b)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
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
        left.div(b)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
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
        left.rtruediv(b)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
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
        left.rdiv(b)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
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
