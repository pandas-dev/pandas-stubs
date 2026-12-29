from datetime import (
    datetime,
    timedelta,
)
from pathlib import Path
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
    check_series_elements,
)


@pytest.fixture
def left_i() -> pd.Series:
    """Left operand"""
    lo = pd.DataFrame({"a": [1, 2, 3]})["a"]
    return check_series(
        assert_type(lo, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType, np.integer
    )


def test_truediv_py_scalar(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) / Python native scalars"""
    b, i, f, c = True, 1, 1.0, 1j
    s, d = datetime(2025, 11, 5), timedelta(seconds=1)

    check_series(
        assert_type(left_i / b, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i / i, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i / f, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i / c, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _04 = left_i / s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _05 = left_i / d  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]

    check_series(
        assert_type(b / left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(i / left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(f / left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(c / left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _14 = s / left_i  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check_series(
        assert_type(d / left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.TimeDelta64DType
    )

    check_series(
        assert_type(left_i.truediv(b), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.truediv(i), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.truediv(f), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.truediv(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.truediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.truediv(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check_series(
        assert_type(left_i.div(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.div(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.div(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.div(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.div(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.div(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check_series(
        assert_type(left_i.rtruediv(b), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.rtruediv(i), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.rtruediv(f), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.rtruediv(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rtruediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check_series(
        assert_type(left_i.rtruediv(d), "pd.Series[Any, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
    )

    check_series(
        assert_type(left_i.rdiv(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.rdiv(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.rdiv(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.rdiv(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rdiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check_series(
        assert_type(left_i.rdiv(d), "pd.Series[Any, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
    )


def test_truediv_py_sequence(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) / Python native sequences"""
    b, i, f, c = [True, False, True], [2, 3, 5], [1.0, 2.0, 3.0], [1j, 1j, 4j]
    s = [datetime(2025, 11, 1 + d) for d in range(3)]
    d = [timedelta(seconds=s) for s in range(3)]

    check_series(
        assert_type(left_i / b, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i / i, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i / f, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i / c, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _04 = left_i / s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _05 = left_i / d  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]

    check_series(
        assert_type(b / left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(i / left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(f / left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(c / left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _14 = s / left_i  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check_series(
        assert_type(d / left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.TimeDelta64DType
    )

    check_series(
        assert_type(left_i.truediv(b), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.truediv(i), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.truediv(f), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.truediv(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.truediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.truediv(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check_series(
        assert_type(left_i.div(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.div(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.div(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.div(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.div(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.div(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check_series(
        assert_type(left_i.rtruediv(b), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.rtruediv(i), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.rtruediv(f), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.rtruediv(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rtruediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check_series(
        assert_type(left_i.rtruediv(d), "pd.Series[Any, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
    )

    check_series(
        assert_type(left_i.rdiv(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.rdiv(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.rdiv(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.rdiv(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rdiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check_series(
        assert_type(left_i.rdiv(d), "pd.Series[Any, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
    )


def test_truediv_numpy_array(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) / numpy arrays"""
    b = np.array([True, False, True], np.bool_)
    i = np.array([2, 3, 5], np.int64)
    f = np.array([1.0, 2.0, 3.0], np.float64)
    c = np.array([1.1j, 2.2j, 4.1j], np.complex64)
    s = np.array(
        [np.datetime64(f"2025-10-{d:02d}") for d in (23, 24, 25)], np.datetime64
    )
    d = np.array([np.timedelta64(s + 1, "s") for s in range(3)], np.timedelta64)

    check_series(
        assert_type(left_i / b, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i / i, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i / f, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i / c, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )
    if TYPE_CHECKING_INVALID_USAGE:
        assert_type(left_i / s, Never)
        assert_type(left_i / d, Never)

    # `numpy` typing gives the corresponding `ndarray`s in the static type
    # checking, where our `__rtruediv__` cannot override. At runtime, they return
    # `Series`.
    # microsoft/pyright#10924
    # https://github.com/pandas-dev/pandas-stubs/issues/1781
    check_series(
        # pyrefly: ignore[assert-type]
        assert_type(b / left_i, Any),  # pyright: ignore[reportAssertTypeFailure]
        np.dtypes.Float64DType,
    )
    check_series(
        # pyrefly: ignore[assert-type]
        assert_type(i / left_i, Any),  # pyright: ignore[reportAssertTypeFailure]
        np.dtypes.Float64DType,
    )
    check_series(
        # pyrefly: ignore[assert-type]
        assert_type(f / left_i, Any),  # pyright: ignore[reportAssertTypeFailure]
        np.dtypes.Float64DType,
    )
    check_series(
        # pyrefly: ignore[assert-type]
        assert_type(c / left_i, Any),  # pyright: ignore[reportAssertTypeFailure]
        np.dtypes.Complex128DType,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        assert_type(s / left_i, Any)  # TODO: numpy/numpy#30173 numpy should reject this
        # pyrefly: ignore[assert-type]
        assert_type(d / left_i, Any)  # pyright: ignore[reportAssertTypeFailure]

    check_series(
        assert_type(left_i.truediv(b), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.truediv(i), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.truediv(f), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.truediv(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.truediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    def _25() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(left_i.truediv(d), Never)

    check_series(
        assert_type(left_i.div(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.div(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.div(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.div(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.div(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    def _35() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(left_i.div(d), Never)

    check_series(
        assert_type(left_i.rtruediv(b), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.rtruediv(i), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.rtruediv(f), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.rtruediv(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rtruediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check_series(
        assert_type(left_i.rtruediv(d), "pd.Series[Any, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
    )

    check_series(
        assert_type(left_i.rdiv(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.rdiv(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.rdiv(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.rdiv(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rdiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check_series(
        assert_type(left_i.rdiv(d), "pd.Series[Any, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
    )


def test_truediv_pd_index(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) / pandas Indexes"""
    a = pd.MultiIndex.from_tuples([(1,), (2,), (3,)]).levels[0]
    b = pd.Index([True, False, True])
    i = pd.Index([2, 3, 5])
    f = pd.Index([1.0, 2.0, 3.0])
    c = pd.Index([1.1j, 2.2j, 4.1j])
    s = pd.Index([datetime(2025, 11, 1 + d) for d in range(3)])
    d = pd.Index([timedelta(seconds=s) for s in range(3)])

    assert_type(
        check_series_elements(left_i / a, np.dtypes.Float64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i / b, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i / i, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i / f, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i / c, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _05 = left_i / s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        assert_type(left_i / d, Never)

    assert_type(
        check_series_elements(a / left_i, np.dtypes.Float64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(b / left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(i / left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(f / left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(c / left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _15 = s / left_i  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check_series(
        assert_type(d / left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.TimeDelta64DType
    )

    assert_type(
        check_series_elements(left_i.truediv(a), np.dtypes.Float64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i.truediv(b), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.truediv(i), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.truediv(f), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.truediv(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.truediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    def _26() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(left_i.truediv(d), Never)

    assert_type(
        check_series_elements(left_i.div(a), np.dtypes.Float64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i.div(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.div(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.div(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.div(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.div(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    def _36() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(left_i.div(d), Never)

    assert_type(
        check_series_elements(left_i.rtruediv(a), np.dtypes.Float64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i.rtruediv(b), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.rtruediv(i), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.rtruediv(f), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.rtruediv(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rtruediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check_series(
        assert_type(left_i.rtruediv(d), "pd.Series[Any, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
    )

    assert_type(
        check_series_elements(left_i.rdiv(a), np.dtypes.Float64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i.rdiv(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.rdiv(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.rdiv(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.rdiv(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rdiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check_series(
        assert_type(left_i.rdiv(d), "pd.Series[Any, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
    )


def test_truediv_pd_series(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) / pandas Series"""
    a = pd.DataFrame({"a": [1, 2, 3]})["a"]
    b = pd.Series([True, False, True])
    i = pd.Series([2, 3, 5])
    f = pd.Series([1.0, 2.0, 3.0])
    c = pd.Series([1.1j, 2.2j, 4.1j])
    s = pd.Series([datetime(2025, 11, 1 + d) for d in range(3)])
    d = pd.Series([timedelta(seconds=s) for s in range(3)])

    assert_type(
        check_series_elements(left_i / a, np.dtypes.Float64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i / b, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i / i, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i / f, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i / c, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _04 = left_i / s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        # _05 = left_i / d  # This invalid one cannot be detected by static type checking

    assert_type(
        check_series_elements(a / left_i, np.dtypes.Float64DType),
        "pd.Series[Any, DtypeObj]",
    )
    assert_type(
        check_series_elements(b / left_i, np.dtypes.Float64DType),
        "pd.Series[Any, DtypeObj]",
    )
    assert_type(
        check_series_elements(i / left_i, np.dtypes.Float64DType),
        "pd.Series[Any, DtypeObj]",
    )
    assert_type(
        check_series_elements(f / left_i, np.dtypes.Float64DType),
        "pd.Series[Any, DtypeObj]",
    )
    assert_type(
        check_series_elements(c / left_i, np.dtypes.Complex128DType),
        "pd.Series[Any, DtypeObj]",
    )
    if TYPE_CHECKING_INVALID_USAGE:
        _14 = s / left_i  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    assert_type(
        check_series_elements(d / left_i, np.dtypes.TimeDelta64DType),
        "pd.Series[Any, DtypeObj]",
    )

    assert_type(
        check_series_elements(left_i.truediv(a), np.dtypes.Float64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i.truediv(b), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.truediv(i), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.truediv(f), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.truediv(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.truediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        # left_i.truediv(d)  # This invalid one cannot be detected by static type checking

    assert_type(
        check_series_elements(left_i.div(a), np.dtypes.Float64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i.div(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.div(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.div(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.div(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.div(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        # left_i.div(d)  # This invalid one cannot be detected by static type checking

    assert_type(
        check_series_elements(left_i.rtruediv(a), np.dtypes.Float64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i.rtruediv(b), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.rtruediv(i), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.rtruediv(f), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(left_i.rtruediv(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rtruediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check_series(
        assert_type(left_i.rtruediv(d), "pd.Series[Any, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
    )

    assert_type(
        check_series_elements(left_i.rdiv(a), np.dtypes.Float64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i.rdiv(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.rdiv(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.rdiv(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.rdiv(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rdiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check_series(
        assert_type(left_i.rdiv(d), "pd.Series[Any, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
    )


def test_truediv_paths(tmp_path: Path) -> None:
    """Test pd.Series of paths / path object.

    Also GH 682."""
    fpath = Path("a.png")
    folders, fpaths = pd.Series([tmp_path, tmp_path]), pd.Series([fpath, fpath])

    check_series(
        assert_type(folders / fpath, "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        Path,
    )
    check_series(
        assert_type(folders.truediv(fpath), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        Path,
    )
    check_series(
        assert_type(folders.div(fpath), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        Path,
    )

    # mypy thinks it's `Path`, in contrast to Series.__rtruediv__(self, other: Path) -> Series: ...
    check_series(assert_type(tmp_path / fpaths, "pd.Series[Any, DtypeObj]"), np.dtypes.ObjectDType, Path)  # type: ignore[assert-type]
    check_series(
        assert_type(fpaths.rtruediv(tmp_path), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        Path,
    )
    check_series(
        assert_type(fpaths.rdiv(tmp_path), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        Path,
    )


def test_truediv_path(tmp_path: Path) -> None:
    """Test pd.Series / path object.

    Also GH 682."""
    fnames = pd.Series(["a.png", "b.gz", "c.txt"])

    check_series(
        assert_type(fnames / tmp_path, "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        Path,
    )
    check_series(
        assert_type(tmp_path / fnames, "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        Path,
    )

    check_series(
        assert_type(fnames.truediv(tmp_path), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        Path,
    )
    check_series(
        assert_type(fnames.div(tmp_path), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        Path,
    )

    check_series(
        assert_type(fnames.rtruediv(tmp_path), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        Path,
    )
    check_series(
        assert_type(fnames.rdiv(tmp_path), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        Path,
    )


def test_truediv_str_py_str(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) / Python str"""
    s = "abc"

    if TYPE_CHECKING_INVALID_USAGE:
        _00 = left_i / s  # type: ignore[operator] # pyright:ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _01 = s / left_i  # type: ignore[operator] # pyright:ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]

        left_i.truediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.div(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

        left_i.rtruediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.rdiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
