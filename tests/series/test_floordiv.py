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
import pytest

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
)
from tests._typing import np_ndarray_int64


@pytest.fixture
def left_i() -> pd.Series:
    """Left operand"""
    lo = pd.DataFrame({"a": [1, 2, 3]})["a"]
    return check(assert_type(lo, pd.Series), pd.Series, np.integer)


@pytest.fixture
def left_td() -> pd.Series:
    """Left operand"""
    lo = pd.DataFrame({"a": [timedelta(hours=h, minutes=1) for h in range(3)]})["a"]
    return check(assert_type(lo, pd.Series), pd.Series, pd.Timedelta)


def test_floordiv_py_scalar(left_i: pd.Series) -> None:
    """Test pd.Series[int] // Python native scalars"""
    b, i, f, c = True, 1, 1.0, 1j
    s, d = datetime(2025, 9, 27), timedelta(seconds=1)

    check(assert_type(left_i // b, pd.Series), pd.Series, np.integer)
    check(assert_type(left_i // i, pd.Series), pd.Series, np.integer)
    check(assert_type(left_i // f, pd.Series), pd.Series, np.floating)
    if TYPE_CHECKING_INVALID_USAGE:
        _03 = left_i // c  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _04 = left_i // s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        # _05 = left_i // d  # This invalid one cannot be detected by static type checking

    check(assert_type(b // left_i, pd.Series), pd.Series, np.integer)
    check(assert_type(i // left_i, pd.Series), pd.Series, np.integer)
    check(assert_type(f // left_i, pd.Series), pd.Series, np.floating)
    if TYPE_CHECKING_INVALID_USAGE:
        _13 = c // left_i  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _14 = s // left_i  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(d // left_i, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)

    check(assert_type(left_i.floordiv(b), pd.Series), pd.Series, np.integer)
    check(assert_type(left_i.floordiv(i), pd.Series), pd.Series, np.integer)
    check(assert_type(left_i.floordiv(f), pd.Series), pd.Series, np.floating)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.floordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.floordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        # left_i.floordiv(d)  # This invalid one cannot be detected by static type checking

    check(assert_type(left_i.rfloordiv(b), pd.Series), pd.Series, np.integer)
    check(assert_type(left_i.rfloordiv(i), pd.Series), pd.Series, np.integer)
    check(assert_type(left_i.rfloordiv(f), pd.Series), pd.Series, np.floating)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rfloordiv(c)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.rfloordiv(s)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    # pandas-dev/pandas-stubs#1781 mypy does not narrow an `Any` receiver
    check(
        assert_type(left_i.rfloordiv(d), "pd.Series[pd.Timedelta]"),  # type: ignore[assert-type]
        pd.Series,
        pd.Timedelta,
    )


def test_floordiv_py_sequence(left_i: pd.Series) -> None:
    """Test pd.Series[int] // Python native sequences"""
    b, i, f, c = [True, True, True], [2, 3, 5], [1.0, 2.0, 3.0], [1j, 1j, 4j]
    s = [datetime(2025, 10, 27 + d) for d in range(3)]
    d = [timedelta(seconds=s) for s in range(3)]

    check(assert_type(left_i // b, pd.Series), pd.Series, np.integer)
    check(assert_type(left_i // i, pd.Series), pd.Series, np.integer)
    check(assert_type(left_i // f, pd.Series), pd.Series, np.floating)
    if TYPE_CHECKING_INVALID_USAGE:
        _03 = left_i // c  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _04 = left_i // s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        # _05 = left_i // d  # This invalid one cannot be detected by static type checking

    check(assert_type(b // left_i, pd.Series), pd.Series, np.integer)
    check(assert_type(i // left_i, pd.Series), pd.Series, np.integer)
    check(assert_type(f // left_i, pd.Series), pd.Series, np.floating)
    if TYPE_CHECKING_INVALID_USAGE:
        _13 = c // left_i  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _14 = s // left_i  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(d // left_i, pd.Series), pd.Series, timedelta)

    check(assert_type(left_i.floordiv(b), pd.Series), pd.Series, np.integer)
    check(assert_type(left_i.floordiv(i), pd.Series), pd.Series, np.integer)
    check(assert_type(left_i.floordiv(f), pd.Series), pd.Series, np.floating)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.floordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.floordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        # left_i.floordiv(d)  # This invalid one cannot be detected by static type checking

    check(assert_type(left_i.rfloordiv(b), pd.Series), pd.Series, np.integer)
    check(assert_type(left_i.rfloordiv(i), pd.Series), pd.Series, np.integer)
    check(assert_type(left_i.rfloordiv(f), pd.Series), pd.Series, np.floating)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rfloordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.rfloordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(
        assert_type(left_i.rfloordiv(d), "pd.Series[pd.Timedelta]"),
        pd.Series,
        pd.Timedelta,
    )


def test_floordiv_numpy_array(left_i: pd.Series) -> None:
    """Test pd.Series[int] // numpy arrays"""
    b = np.array([True, True, True], np.bool_)
    i = np.array([2, 3, 5], np.int64)
    f = np.array([1.0, 2.0, 3.0], np.float64)
    c = np.array([1.1j, 2.2j, 4.1j], np.complex128)
    s = np.array(
        [np.datetime64(f"2025-10-{d:02d}") for d in (23, 24, 25)], np.datetime64
    )
    d = np.array([np.timedelta64(s + 1, "s") for s in range(3)], np.timedelta64)

    check(assert_type(left_i // b, pd.Series), pd.Series, np.integer)
    check(assert_type(left_i // i, pd.Series), pd.Series, np.integer)
    check(assert_type(left_i // f, pd.Series), pd.Series, np.floating)

    def _03() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(left_i // c, Never)

    def _04() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(left_i // s, Never)

    # left_i // d  # This invalid one cannot be detected by static type checking

    # `numpy` typing gives the corresponding `ndarray`s in the static type
    # checking, where our `__rfloordiv__` cannot override. At runtime, they lead to
    # errors or pd.Series.
    check(b // left_i, pd.Series, np.integer)
    check(i // left_i, pd.Series, np.integer)
    check(f // left_i, pd.Series, np.floating)
    if TYPE_CHECKING_INVALID_USAGE:
        assert_type(c // left_i, Any)
        assert_type(s // left_i, Any)
    check(
        assert_type(  # pyrefly: ignore[assert-type]
            d // left_i, Any  # pyright: ignore[reportAssertTypeFailure]
        ),
        pd.Series,
        pd.Timedelta,
    )

    check(assert_type(left_i.floordiv(b), pd.Series), pd.Series, np.integer)
    check(assert_type(left_i.floordiv(i), pd.Series), pd.Series, np.integer)
    check(assert_type(left_i.floordiv(f), pd.Series), pd.Series, np.floating)

    if TYPE_CHECKING_INVALID_USAGE:
        left_i.floordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.floordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    # left_i.floordiv(d)  # This invalid one cannot be detected by static type checking

    check(assert_type(left_i.rfloordiv(b), pd.Series), pd.Series, np.integer)
    check(assert_type(left_i.rfloordiv(i), pd.Series), pd.Series, np.integer)
    check(assert_type(left_i.rfloordiv(f), pd.Series), pd.Series, np.floating)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rfloordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.rfloordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    # pandas-dev/pandas-stubs#1781 mypy does not narrow an `Any` receiver
    check(
        assert_type(left_i.rfloordiv(d), "pd.Series[pd.Timedelta]"),  # type: ignore[assert-type]
        pd.Series,
        pd.Timedelta,
    )


def test_floordiv_pd_index(left_i: pd.Series) -> None:
    """Test pd.Series[int] // pandas Indexes"""
    b = pd.Index([True, True, True])
    i = pd.Index([2, 3, 5])
    f = pd.Index([1.0, 2.0, 3.0])
    c = pd.Index([1.1j, 2.2j, 4.1j])
    s = pd.Index([datetime(2025, 10, d) for d in (27, 28, 29)])
    d = pd.Index([timedelta(seconds=s + 1) for s in range(3)])

    check(assert_type(left_i // b, pd.Series), pd.Series, np.integer)
    check(assert_type(left_i // i, pd.Series), pd.Series, np.integer)
    check(assert_type(left_i // f, pd.Series), pd.Series, np.floating)
    if TYPE_CHECKING_INVALID_USAGE:
        _03 = left_i // c  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _04 = left_i // s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]

    # left_i // d  # This invalid one cannot be detected by static type checking

    check(assert_type(b // left_i, pd.Series), pd.Series, np.integer)
    check(assert_type(i // left_i, pd.Series), pd.Series, np.integer)
    check(assert_type(f // left_i, pd.Series), pd.Series, np.floating)
    if TYPE_CHECKING_INVALID_USAGE:
        _13 = c // left_i  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _14 = s // left_i  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    # pandas-dev/pandas-stubs#1781 mypy does not narrow an `Any` receiver
    check(
        assert_type(d // left_i, "pd.Series[pd.Timedelta]"),  # type: ignore[assert-type]
        pd.Series,
        pd.Timedelta,
    )

    check(assert_type(left_i.floordiv(b), pd.Series), pd.Series, np.integer)
    check(assert_type(left_i.floordiv(i), pd.Series), pd.Series, np.integer)
    check(assert_type(left_i.floordiv(f), pd.Series), pd.Series, np.floating)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.floordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.floordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    # left_i.floordiv(d)  # This invalid one cannot be detected by static type checking

    check(assert_type(left_i.rfloordiv(b), pd.Series), pd.Series, np.integer)
    check(assert_type(left_i.rfloordiv(i), pd.Series), pd.Series, np.integer)
    check(assert_type(left_i.rfloordiv(f), pd.Series), pd.Series, np.floating)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rfloordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.rfloordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    # pandas-dev/pandas-stubs#1781 mypy does not narrow an `Any` receiver
    check(
        assert_type(left_i.rfloordiv(d), "pd.Series[pd.Timedelta]"),  # type: ignore[assert-type]
        pd.Series,
        pd.Timedelta,
    )


def test_floordiv_pd_series(left_i: pd.Series) -> None:
    """Test pd.Series[int] // pandas Series"""
    b = pd.Series([True, True, True])
    i = pd.Series([2, 3, 5])
    f = pd.Series([1.0, 2.0, 3.0])
    c = pd.Series([1.1j, 2.2j, 4.1j])
    s = pd.Series([datetime(2025, 10, d) for d in (27, 28, 29)])
    d = pd.Series([timedelta(seconds=s + 1) for s in range(3)])

    check(assert_type(left_i // b, pd.Series), pd.Series, np.integer)
    check(assert_type(left_i // i, pd.Series), pd.Series, np.integer)
    check(assert_type(left_i // f, pd.Series), pd.Series, np.floating)
    if TYPE_CHECKING_INVALID_USAGE:
        _03 = left_i // c  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _04 = left_i // s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        # left_i // d  # This invalid one cannot be detected by static type checking

    check(assert_type(b // left_i, pd.Series), pd.Series, np.integer)
    check(assert_type(i // left_i, pd.Series), pd.Series, np.integer)
    check(assert_type(f // left_i, pd.Series), pd.Series, np.floating)
    if TYPE_CHECKING_INVALID_USAGE:
        _13 = c // left_i  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _14 = s // left_i  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(d // left_i, pd.Series), pd.Series, pd.Timedelta)

    check(assert_type(left_i.floordiv(b), pd.Series), pd.Series, np.integer)
    check(assert_type(left_i.floordiv(i), pd.Series), pd.Series, np.integer)
    check(assert_type(left_i.floordiv(f), pd.Series), pd.Series, np.floating)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.floordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.floordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        # left_i.floordiv(d)  # This invalid one cannot be detected by static type checking

    check(assert_type(left_i.rfloordiv(b), pd.Series), pd.Series, np.integer)
    check(assert_type(left_i.rfloordiv(i), pd.Series), pd.Series, np.integer)
    check(assert_type(left_i.rfloordiv(f), pd.Series), pd.Series, np.floating)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rfloordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.rfloordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    # pandas-dev/pandas-stubs#1781 mypy does not narrow an `Any` receiver
    check(
        assert_type(left_i.rfloordiv(d), "pd.Series[pd.Timedelta]"),  # type: ignore[assert-type]
        pd.Series,
        pd.Timedelta,
    )


def test_floordiv_td_scalar(left_td: pd.Series) -> None:
    """Test pd.Series[Any] (Timedelta) // Python native scalars. GH 1904."""
    i, f, c = 1, 1.0, 1j
    s, d = datetime(2025, 11, 5), timedelta(seconds=1)
    d64, td = np.timedelta64(1, "s"), pd.Timedelta(seconds=1)

    # bool operands fail at runtime, which static type checking cannot detect

    check(assert_type(left_td // i, pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td // f, pd.Series), pd.Series, pd.Timedelta)
    if TYPE_CHECKING_INVALID_USAGE:
        _02 = left_td // c  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _03 = left_td // s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(left_td // d, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left_td // d64, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left_td // td, "pd.Series[int]"), pd.Series, np.integer)

    # _10 = i // left_td  # This invalid one cannot be detected by static type checking
    # _11 = f // left_td  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        _12 = c // left_td  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _13 = s // left_td  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    # TODO: pandas-dev/pandas-stubs#2266 a `Series[Any]` right operand is read as numeric, the result is int
    check(assert_type(d // left_td, "pd.Series[int]"), pd.Series, np.integer)  # type: ignore[assert-type] # pyright: ignore[reportAssertTypeFailure] # pyrefly: ignore[assert-type]
    check(assert_type(d64 // left_td, "pd.Series[int]"), pd.Series, np.integer)  # type: ignore[assert-type] # pyright: ignore[reportAssertTypeFailure] # pyrefly: ignore[assert-type]
    check(assert_type(td // left_td, "pd.Series[int]"), pd.Series, np.integer)  # type: ignore[assert-type] # pyright: ignore[reportAssertTypeFailure] # pyrefly: ignore[assert-type]

    check(assert_type(left_td.floordiv(i), pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td.floordiv(f), pd.Series), pd.Series, pd.Timedelta)
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.floordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_td.floordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.floordiv(d), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left_td.floordiv(d64), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left_td.floordiv(td), "pd.Series[int]"), pd.Series, np.integer)

    # left_td.rfloordiv(i)  # This invalid one cannot be detected by static type checking
    # left_td.rfloordiv(f)  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.rfloordiv(c)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_td.rfloordiv(s)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.rfloordiv(d), "pd.Series[int]"), pd.Series, np.integer)  # type: ignore[assert-type] # pyright: ignore[reportAssertTypeFailure] # pyrefly: ignore[assert-type]
    check(assert_type(left_td.rfloordiv(d64), "pd.Series[int]"), pd.Series, np.integer)  # type: ignore[assert-type] # pyright: ignore[reportAssertTypeFailure] # pyrefly: ignore[assert-type]
    check(assert_type(left_td.rfloordiv(td), "pd.Series[int]"), pd.Series, np.integer)  # type: ignore[assert-type] # pyright: ignore[reportAssertTypeFailure] # pyrefly: ignore[assert-type]


def test_floordiv_td_sequence(left_td: pd.Series) -> None:
    """Test pd.Series[Any] (Timedelta) // Python native sequences. GH 1904."""
    i, f, c = [2, 3, 5], [1.0, 2.0, 3.0], [1j, 1j, 4j]
    s = [datetime(2025, 10, 27 + x) for x in range(3)]
    d = [timedelta(seconds=x + 1) for x in range(3)]
    d64 = [np.timedelta64(x + 1, "s") for x in range(3)]
    td = [pd.Timedelta(seconds=x + 1) for x in range(3)]

    # bool operands fail at runtime, which static type checking cannot detect

    check(assert_type(left_td // i, pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td // f, pd.Series), pd.Series, pd.Timedelta)
    if TYPE_CHECKING_INVALID_USAGE:
        _02 = left_td // c  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _03 = left_td // s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(left_td // d, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left_td // d64, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left_td // td, "pd.Series[int]"), pd.Series, np.integer)

    # _10 = i // left_td  # This invalid one cannot be detected by static type checking
    # _11 = f // left_td  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        _12 = c // left_td  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _13 = s // left_td  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(d // left_td, pd.Series), pd.Series, np.integer)
    check(assert_type(d64 // left_td, pd.Series), pd.Series, np.integer)
    check(assert_type(td // left_td, pd.Series), pd.Series, np.integer)

    check(assert_type(left_td.floordiv(i), pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td.floordiv(f), pd.Series), pd.Series, pd.Timedelta)
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.floordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_td.floordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.floordiv(d), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left_td.floordiv(d64), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left_td.floordiv(td), "pd.Series[int]"), pd.Series, np.integer)

    # left_td.rfloordiv(i)  # This invalid one cannot be detected by static type checking
    # left_td.rfloordiv(f)  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.rfloordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_td.rfloordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.rfloordiv(d), "pd.Series[int]"), pd.Series, np.integer)  # type: ignore[assert-type] # pyright: ignore[reportAssertTypeFailure] # pyrefly: ignore[assert-type]
    check(assert_type(left_td.rfloordiv(d64), "pd.Series[int]"), pd.Series, np.integer)  # type: ignore[assert-type] # pyright: ignore[reportAssertTypeFailure] # pyrefly: ignore[assert-type]
    check(assert_type(left_td.rfloordiv(td), "pd.Series[int]"), pd.Series, np.integer)  # type: ignore[assert-type] # pyright: ignore[reportAssertTypeFailure] # pyrefly: ignore[assert-type]


def test_floordiv_td_numpy_array(left_td: pd.Series) -> None:
    """Test pd.Series[Any] (Timedelta) // numpy arrays. GH 1904."""
    i = np.array([2, 3, 5], np.int64)
    f = np.array([1.0, 2.0, 3.0], np.float64)
    c = np.array([1.1j, 2.2j, 4.1j], np.complex128)
    s = np.array([np.datetime64(f"2025-10-{x}") for x in (23, 24, 25)], np.datetime64)
    d = np.array([np.timedelta64(x + 1, "s") for x in range(3)], np.timedelta64)

    # bool operands fail at runtime, which static type checking cannot detect

    check(assert_type(left_td // i, pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td // f, pd.Series), pd.Series, pd.Timedelta)

    def _02() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(left_td // c, Never)

    def _03() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(left_td // s, Never)

    # _10 = i // left_td  # This invalid one cannot be detected by static type checking
    # _11 = f // left_td  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        assert_type(c // left_td, Any)
        assert_type(s // left_td, Any)
    check(assert_type(d // left_td, np_ndarray_int64), pd.Series, np.integer)  # type: ignore[assert-type]

    check(assert_type(left_td.floordiv(i), pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td.floordiv(f), pd.Series), pd.Series, pd.Timedelta)
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.floordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_td.floordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.floordiv(d), "pd.Series[int]"), pd.Series, np.integer)

    # left_td.rfloordiv(i)  # This invalid one cannot be detected by static type checking
    # left_td.rfloordiv(f)  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.rfloordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_td.rfloordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.rfloordiv(d), "pd.Series[int]"), pd.Series, np.integer)  # type: ignore[assert-type] # pyright: ignore[reportAssertTypeFailure] # pyrefly: ignore[assert-type]

    # TODO: microsoft/pyright#12091 facebook/pyrefly#5205
    check(
        assert_type(  # pyrefly: ignore[assert-type]
            left_td // d,  # pyright: ignore[reportAssertTypeFailure]
            "pd.Series[int]",
        ),
        pd.Series,
        np.integer,
    )


def test_floordiv_td_pd_index(left_td: pd.Series) -> None:
    """Test pd.Series[Any] (Timedelta) // pandas Indexes. GH 1904."""
    i = pd.Index([2, 3, 5])
    f = pd.Index([1.0, 2.0, 3.0])
    c = pd.Index([1.1j, 2.2j, 4.1j])
    s = pd.Index([datetime(2025, 10, x) for x in (27, 28, 29)])
    d = pd.Index([timedelta(seconds=x + 1) for x in range(3)])

    # bool operands fail at runtime, which static type checking cannot detect

    check(assert_type(left_td // i, pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td // f, pd.Series), pd.Series, pd.Timedelta)
    if TYPE_CHECKING_INVALID_USAGE:
        _02 = left_td // c  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _03 = left_td // s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(left_td // d, "pd.Series[int]"), pd.Series, np.integer)

    # _10 = i // left_td  # This invalid one cannot be detected by static type checking
    # _11 = f // left_td  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        _12 = c // left_td  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _13 = s // left_td  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(d // left_td, "pd.Series[int]"), pd.Series, np.integer)  # type: ignore[assert-type] # pyright: ignore[reportAssertTypeFailure] # pyrefly: ignore[assert-type]

    check(assert_type(left_td.floordiv(i), pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td.floordiv(f), pd.Series), pd.Series, pd.Timedelta)
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.floordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_td.floordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.floordiv(d), "pd.Series[int]"), pd.Series, np.integer)

    # left_td.rfloordiv(i)  # This invalid one cannot be detected by static type checking
    # left_td.rfloordiv(f)  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.rfloordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_td.rfloordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.rfloordiv(d), "pd.Series[int]"), pd.Series, np.integer)  # type: ignore[assert-type] # pyright: ignore[reportAssertTypeFailure] # pyrefly: ignore[assert-type]


def test_floordiv_td_pd_series(left_td: pd.Series) -> None:
    """Test pd.Series[Any] (Timedelta) // pandas Series. GH 1904."""
    i = pd.Series([2, 3, 5])
    f = pd.Series([1.0, 2.0, 3.0])
    c = pd.Series([1.1j, 2.2j, 4.1j])
    s = pd.Series([datetime(2025, 10, x) for x in (27, 28, 29)])
    d = pd.Series([timedelta(seconds=x + 1) for x in range(3)])

    # bool operands fail at runtime, which static type checking cannot detect

    check(assert_type(left_td // i, pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td // f, pd.Series), pd.Series, pd.Timedelta)
    if TYPE_CHECKING_INVALID_USAGE:
        _02 = left_td // c  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _03 = left_td // s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(left_td // d, "pd.Series[int]"), pd.Series, np.integer)

    # _10 = i // left_td  # This invalid one cannot be detected by static type checking
    # _11 = f // left_td  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        _12 = c // left_td  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _13 = s // left_td  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(d // left_td, pd.Series), pd.Series, np.integer)

    check(assert_type(left_td.floordiv(i), pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td.floordiv(f), pd.Series), pd.Series, pd.Timedelta)
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.floordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_td.floordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.floordiv(d), "pd.Series[int]"), pd.Series, np.integer)

    # left_td.rfloordiv(i)  # This invalid one cannot be detected by static type checking
    # left_td.rfloordiv(f)  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.rfloordiv(c)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_td.rfloordiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.rfloordiv(d), "pd.Series[int]"), pd.Series, np.integer)  # type: ignore[assert-type] # pyright: ignore[reportAssertTypeFailure] # pyrefly: ignore[assert-type]
