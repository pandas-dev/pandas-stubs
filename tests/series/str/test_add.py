from typing import (
    Never,
    assert_type,
)

import numpy as np
import pandas as pd
import pytest

from pandas.errors import Pandas4Warning

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
    pytest_warns_bounded,
)
from tests._typing import (
    np_ndarray_int64,
    np_ndarray_str,
)


@pytest.fixture
def left() -> "pd.Series[str]":
    """Left operand"""
    lo = pd.Series(["1", "23", "456"])
    return check(assert_type(lo, "pd.Series[str]"), pd.Series, str)


def test_add_py_scalar(left: "pd.Series[str]") -> None:
    """Test pd.Series[str] + Python native 'scalar's"""
    i = 4
    r0 = "right"

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = left + i  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(left + r0, "pd.Series[str]"), pd.Series, str)

    if TYPE_CHECKING_INVALID_USAGE:
        _1 = i + left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(r0 + left, "pd.Series[str]"), pd.Series, str)

    if TYPE_CHECKING_INVALID_USAGE:
        left.add(i)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left.add(r0), "pd.Series[str]"), pd.Series, str)

    if TYPE_CHECKING_INVALID_USAGE:
        left.radd(i)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType, reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left.radd(r0), "pd.Series[str]"), pd.Series, str)


def test_add_py_sequence(left: "pd.Series[str]") -> None:
    """Test pd.Series[str] + Python native sequences"""
    i = [3, 5, 8]
    r0 = ["a", "bc", "def"]
    r1 = tuple(r0)

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = left + i  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(left + r0, "pd.Series[str]"), pd.Series, str)
    with pytest_warns_bounded(
        Pandas4Warning, "Operation with tuple", lower="3.1.0", upper="4.0.0"
    ):
        check(assert_type(left + r1, "pd.Series[str]"), pd.Series, str)

    if TYPE_CHECKING_INVALID_USAGE:
        _1 = i + left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(r0 + left, "pd.Series[str]"), pd.Series, str)
    with pytest_warns_bounded(
        Pandas4Warning, "Operation with tuple", lower="3.1.0", upper="4.0.0"
    ):
        check(assert_type(r1 + left, "pd.Series[str]"), pd.Series, str)

    if TYPE_CHECKING_INVALID_USAGE:
        left.add(i)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left.add(r0), "pd.Series[str]"), pd.Series, str)

    with (
        pytest_warns_bounded(
            Pandas4Warning,
            "Series.add with a tuple is deprecated and will be treated as scalar-like in a future version",
            lower="3.1.0",
            upper="4.0.0",
        ),
    ):
        check(assert_type(left.add(r1), "pd.Series[str]"), pd.Series, str)

    if TYPE_CHECKING_INVALID_USAGE:
        left.radd(i)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left.radd(r0), "pd.Series[str]"), pd.Series, str)

    with pytest_warns_bounded(
        Pandas4Warning,
        "Series.radd with a tuple is deprecated and will be treated as scalar-like in a future version",
        lower="3.1.0",
        upper="4.0.0",
    ):
        check(assert_type(left.radd(r1), "pd.Series[str]"), pd.Series, str)


def test_add_numpy_array(left: "pd.Series[str]") -> None:
    """Test pd.Series[str] + numpy arrays"""
    i = np.array([3, 5, 8], np.int64)
    r0 = np.array(["a", "bc", "def"], np.str_)

    if TYPE_CHECKING_INVALID_USAGE:
        assert_type(left + i, Never)
    check(assert_type(left + r0, "pd.Series[str]"), pd.Series, str)

    # `numpy` typing gives `npt.NDArray[np.int64]` in the static type
    # checking, where our `__radd__` cannot override. At runtime, they return
    # `Series`.
    if TYPE_CHECKING_INVALID_USAGE:
        assert_type(i + left, np_ndarray_int64)
    # `numpy` typing gives `npt.NDArray[np.int64]` in the static type
    # checking, where our `__radd__` cannot override. At runtime, they return
    # `Series`.
    check(assert_type(r0 + left, np_ndarray_str), pd.Series, str)

    if TYPE_CHECKING_INVALID_USAGE:
        left.add(i)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left.add(r0), "pd.Series[str]"), pd.Series, str)

    if TYPE_CHECKING_INVALID_USAGE:
        left.radd(i)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType, reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left.radd(r0), "pd.Series[str]"), pd.Series, str)


def test_add_pd_index(left: "pd.Series[str]") -> None:
    """Test pd.Series[str] + pandas Indexes"""
    i = pd.Index([3, 5, 8])
    r0 = pd.Index(["a", "bc", "def"])

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = left + i  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(left + r0, "pd.Series[str]"), pd.Series, str)

    if TYPE_CHECKING_INVALID_USAGE:
        _1 = i + left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(r0 + left, "pd.Series[str]"), pd.Series, str)

    if TYPE_CHECKING_INVALID_USAGE:
        left.add(i)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left.add(r0), "pd.Series[str]"), pd.Series, str)

    if TYPE_CHECKING_INVALID_USAGE:
        left.radd(i)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType, reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left.radd(r0), "pd.Series[str]"), pd.Series, str)


def test_add_pd_series(left: "pd.Series[str]") -> None:
    """Test pd.Series[str] + pandas Series"""
    i = pd.Series([3, 5, 8])
    r0 = pd.Series(["a", "bc", "def"])

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = left + i  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(left + r0, "pd.Series[str]"), pd.Series, str)

    if TYPE_CHECKING_INVALID_USAGE:
        _1 = i + left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(r0 + left, "pd.Series[str]"), pd.Series, str)

    if TYPE_CHECKING_INVALID_USAGE:
        left.add(i)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left.add(r0), "pd.Series[str]"), pd.Series, str)

    if TYPE_CHECKING_INVALID_USAGE:
        left.radd(i)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType, reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left.radd(r0), "pd.Series[str]"), pd.Series, str)


def test_add_fill_value() -> None:
    """Test fill_value for string Series add and radd (GH 1797)."""
    s = pd.Series(["a", "b"], dtype="string")
    other = pd.Series(["c", "d"], index=[0, 2], dtype="string")

    check(assert_type(s.add(other, fill_value="x"), "pd.Series[str]"), pd.Series, str)
    check(assert_type(s.add(other, fill_value=pd.NA), "pd.Series[str]"), pd.Series)
    check(assert_type(s.add(other, fill_value=None), "pd.Series[str]"), pd.Series)
    check(assert_type(s.radd(other, fill_value="x"), "pd.Series[str]"), pd.Series, str)
    check(assert_type(s.radd(other, fill_value=pd.NA), "pd.Series[str]"), pd.Series)
    check(assert_type(s.radd(other, fill_value=None), "pd.Series[str]"), pd.Series)

    check(assert_type(s.add(other, fill_value=np.nan), "pd.Series[str]"), pd.Series)
    check(assert_type(s.add("z", fill_value="x"), "pd.Series[str]"), pd.Series, str)
    check(assert_type(s.radd("z", fill_value="x"), "pd.Series[str]"), pd.Series, str)

    if TYPE_CHECKING_INVALID_USAGE:
        s.add(other, fill_value=b"a")  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
