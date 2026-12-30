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
def left() -> "pd.Index[str]":
    """Left operand"""
    lo = pd.Index(["1", "23", "456"])
    return check(assert_type(lo, "pd.Index[str]"), pd.Index, str)


def test_add_py_scalar(left: "pd.Index[str]") -> None:
    """Test pd.Index[str] + Python native 'scalar's"""
    i = 4
    r0 = "right"

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = left + i  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
    check(assert_type(left + r0, "pd.Index[str]"), pd.Index, str)

    if TYPE_CHECKING_INVALID_USAGE:
        _1 = i + left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
    check(assert_type(r0 + left, "pd.Index[str]"), pd.Index, str)


def test_add_py_sequence(left: "pd.Index[str]") -> None:
    """Test pd.Index[str] + Python native sequences"""
    i = [3, 5, 8]
    r0 = ["a", "bc", "def"]
    r1 = tuple(r0)

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = left + i  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
    check(assert_type(left + r0, "pd.Index[str]"), pd.Index, str)
    with pytest_warns_bounded(
        Pandas4Warning, "Operation with tuple", lower="3.1.0", upper="4.0.0"
    ):
        check(assert_type(left + r1, "pd.Index[str]"), pd.Index, str)

    if TYPE_CHECKING_INVALID_USAGE:
        _1 = i + left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
    check(assert_type(r0 + left, "pd.Index[str]"), pd.Index, str)
    with pytest_warns_bounded(
        Pandas4Warning, "Operation with tuple", lower="3.1.0", upper="4.0.0"
    ):
        check(assert_type(r1 + left, "pd.Index[str]"), pd.Index, str)


def test_add_numpy_array(left: "pd.Index[str]") -> None:
    """Test pd.Index[str] + numpy arrays"""
    i = np.array([3, 5, 8], np.int64)
    r0 = np.array(["a", "bc", "def"], np.str_)

    if TYPE_CHECKING_INVALID_USAGE:
        assert_type(left + i, Never)
    check(assert_type(left + r0, "pd.Index[str]"), pd.Index, str)

    # `numpy` typing gives `npt.NDArray[np.int64]` in the static type
    # checking, where our `__radd__` cannot override. At runtime, they return
    # `Index`es.
    if TYPE_CHECKING_INVALID_USAGE:
        assert_type(i + left, np_ndarray_int64)
    # `numpy` typing gives `npt.NDArray[np.int64]` in the static type
    # checking, where our `__radd__` cannot override. At runtime, they return
    # `Index`es.
    check(assert_type(r0 + left, np_ndarray_str), pd.Index, str)


def test_add_pd_index(left: "pd.Index[str]") -> None:
    """Test pd.Index[str] + pandas Indexes"""
    i = pd.Index([3, 5, 8])
    r0 = pd.Index(["a", "bc", "def"])

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = left + i  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
    check(assert_type(left + r0, "pd.Index[str]"), pd.Index, str)

    if TYPE_CHECKING_INVALID_USAGE:
        _1 = i + left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
    check(assert_type(r0 + left, "pd.Index[str]"), pd.Index, str)
