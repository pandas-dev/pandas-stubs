from typing import assert_type

import numpy as np
from numpy import typing as npt  # noqa: F401
import pandas as pd
import pytest

from tests import check
from tests._typing import (
    np_ndarray_bool,
    np_ndarray_int64,
)


@pytest.fixture
def left() -> "pd.Series[int]":
    """Left operand"""
    lo = pd.Series([1, 2, 3])
    return check(assert_type(lo, "pd.Series[int]"), pd.Series, np.integer)


def test_add_py_scalar(left: "pd.Series[int]") -> None:
    """Test pd.Series[int] + Python native scalars"""
    b, i, f, c = True, 1, 1.0, 1j

    check(assert_type(left + b, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left + i, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left + f, "pd.Series[float]"), pd.Series, np.floating)
    check(assert_type(left + c, "pd.Series[complex]"), pd.Series, np.complexfloating)

    check(assert_type(b + left, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(i + left, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(f + left, "pd.Series[float]"), pd.Series, np.floating)
    check(assert_type(c + left, "pd.Series[complex]"), pd.Series, np.complexfloating)

    check(assert_type(left.add(b), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left.add(i), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left.add(f), "pd.Series[float]"), pd.Series, np.floating)
    check(assert_type(left.add(c), "pd.Series[complex]"), pd.Series, np.complexfloating)

    check(assert_type(left.radd(b), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left.radd(i), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left.radd(f), "pd.Series[float]"), pd.Series, np.floating)
    check(
        assert_type(left.radd(c), "pd.Series[complex]"), pd.Series, np.complexfloating
    )


def test_add_py_sequence(left: "pd.Series[int]") -> None:
    """Test pd.Series[int] + Python native sequences"""
    b, i, f, c = [True, False, True], [2, 3, 5], [1.0, 2.0, 3.0], [1j, 1j, 4j]

    check(assert_type(left + b, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left + i, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left + f, "pd.Series[float]"), pd.Series, np.floating)
    check(assert_type(left + c, "pd.Series[complex]"), pd.Series, np.complexfloating)

    check(assert_type(b + left, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(i + left, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(f + left, "pd.Series[float]"), pd.Series, np.floating)
    check(assert_type(c + left, "pd.Series[complex]"), pd.Series, np.complexfloating)

    check(assert_type(left.add(b), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left.add(i), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left.add(f), "pd.Series[float]"), pd.Series, np.floating)
    check(assert_type(left.add(c), "pd.Series[complex]"), pd.Series, np.complexfloating)

    check(assert_type(left.radd(b), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left.radd(i), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left.radd(f), "pd.Series[float]"), pd.Series, np.floating)
    check(
        assert_type(left.radd(c), "pd.Series[complex]"), pd.Series, np.complexfloating
    )


def test_add_numpy_array(left: "pd.Series[int]") -> None:
    """Test pd.Series[int] + numpy arrays"""
    b = np.array([True, False, True], np.bool_)
    i = np.array([2, 3, 5], np.int64)
    f = np.array([1.0, 2.0, 3.0], np.float64)
    c = np.array([1.1j, 2.2j, 4.1j], np.complex128)

    check(assert_type(left + b, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left + i, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left + f, "pd.Series[float]"), pd.Series, np.floating)
    check(assert_type(left + c, "pd.Series[complex]"), pd.Series, np.complexfloating)

    # `numpy` typing gives the corresponding `ndarray`s in the static type
    # checking, where our `__radd__` cannot override. At runtime, they return
    # `Series` with the correct element type.
    check(assert_type(b + left, np_ndarray_bool), pd.Series, np.integer)
    check(assert_type(i + left, np_ndarray_int64), pd.Series, np.integer)
    check(assert_type(f + left, "npt.NDArray[np.float64]"), pd.Series, np.floating)
    check(
        assert_type(c + left, "npt.NDArray[np.complex128]"),
        pd.Series,
        np.complexfloating,
    )

    check(assert_type(left.add(b), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left.add(i), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left.add(f), "pd.Series[float]"), pd.Series, np.floating)
    check(assert_type(left.add(c), "pd.Series[complex]"), pd.Series, np.complexfloating)

    check(assert_type(left.radd(b), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left.radd(i), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left.radd(f), "pd.Series[float]"), pd.Series, np.floating)
    check(
        assert_type(left.radd(c), "pd.Series[complex]"), pd.Series, np.complexfloating
    )


def test_add_pd_index(left: "pd.Series[int]") -> None:
    """Test pd.Series[int] + pandas Indexes"""
    b = pd.Index([True, False, True])
    i = pd.Index([2, 3, 5])
    f = pd.Index([1.0, 2.0, 3.0])
    c = pd.Index([1.1j, 2.2j, 4.1j])

    check(assert_type(left + b, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left + i, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left + f, "pd.Series[float]"), pd.Series, np.floating)
    check(assert_type(left + c, "pd.Series[complex]"), pd.Series, np.complexfloating)

    check(assert_type(b + left, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(i + left, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(f + left, "pd.Series[float]"), pd.Series, np.floating)
    check(assert_type(c + left, "pd.Series[complex]"), pd.Series, np.complexfloating)

    check(assert_type(left.add(b), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left.add(i), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left.add(f), "pd.Series[float]"), pd.Series, np.floating)
    check(assert_type(left.add(c), "pd.Series[complex]"), pd.Series, np.complexfloating)

    check(assert_type(left.radd(b), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left.radd(i), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left.radd(f), "pd.Series[float]"), pd.Series, np.floating)
    check(
        assert_type(left.radd(c), "pd.Series[complex]"), pd.Series, np.complexfloating
    )


def test_add_nullable_int() -> None:
    plain = pd.Series([1, 2])
    nullable = pd.Series([1, pd.NA], dtype="Int64")
    check(assert_type((nullable + 1).dtype, pd.Int64Dtype), pd.Int64Dtype)
    check(assert_type((1 + nullable).dtype, pd.Int64Dtype), pd.Int64Dtype)
    check(assert_type(nullable.add(1).dtype, pd.Int64Dtype), pd.Int64Dtype)
    check(assert_type(nullable.radd(1).dtype, pd.Int64Dtype), pd.Int64Dtype)
    check(assert_type(plain + nullable, "pd.Series[int]"), pd.Series, np.int64)
    check(assert_type(nullable + plain, "pd.Series[int]"), pd.Series, np.int64)


def test_add_pd_series(left: "pd.Series[int]") -> None:
    """Test pd.Series[int] + pandas Series"""
    b = pd.Series([True, False, True])
    i = pd.Series([2, 3, 5])
    f = pd.Series([1.0, 2.0, 3.0])
    c = pd.Series([1.1j, 2.2j, 4.1j])

    check(assert_type(left + b, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left + i, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left + f, "pd.Series[float]"), pd.Series, np.floating)
    check(assert_type(left + c, "pd.Series[complex]"), pd.Series, np.complexfloating)

    check(assert_type(b + left, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(i + left, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(f + left, "pd.Series[float]"), pd.Series, np.floating)
    check(assert_type(c + left, "pd.Series[complex]"), pd.Series, np.complexfloating)

    check(assert_type(left.add(b), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left.add(i), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left.add(f), "pd.Series[float]"), pd.Series, np.floating)
    check(assert_type(left.add(c), "pd.Series[complex]"), pd.Series, np.complexfloating)

    check(assert_type(left.radd(b), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left.radd(i), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(left.radd(f), "pd.Series[float]"), pd.Series, np.floating)
    check(
        assert_type(left.radd(c), "pd.Series[complex]"), pd.Series, np.complexfloating
    )
