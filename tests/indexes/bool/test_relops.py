from __future__ import annotations

from collections.abc import Sequence
from typing import assert_type

import numpy as np
import pandas as pd
import pytest

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
    pytest_warns_listlike_pandas4,
)
from tests._typing import (
    np_1darray_bool,
    np_ndarray_bool,
    np_ndarray_str,
)


@pytest.fixture
def left() -> pd.Index[bool]:
    """Left operand"""
    lo = pd.Index([True, True, False])
    return check(assert_type(lo, "pd.Index[bool]"), pd.Index, np.bool_)


def test_relops_numpy_scalar_bool(left: pd.Index[bool]) -> None:
    other = np.bool_(True)
    check(assert_type(left < other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left <= other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left > other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left >= other, np_1darray_bool), np_1darray_bool)
    # TODO: zubanls/zuban#720 (zuban infers Any for a NumPy scalar on the left)
    check(
        assert_type(other < left, np_ndarray_bool),  # zuban: ignore[assert-type]
        np_ndarray_bool,
    )
    check(
        assert_type(other <= left, np_ndarray_bool),  # zuban: ignore[assert-type]
        np_ndarray_bool,
    )
    check(
        assert_type(other > left, np_ndarray_bool),  # zuban: ignore[assert-type]
        np_ndarray_bool,
    )
    check(
        assert_type(other >= left, np_ndarray_bool),  # zuban: ignore[assert-type]
        np_ndarray_bool,
    )


def test_relops_numpy_sequence_bool(left: pd.Index[bool]) -> None:
    other = [np.bool_(True)] * 3
    check(assert_type(left < other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left <= other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left > other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left >= other, np_1darray_bool), np_1darray_bool)
    check(assert_type(other < left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other <= left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other > left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other >= left, np_1darray_bool), np_1darray_bool)


def test_relops_bool_sequences(left: pd.Index[bool]) -> None:
    values = (True, False, True)
    sequence: Sequence[bool] = list(values)
    mixed: list[bool | np.bool_] = [True, np.bool_(False), True]
    with pytest_warns_listlike_pandas4("tuple"):
        check(assert_type(left < values, np_1darray_bool), np_1darray_bool)
        check(assert_type(values < left, np_1darray_bool), np_1darray_bool)
    check(assert_type(left < sequence, np_1darray_bool), np_1darray_bool)
    check(assert_type(sequence < left, np_1darray_bool), np_1darray_bool)
    check(assert_type(left < mixed, np_1darray_bool), np_1darray_bool)
    check(assert_type(mixed < left, np_1darray_bool), np_1darray_bool)


def test_relops_py_scalar_bool(left: pd.Index[bool]) -> None:
    other = True
    check(assert_type(left < other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left <= other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left > other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left >= other, np_1darray_bool), np_1darray_bool)
    check(assert_type(other < left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other <= left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other > left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other >= left, np_1darray_bool), np_1darray_bool)


def test_relops_py_sequence_bool(left: pd.Index[bool]) -> None:
    values = [False, True, False]
    check(assert_type(left < values, np_1darray_bool), np_1darray_bool)
    check(assert_type(left <= values, np_1darray_bool), np_1darray_bool)
    check(assert_type(left > values, np_1darray_bool), np_1darray_bool)
    check(assert_type(left >= values, np_1darray_bool), np_1darray_bool)
    check(assert_type(values < left, np_1darray_bool), np_1darray_bool)
    check(assert_type(values <= left, np_1darray_bool), np_1darray_bool)
    check(assert_type(values > left, np_1darray_bool), np_1darray_bool)
    check(assert_type(values >= left, np_1darray_bool), np_1darray_bool)


def test_relops_numpy_array_bool(left: pd.Index[bool]) -> None:
    array = np.array([False, True, False], np.bool_)
    check(assert_type(left < array, np_1darray_bool), np_1darray_bool)
    check(assert_type(left <= array, np_1darray_bool), np_1darray_bool)
    check(assert_type(left > array, np_1darray_bool), np_1darray_bool)
    check(assert_type(left >= array, np_1darray_bool), np_1darray_bool)
    check(assert_type(array < left, np_ndarray_bool), np_ndarray_bool)
    check(assert_type(array <= left, np_ndarray_bool), np_ndarray_bool)
    check(assert_type(array > left, np_ndarray_bool), np_ndarray_bool)
    check(assert_type(array >= left, np_ndarray_bool), np_ndarray_bool)


def test_relops_pd_index_bool(left: pd.Index[bool]) -> None:
    other = pd.Index([False, True, False])
    check(assert_type(left < other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left <= other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left > other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left >= other, np_1darray_bool), np_1darray_bool)
    check(assert_type(other < left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other <= left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other > left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other >= left, np_1darray_bool), np_1darray_bool)


def test_relops_invalid_py_scalar_str(left: pd.Index[bool]) -> None:
    other = "x"
    if TYPE_CHECKING_INVALID_USAGE:
        _lt_left = left < other  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _le_left = left <= other  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _gt_left = left > other  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _ge_left = left >= other  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _lt_other = other < left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _le_other = other <= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _gt_other = other > left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _ge_other = other >= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]


def test_relops_invalid_py_sequence_str(left: pd.Index[bool]) -> None:
    values: list[str] = ["x", "y", "z"]
    if TYPE_CHECKING_INVALID_USAGE:
        _lt_left = left < values  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _le_left = left <= values  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _gt_left = left > values  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _ge_left = left >= values  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _lt_other = values < left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _le_other = values <= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _gt_other = values > left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _ge_other = values >= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]


def test_relops_invalid_numpy_array_str(left: pd.Index[bool]) -> None:
    other: np_ndarray_str = np.array(["x", "y", "z"], np.str_)
    if TYPE_CHECKING_INVALID_USAGE:
        left.__lt__(other)  # type: ignore[operator] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]
        left.__le__(other)  # type: ignore[operator] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]
        left.__gt__(other)  # type: ignore[operator] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]
        left.__ge__(other)  # type: ignore[operator] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]


def test_relops_invalid_pd_index_str(left: pd.Index[bool]) -> None:
    index: pd.Index[str] = pd.Index(["x", "y", "z"])
    if TYPE_CHECKING_INVALID_USAGE:
        _lt_left = left < index  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _le_left = left <= index  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _gt_left = left > index  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _ge_left = left >= index  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _lt_other = index < left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _le_other = index <= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _gt_other = index > left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _ge_other = index >= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
