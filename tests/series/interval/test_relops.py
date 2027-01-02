from __future__ import annotations

from typing import assert_type

import numpy as np
import pandas as pd
import pytest

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
)


@pytest.fixture
def left() -> pd.Series[pd.Interval[int]]:
    """Left operand"""
    lo = pd.Series(pd.IntervalIndex.from_breaks([0, 1, 2]))
    return check(assert_type(lo, "pd.Series[pd.Interval[int]]"), pd.Series, pd.Interval)


def test_relops_pd_scalar(left: pd.Series[pd.Interval[int]]) -> None:
    scalar = pd.Interval(0, 1)

    check(assert_type(left < scalar, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left <= scalar, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left > scalar, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left >= scalar, "pd.Series[bool]"), pd.Series, np.bool_)

    check(assert_type(scalar < left, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(scalar <= left, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(scalar > left, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(scalar >= left, "pd.Series[bool]"), pd.Series, np.bool_)

    check(assert_type(left.lt(scalar), "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left.le(scalar), "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left.gt(scalar), "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left.ge(scalar), "pd.Series[bool]"), pd.Series, np.bool_)


def test_relops_py_sequence(left: pd.Series[pd.Interval[int]]) -> None:
    seq = [pd.Interval(0, 1), pd.Interval(1, 2)]

    check(assert_type(left < seq, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left <= seq, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left > seq, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left >= seq, "pd.Series[bool]"), pd.Series, np.bool_)

    check(assert_type(left.lt(seq), "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left.le(seq), "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left.gt(seq), "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left.ge(seq), "pd.Series[bool]"), pd.Series, np.bool_)


def test_relops_pd_index(left: pd.Series[pd.Interval[int]]) -> None:
    index = pd.IntervalIndex(left.to_list())

    check(assert_type(left < index, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left <= index, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left > index, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left >= index, "pd.Series[bool]"), pd.Series, np.bool_)

    check(assert_type(index < left, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(index <= left, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(index > left, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(index >= left, "pd.Series[bool]"), pd.Series, np.bool_)

    check(assert_type(left.lt(index), "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left.le(index), "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left.gt(index), "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left.ge(index), "pd.Series[bool]"), pd.Series, np.bool_)


def test_relops_pd_series(left: pd.Series[pd.Interval[int]]) -> None:
    other = left.copy()

    check(assert_type(left < other, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left <= other, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left > other, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left >= other, "pd.Series[bool]"), pd.Series, np.bool_)

    check(assert_type(other < left, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(other <= left, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(other > left, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(other >= left, "pd.Series[bool]"), pd.Series, np.bool_)

    check(assert_type(left.lt(other), "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left.le(other), "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left.gt(other), "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(left.ge(other), "pd.Series[bool]"), pd.Series, np.bool_)


def test_relops_invalid_py_scalar(left: pd.Series[pd.Interval[int]]) -> None:
    scalar = 1

    if TYPE_CHECKING_INVALID_USAGE:
        _lt = left < scalar  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator] # zuban: ignore[operator]
        _le = left <= scalar  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator] # zuban: ignore[operator]
        _gt = left > scalar  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator] # zuban: ignore[operator]
        _ge = left >= scalar  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator] # zuban: ignore[operator]
        _rlt = scalar < left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator] # zuban: ignore[operator]
        _rle = scalar <= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator] # zuban: ignore[operator]
        _rgt = scalar > left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator] # zuban: ignore[operator]
        _rge = scalar >= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator] # zuban: ignore[operator]
        left.lt(scalar)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]
        left.le(scalar)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]
        left.gt(scalar)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]
        left.ge(scalar)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]


def test_relops_invalid_py_sequence(left: pd.Series[pd.Interval[int]]) -> None:
    seq = [0, 1]

    if TYPE_CHECKING_INVALID_USAGE:
        _lt = left < seq  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator] # zuban: ignore[operator]
        _le = left <= seq  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator] # zuban: ignore[operator]
        _gt = left > seq  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator] # zuban: ignore[operator]
        _ge = left >= seq  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator] # zuban: ignore[operator]
        left.lt(seq)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]
        left.le(seq)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]
        left.gt(seq)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]
        left.ge(seq)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]


def test_relops_invalid_pd_index(left: pd.Series[pd.Interval[int]]) -> None:
    index = pd.Index([0, 1])

    if TYPE_CHECKING_INVALID_USAGE:
        _lt = left < index  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator] # zuban: ignore[operator]
        _le = left <= index  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator] # zuban: ignore[operator]
        _gt = left > index  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator] # zuban: ignore[operator]
        _ge = left >= index  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator] # zuban: ignore[operator]
        left.lt(index)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]
        left.le(index)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]
        left.gt(index)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]
        left.ge(index)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]


def test_relops_invalid_pd_series(left: pd.Series[pd.Interval[int]]) -> None:
    other = pd.Series([0, 1])

    if TYPE_CHECKING_INVALID_USAGE:
        _lt = left < other  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator] # zuban: ignore[operator]
        _le = left <= other  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator] # zuban: ignore[operator]
        _gt = left > other  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator] # zuban: ignore[operator]
        _ge = left >= other  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator] # zuban: ignore[operator]
        left.lt(other)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]
        left.le(other)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]
        left.gt(other)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]
        left.ge(other)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]
