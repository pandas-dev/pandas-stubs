from __future__ import annotations

from typing import assert_type

import numpy as np
import pandas as pd
import pytest

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
)
from tests._typing import np_1darray_bool


@pytest.fixture
def left() -> pd.PeriodIndex:
    """Left operand"""
    lo = pd.period_range("2020-01", periods=2, freq="M")
    return check(assert_type(lo, pd.PeriodIndex), pd.PeriodIndex, pd.Period)


def test_relops_pd_scalar(left: pd.PeriodIndex) -> None:
    """Test pd.PeriodIndex <comparison> pd.Period"""
    period = pd.Period("2020-01", freq="M")

    check(assert_type(left < period, np_1darray_bool), np_1darray_bool)
    check(assert_type(left <= period, np_1darray_bool), np_1darray_bool)
    check(assert_type(left > period, np_1darray_bool), np_1darray_bool)
    check(assert_type(left >= period, np_1darray_bool), np_1darray_bool)

    check(assert_type(period < left, np_1darray_bool), np_1darray_bool)
    check(assert_type(period <= left, np_1darray_bool), np_1darray_bool)
    check(assert_type(period > left, np_1darray_bool), np_1darray_bool)
    check(assert_type(period >= left, np_1darray_bool), np_1darray_bool)


def test_relops_pd_index(left: pd.PeriodIndex) -> None:
    """Test pd.PeriodIndex <comparison> pd.PeriodIndex"""
    other = left.copy()

    check(assert_type(left < other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left <= other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left > other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left >= other, np_1darray_bool), np_1darray_bool)

    check(assert_type(other < left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other <= left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other > left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other >= left, np_1darray_bool), np_1darray_bool)


def test_relops_invalid_py_scalar(left: pd.PeriodIndex) -> None:
    """Test invalid pd.PeriodIndex <comparison> int"""
    if TYPE_CHECKING_INVALID_USAGE:
        _lt_i = left < 1  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _le_i = left <= 1  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _gt_i = left > 1  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _ge_i = left >= 1  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]

        _i_lt = 1 < left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _i_le = 1 <= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _i_gt = 1 > left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _i_ge = 1 >= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]


def test_relops_invalid_pd_scalar(left: pd.PeriodIndex) -> None:
    """Test invalid pd.PeriodIndex <comparison> pd.Timestamp"""
    timestamp = pd.Timestamp("2020-01-01")

    if TYPE_CHECKING_INVALID_USAGE:
        _lt_ts = left < timestamp  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _le_ts = left <= timestamp  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _gt_ts = left > timestamp  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _ge_ts = left >= timestamp  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]

        _ts_lt = timestamp < left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _ts_le = timestamp <= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _ts_gt = timestamp > left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _ts_ge = timestamp >= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]


def test_relops_invalid_py_sequence(left: pd.PeriodIndex) -> None:
    """Test invalid pd.PeriodIndex <comparison> sequence of pd.Timestamp"""
    timestamps = [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-02-01")]

    if TYPE_CHECKING_INVALID_USAGE:
        _lt_tsseq = left < timestamps  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _le_tsseq = left <= timestamps  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _gt_tsseq = left > timestamps  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _ge_tsseq = left >= timestamps  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]

        _tsseq_lt = timestamps < left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _tsseq_le = timestamps <= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _tsseq_gt = timestamps > left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _tsseq_ge = timestamps >= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]


def test_relops_invalid_numpy_array(left: pd.PeriodIndex) -> None:
    """Test invalid pd.PeriodIndex <comparison> numpy datetime64 array"""
    timestamps = np.array(["2020-01-01", "2020-02-01"], np.datetime64)

    if TYPE_CHECKING_INVALID_USAGE:
        left.__lt__(timestamps)  # type: ignore[operator] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]
        left.__le__(timestamps)  # type: ignore[operator] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]
        left.__gt__(timestamps)  # type: ignore[operator] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]
        left.__ge__(timestamps)  # type: ignore[operator] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]


def test_relops_invalid_pd_index(left: pd.PeriodIndex) -> None:
    """Test invalid pd.PeriodIndex <comparison> pd.DatetimeIndex"""
    timestamps = pd.date_range("2020-01-01", periods=2)

    if TYPE_CHECKING_INVALID_USAGE:
        _lt_dti = left < timestamps  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _le_dti = left <= timestamps  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _gt_dti = left > timestamps  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _ge_dti = left >= timestamps  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]

        _dti_lt = timestamps < left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _dti_le = timestamps <= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _dti_gt = timestamps > left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _dti_ge = timestamps >= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]


def test_relops_invalid_pd_series(left: pd.PeriodIndex) -> None:
    """Test invalid pd.PeriodIndex <comparison> pd.Series[pd.Timestamp]"""
    timestamps = pd.Series(pd.date_range("2020-01-01", periods=2))

    if TYPE_CHECKING_INVALID_USAGE:
        _lt_sts = left < timestamps  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _le_sts = left <= timestamps  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _gt_sts = left > timestamps  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _ge_sts = left >= timestamps  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]

        _sts_lt = timestamps < left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _sts_le = timestamps <= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _sts_gt = timestamps > left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _sts_ge = timestamps >= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
