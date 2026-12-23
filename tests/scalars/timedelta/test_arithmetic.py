"""Test file for arithmetic method on Timedelta objects."""

from datetime import timedelta
from typing import assert_type

import numpy as np
import pandas as pd

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
)
from tests._typing import np_1darray_bool


def test_mul() -> None:
    """Test checking that pd.Timedelta * int / float."""
    a = pd.Timedelta("1 day")
    b = True
    c = 1.0
    d = 5
    e = 1 + 3.0j

    check(assert_type(a * c, pd.Timedelta), pd.Timedelta)
    check(assert_type(c * a, pd.Timedelta), pd.Timedelta)
    check(assert_type(a * d, pd.Timedelta), pd.Timedelta)
    check(assert_type(d * a, pd.Timedelta), pd.Timedelta)

    if TYPE_CHECKING_INVALID_USAGE:
        # pd.Timedelta * bool is not allowed, see GH1418
        _0 = a * b  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _1 = b * a  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _2 = a * e  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _3 = e * a  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]


def test_index() -> None:
    """Test that pd.Index gives the result of pd.Timedelta <op> pd.Index"""
    # GH 2023
    td = pd.Timedelta(days=1)
    i, f = pd.Index([1, 2]), pd.Index([1.5, 2.5])
    d = pd.Index([pd.Timedelta(days=1), pd.Timedelta(days=2)])

    check(assert_type(td - d, pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)

    check(assert_type(td // i, pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)
    check(assert_type(td // f, pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)
    check(assert_type(td // d, "pd.Index[int]"), pd.Index, np.integer)

    check(assert_type(td % i, pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)
    check(assert_type(td % f, pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)
    check(assert_type(td % d, pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)

    check(assert_type(td < d, np_1darray_bool), np_1darray_bool)
    check(assert_type(td <= d, np_1darray_bool), np_1darray_bool)
    check(assert_type(td > d, np_1darray_bool), np_1darray_bool)
    check(assert_type(td >= d, np_1darray_bool), np_1darray_bool)


def test_series() -> None:
    """Test that pd.Series gives the result of pd.Timedelta <op> pd.Series"""
    # GH 2023
    td = pd.Timedelta(days=1)
    i, f = pd.Series([1, 2]), pd.Series([1.5, 2.5])
    d = pd.Series([pd.Timedelta(days=1), pd.Timedelta(days=2)])

    check(assert_type(td - d, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)

    check(assert_type(td // i, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)
    check(assert_type(td // f, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)
    check(assert_type(td // d, "pd.Series[int]"), pd.Series, np.integer)

    check(assert_type(td % i, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)
    check(assert_type(td % f, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)
    check(assert_type(td % d, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)

    check(assert_type(td < d, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(td <= d, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(td > d, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(td >= d, "pd.Series[bool]"), pd.Series, np.bool_)


def test_mod_timedelta_scalars() -> None:
    """Test timedelta and np.timedelta64 % pd.Index and pd.Series"""
    # GH 2023
    s, a = timedelta(days=1), np.timedelta64(1, "D")
    idx = pd.Index([1, 2])
    ser = pd.Series([1, 2])

    check(assert_type(s % idx, pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)
    check(assert_type(a % idx, pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)
    check(assert_type(s % ser, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)
    check(assert_type(a % ser, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)
