from __future__ import annotations

from typing import assert_type

import numpy as np
import pandas as pd

from tests import check
from tests._typing import (
    np_1darray,
    np_1darray_anyint,
    np_1darray_bool,
    np_1darray_bytes,
    np_1darray_complex,
    np_1darray_dt,
    np_1darray_float,
    np_1darray_int64,
    np_1darray_object,
    np_1darray_str,
    np_1darray_td,
)


def test_types_to_numpy() -> None:
    idx = pd.Index([1, 2])
    check(assert_type(idx.to_numpy(), np_1darray_anyint), np_1darray, np.integer)
    check(
        assert_type(idx.to_numpy(dtype="int", copy=True), np_1darray_anyint),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(idx.to_numpy(na_value=0), np_1darray_anyint),
        np_1darray,
        np.integer,
    )

    r_idx = pd.RangeIndex(2)
    check(assert_type(r_idx.to_numpy(), np_1darray_anyint), np_1darray, np.integer)
    check(
        assert_type(r_idx.to_numpy(na_value=0), np_1darray_anyint),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(r_idx.to_numpy(dtype="int", copy=True), np_1darray_anyint),
        np_1darray,
        dtype=np.integer,
    )
    check(
        assert_type(r_idx.to_numpy(dtype=np.int32), np_1darray_anyint),
        np_1darray,
        np.int32,
    )
    f_idx = pd.Index([2.3, 3.4])
    check(assert_type(f_idx.to_numpy(), np_1darray_float), np_1darray)
    check(assert_type(f_idx.to_numpy(dtype="f8"), np_1darray_float), np_1darray)
    check(
        assert_type(f_idx.to_numpy(dtype=np.float64), np_1darray_float),
        np_1darray,
        np.float64,
    )


def test_index_complex() -> None:
    c_idx = pd.Index([1.0 + 2j, 3.0 + 4j])
    check(
        assert_type(c_idx.to_numpy(), np_1darray_complex),
        np_1darray,
        np.complexfloating,
    )
    check(
        assert_type(c_idx.to_numpy(dtype="complex128"), np_1darray_complex),
        np_1darray,
        np.complexfloating,
    )
    check(
        assert_type(c_idx.to_numpy(na_value=1 + 1j), np_1darray_complex),
        np_1darray,
        np.complexfloating,
    )


def test_index_bool() -> None:
    b_idx = pd.Index([True, False])
    check(assert_type(b_idx.to_numpy(), np_1darray_bool), np_1darray_bool, np.bool_)
    check(
        assert_type(b_idx.to_numpy(dtype="bool"), np_1darray_bool),
        np_1darray_bool,
        np.bool_,
    )
    check(
        assert_type(b_idx.to_numpy(na_value=False), np_1darray_bool),
        np_1darray_bool,
        np.bool_,
    )


def test_index_str() -> None:
    s_idx = pd.Index(["a", "b"])
    check(assert_type(s_idx.to_numpy(), np_1darray_object), np_1darray_object, str)
    check(
        assert_type(s_idx.to_numpy(dtype="str_"), np_1darray_str),
        np_1darray,
        np.str_,
    )
    check(  # <U1, not str_
        assert_type(s_idx.to_numpy(dtype="str", copy=True), np_1darray), np_1darray
    )
    check(
        assert_type(s_idx.to_numpy(na_value="x"), np_1darray_object),
        np_1darray_object,
        str,
    )


def test_index_bytes() -> None:
    b_idx = pd.Index([b"a", b"b"])
    # the index is backed by an object array at runtime, so only the element
    # type is checked
    check(assert_type(b_idx.to_numpy(), np_1darray_bytes), np_1darray, bytes)
    check(
        assert_type(b_idx.to_numpy(dtype="bytes"), np_1darray_bytes),
        np_1darray,
        np.bytes_,
    )
    check(
        assert_type(b_idx.to_numpy(na_value=b"x"), np_1darray_bytes),
        np_1darray,
        bytes,
    )


def test_datetime_index() -> None:
    dt_idx = pd.date_range("2025-01-01", periods=3)
    check(assert_type(dt_idx.to_numpy(), np_1darray_dt), np_1darray, np.datetime64)
    check(
        assert_type(dt_idx.to_numpy(na_value=pd.Timestamp(1)), np_1darray_dt),
        np_1darray,
        np.datetime64,
    )
    check(
        assert_type(dt_idx.to_numpy(dtype=np.int64), np_1darray_int64),
        np_1darray_int64,
        np.int64,
    )
    check(
        assert_type(dt_idx.to_numpy(dtype="int", copy=True), np_1darray),
        np_1darray,
        dtype=np.integer,
    )


def test_timedelta_index() -> None:
    td_idx = pd.timedelta_range("1 second", periods=3)
    check(assert_type(td_idx.to_numpy(), np_1darray_td), np_1darray, np.timedelta64)
    check(
        assert_type(td_idx.to_numpy(na_value=pd.Timedelta(0)), np_1darray_td),
        np_1darray,
        np.timedelta64,
    )
    check(
        assert_type(td_idx.to_numpy(dtype=np.int64), np_1darray_int64),
        np_1darray_int64,
        np.int64,
    )
    check(
        assert_type(td_idx.to_numpy(dtype="int", copy=True), np_1darray),
        np_1darray,
        dtype=np.integer,
    )


def test_period_index() -> None:
    p_idx = pd.period_range("2025-01-01", periods=3, freq="D")
    check(
        assert_type(p_idx.to_numpy(), np_1darray_object),
        np_1darray_object,
        pd.Period,
    )
    check(
        assert_type(p_idx.to_numpy(na_value=pd.Timestamp(1)), np_1darray_object),
        np_1darray_object,
        pd.Period,
    )
    check(
        assert_type(p_idx.to_numpy(dtype=np.int64), np_1darray_int64),
        np_1darray_int64,
        np.int64,
    )
    check(
        assert_type(p_idx.to_numpy(dtype="int", copy=True), np_1darray),
        np_1darray,
        dtype=np.integer,
    )


def test_interval_index() -> None:
    i_idx = pd.interval_range(0, 3)
    check(
        assert_type(i_idx.to_numpy(), np_1darray_object),
        np_1darray_object,
        pd.Interval,
    )
    check(
        assert_type(i_idx.to_numpy(na_value=pd.Timedelta(days=1)), np_1darray_object),
        np_1darray_object,
        pd.Interval,
    )
    # |S21, not bytes_
    check(assert_type(i_idx.to_numpy(dtype=np.bytes_), np_1darray), np_1darray)
