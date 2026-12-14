from __future__ import annotations

from typing import assert_type

import numpy as np
import pandas as pd

from tests import check
from tests._typing import (
    np_1darray,
    np_1darray_anyint,
    np_1darray_bool,
    np_1darray_float,
    np_1darray_intp,
    np_1darray_object,
)


def test_rangeindex_floordiv() -> None:
    ri = pd.RangeIndex(3)
    check(assert_type(ri // 2, "pd.Index[int]"), pd.Index)


def test_rangeindex_min_max() -> None:
    ri = pd.RangeIndex(3)
    check(assert_type(ri.min(), int), int)
    check(assert_type(ri.max(axis=0), int), int)


def test_rangeindex_equals() -> None:
    ri = pd.RangeIndex(3)
    check(assert_type(ri.equals(ri), bool), bool)


def test_rangeindex_tolist() -> None:
    ri = pd.RangeIndex.from_range(range(3))
    check(assert_type(ri.tolist(), list[int]), list[int])


def test_rangeindex_get_indexer() -> None:
    ri = pd.RangeIndex.from_range(range(3))
    check(assert_type(ri.get_indexer(ri), np_1darray_intp), np_1darray_intp)


def test_rangeindex_argsort() -> None:
    ri = pd.RangeIndex.from_range(range(3))
    check(assert_type(ri.argsort(), np_1darray_intp), np_1darray_intp)


def test_rangeindex_join() -> None:
    ri = pd.RangeIndex.from_range(range(3))
    check(assert_type(ri.join(ri), pd.Index), pd.Index)
    check(
        assert_type(
            ri.join(ri, return_indexers=True),
            tuple[pd.Index, np_1darray_intp | None, np_1darray_intp | None],
        ),
        tuple[pd.Index, np_1darray_intp | None, np_1darray_intp | None],
    )


def test_to_numpy() -> None:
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
    check(
        assert_type(r_idx.to_numpy(dtype=np.dtype("float64")), np_1darray[np.float64]),
        np_1darray[np.float64],
    )
    check(
        assert_type(r_idx.to_numpy(dtype="float64"), np_1darray_float),
        np_1darray,
        np.float64,
    )
    check(
        assert_type(r_idx.to_numpy(dtype=object), np_1darray_object),
        np_1darray_object,
        int,
    )
    check(
        assert_type(r_idx.to_numpy(dtype=bool), np_1darray_bool),
        np_1darray_bool,
        np.bool_,
    )
    check(
        assert_type(r_idx.to_numpy(dtype=int), np_1darray_anyint),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(r_idx.to_numpy(dtype=float), np_1darray_float),
        np_1darray,
        np.float64,
    )
