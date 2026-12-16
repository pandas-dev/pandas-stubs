from __future__ import annotations

from typing import assert_type

import numpy as np
import pandas as pd

from tests import check
from tests._typing import (
    np_1darray,
    np_1darray_dt,
    np_1darray_int64,
)


def test_to_numpy() -> None:
    dt_idx = pd.date_range("2025-01-01", periods=3)
    check(assert_type(dt_idx.to_numpy(), np_1darray_dt), np_1darray, np.datetime64)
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

    # all the strings in NumpyTimestampDtypeArg
    check(
        assert_type(dt_idx.to_numpy(dtype="datetime64[s]"), np_1darray_dt),
        np_1darray,
        np.datetime64,
    )
    check(
        assert_type(dt_idx.to_numpy(dtype="datetime64[ms]"), np_1darray_dt),
        np_1darray,
        np.datetime64,
    )
    check(
        assert_type(dt_idx.to_numpy(dtype="datetime64[us]"), np_1darray_dt),
        np_1darray,
        np.datetime64,
    )
    check(
        assert_type(dt_idx.to_numpy(dtype="datetime64[ns]"), np_1darray_dt),
        np_1darray,
        np.datetime64,
    )
    check(
        assert_type(dt_idx.to_numpy(dtype="M8[s]"), np_1darray_dt),
        np_1darray,
        np.datetime64,
    )
    check(
        assert_type(dt_idx.to_numpy(dtype="M8[ms]"), np_1darray_dt),
        np_1darray,
        np.datetime64,
    )
    check(
        assert_type(dt_idx.to_numpy(dtype="M8[us]"), np_1darray_dt),
        np_1darray,
        np.datetime64,
    )
    check(
        assert_type(dt_idx.to_numpy(dtype="M8[ns]"), np_1darray_dt),
        np_1darray,
        np.datetime64,
    )
    check(
        assert_type(dt_idx.to_numpy(dtype="<M8[s]"), np_1darray_dt),
        np_1darray,
        np.datetime64,
    )
    check(
        assert_type(dt_idx.to_numpy(dtype="<M8[ms]"), np_1darray_dt),
        np_1darray,
        np.datetime64,
    )
    check(
        assert_type(dt_idx.to_numpy(dtype="<M8[us]"), np_1darray_dt),
        np_1darray,
        np.datetime64,
    )
    check(
        assert_type(dt_idx.to_numpy(dtype="<M8[ns]"), np_1darray_dt),
        np_1darray,
        np.datetime64,
    )

    check(
        assert_type(dt_idx.to_numpy(na_value=pd.Timestamp(1)), np_1darray_dt),
        np_1darray,
        np.datetime64,
    )
