from __future__ import annotations

from typing import assert_type

import numpy as np
import pandas as pd

from tests import check
from tests._typing import (
    np_1darray,
    np_1darray_int64,
    np_1darray_object,
)


def test_to_numpy() -> None:
    p_idx = pd.period_range("2025-01-01", periods=3, freq="D")
    check(
        assert_type(p_idx.to_numpy(), np_1darray_object),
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

    check(
        assert_type(p_idx.to_numpy(na_value=pd.Timestamp(1)), np_1darray_object),
        np_1darray_object,
        pd.Period,
    )
