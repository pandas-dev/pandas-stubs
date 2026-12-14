from __future__ import annotations

from typing import assert_type

import numpy as np
import pandas as pd

from tests import check
from tests._typing import (
    np_1darray,
    np_1darray_int64,
    np_1darray_td,
)


def test_to_numpy() -> None:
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
