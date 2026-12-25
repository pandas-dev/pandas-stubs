from __future__ import annotations

from typing import assert_type

import numpy as np
import pandas as pd

from tests import check
from tests._typing import (
    np_1darray,
    np_1darray_object,
)


def test_to_numpy() -> None:
    i_idx = pd.interval_range(0, 3)
    check(
        assert_type(i_idx.to_numpy(), np_1darray_object),
        np_1darray_object,
        pd.Interval,
    )
    # |S6, not bytes_
    check(assert_type(i_idx.to_numpy(dtype=np.bytes_), np_1darray), np_1darray)
    check(assert_type(i_idx.to_numpy(dtype="bytes", copy=True), np_1darray), np_1darray)
    check(
        assert_type(i_idx.to_numpy(na_value=pd.Timedelta(days=1)), np_1darray_object),
        np_1darray_object,
        pd.Interval,
    )
