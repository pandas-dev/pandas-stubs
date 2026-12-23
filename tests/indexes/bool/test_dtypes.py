from __future__ import annotations

from typing import assert_type

import numpy as np
import pandas as pd

from tests import check
from tests._typing import (
    np_1darray_bool,
)


def test_to_numpy() -> None:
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
