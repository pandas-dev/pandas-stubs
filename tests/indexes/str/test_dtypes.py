from __future__ import annotations

from typing import assert_type

import numpy as np
import pandas as pd

from tests import check
from tests._typing import (
    np_1darray,
    np_1darray_object,
    np_1darray_str,
)


def test_to_numpy() -> None:
    s_idx = pd.Index(["a", "b"])
    check(assert_type(s_idx.to_numpy(), np_1darray_object), np_1darray_object, str)
    check(
        assert_type(s_idx.to_numpy(dtype="str_"), np_1darray_str),
        np_1darray,
        np.str_,
    )
    check(
        assert_type(s_idx.to_numpy(dtype="str", copy=True), np_1darray_str),
        np_1darray,
        np.str_,
    )
    check(
        assert_type(s_idx.to_numpy(na_value="x"), np_1darray_object),
        np_1darray_object,
        str,
    )
