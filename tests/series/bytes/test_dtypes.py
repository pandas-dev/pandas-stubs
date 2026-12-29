from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    assert_type,
)

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import DtypeObj  # noqa: F401
import pytest

from tests import check_series
from tests._typing import BytesDtypeArg
from tests.dtypes import ASTYPE_BYTES_ARGS


@pytest.mark.parametrize("cast_arg, target_type", ASTYPE_BYTES_ARGS.items(), ids=repr)
def test_astype_bytes(cast_arg: BytesDtypeArg, target_type: type) -> None:
    s = pd.Series(["a", "b"])
    check_series(
        s.astype(cast_arg), type(pd.api.types.pandas_dtype(cast_arg)), target_type
    )

    if TYPE_CHECKING:
        # python bytes
        assert_type(s.astype(bytes), "pd.Series[bytes, DtypeObj]")
        assert_type(s.astype("bytes"), "pd.Series[bytes, DtypeObj]")
        # numpy bytes
        assert_type(s.astype(np.bytes_), "pd.Series[bytes, DtypeObj]")
        assert_type(s.astype("bytes_"), "pd.Series[bytes, DtypeObj]")
        assert_type(s.astype("S"), "pd.Series[bytes, DtypeObj]")
        # pyarrow bytes
        assert_type(s.astype("binary[pyarrow]"), "pd.Series[bytes, DtypeObj]")
