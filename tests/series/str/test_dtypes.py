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
from tests._typing import StrDtypeArg
from tests.dtypes import ASTYPE_STRING_ARGS


@pytest.mark.parametrize("cast_arg, target_type", ASTYPE_STRING_ARGS.items(), ids=repr)
def test_astype_string(cast_arg: StrDtypeArg, target_type: type) -> None:
    s = pd.Series(["a", "b"])
    expected_dtype = pd.api.types.pandas_dtype(cast_arg)
    if isinstance(expected_dtype, np.dtypes.StrDType):
        expected_dtype = np.dtype(object)
    check_series(s.astype(cast_arg), expected_dtype, target_type)

    if TYPE_CHECKING:
        # python string
        assert_type(s.astype(str), "pd.Series[str, DtypeObj]")
        assert_type(s.astype("str"), "pd.Series[str, DtypeObj]")
        # pandas string
        assert_type(s.astype(pd.StringDtype()), "pd.Series[str, DtypeObj]")
        assert_type(s.astype("string"), "pd.Series[str, DtypeObj]")
        # numpy string
        assert_type(s.astype(np.str_), "pd.Series[str, DtypeObj]")
        assert_type(s.astype("str_"), "pd.Series[str, DtypeObj]")
        assert_type(s.astype("unicode"), "pd.Series[str, DtypeObj]")
        assert_type(s.astype("U"), "pd.Series[str, DtypeObj]")
        # pyarrow string
        assert_type(s.astype("string[pyarrow]"), "pd.Series[str, DtypeObj]")
