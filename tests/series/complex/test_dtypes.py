from __future__ import annotations

import platform
from typing import (
    TYPE_CHECKING,
    assert_type,
)

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import DtypeObj  # noqa: F401
import pytest

from tests import check_series
from tests._typing import ComplexDtypeArg
from tests.dtypes import ASTYPE_COMPLEX_ARGS


@pytest.mark.parametrize("cast_arg, target_type", ASTYPE_COMPLEX_ARGS.items(), ids=repr)
def test_astype_complex(cast_arg: ComplexDtypeArg, target_type: type) -> None:
    s = pd.Series([1, 2, 3])

    if platform.system() == "Windows" and cast_arg in ("c32", "complex256"):
        with pytest.raises(TypeError):
            s.astype(cast_arg)
        pytest.skip("Windows does not support complex256")

    if (
        platform.system() == "Darwin"
        and platform.processor() == "arm"
        and cast_arg in ("c32", "complex256")
    ):
        with pytest.raises(TypeError):
            s.astype(cast_arg)
        pytest.skip("MacOS arm does not support complex256")

    check_series(s.astype(cast_arg), pd.api.types.pandas_dtype(cast_arg), target_type)

    if TYPE_CHECKING:
        assert_type(s.astype(complex), "pd.Series[complex, DtypeObj]")
        assert_type(s.astype("complex"), "pd.Series[complex, DtypeObj]")
        # numpy complex64
        assert_type(s.astype(np.csingle), "pd.Series[complex, DtypeObj]")
        assert_type(s.astype("csingle"), "pd.Series[complex, DtypeObj]")
        assert_type(s.astype("complex64"), "pd.Series[complex, DtypeObj]")
        assert_type(s.astype("F"), "pd.Series[complex, DtypeObj]")
        assert_type(s.astype("c8"), "pd.Series[complex, DtypeObj]")
        # numpy complex128
        assert_type(s.astype(np.cdouble), "pd.Series[complex, DtypeObj]")
        assert_type(s.astype("cdouble"), "pd.Series[complex, DtypeObj]")
        assert_type(s.astype("complex128"), "pd.Series[complex, DtypeObj]")
        assert_type(s.astype("D"), "pd.Series[complex, DtypeObj]")
        assert_type(s.astype("c16"), "pd.Series[complex, DtypeObj]")
        # numpy complex256
        assert_type(s.astype(np.clongdouble), "pd.Series[complex, DtypeObj]")
        assert_type(s.astype("clongdouble"), "pd.Series[complex, DtypeObj]")
        assert_type(s.astype("complex256"), "pd.Series[complex, DtypeObj]")
        assert_type(s.astype("G"), "pd.Series[complex, DtypeObj]")
        assert_type(s.astype("c32"), "pd.Series[complex, DtypeObj]")
