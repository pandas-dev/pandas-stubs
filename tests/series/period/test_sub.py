"""Test module for subtraction operation on Series[Period]."""

from typing import assert_type

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import DtypeObj  # noqa: F401

from pandas._libs.tslibs.offsets import BaseOffset

from tests import check_series


def test_sub() -> None:
    """Test sub method for pd.Series[pd.Period]."""
    p = pd.Period("2012-1-1", freq="D")
    sr = pd.Series([pd.Period("2012-1-1", freq="D")])

    check_series(
        assert_type(sr - sr, "pd.Series[BaseOffset, DtypeObj]"),
        np.dtypes.ObjectDType,
        BaseOffset,
    )
    check_series(
        assert_type(p - sr, "pd.Series[BaseOffset, DtypeObj]"),
        np.dtypes.ObjectDType,
        BaseOffset,
    )
    check_series(
        assert_type(sr - p, "pd.Series[BaseOffset, DtypeObj]"),
        np.dtypes.ObjectDType,
        BaseOffset,
    )
    check_series(
        assert_type(sr.sub(p), "pd.Series[BaseOffset, DtypeObj]"),
        np.dtypes.ObjectDType,
        BaseOffset,
    )
    check_series(
        assert_type(sr.rsub(p), "pd.Series[BaseOffset, DtypeObj]"),
        np.dtypes.ObjectDType,
        BaseOffset,
    )
