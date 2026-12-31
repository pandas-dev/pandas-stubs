from __future__ import annotations

from typing import assert_type

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import DtypeObj  # noqa: F401

from tests import check_series


def test_relops_ordered_categorical() -> None:
    left = pd.Series(pd.Categorical(["a", "b"], categories=["a", "b"], ordered=True))
    other = left.copy()

    check_series(
        assert_type(left < "b", "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left <= "b", "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left > "b", "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left >= "b", "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )

    check_series(
        assert_type(left < other, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left <= other, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left > other, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left >= other, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )

    check_series(
        assert_type(left.lt("b"), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left.le("b"), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left.gt("b"), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left.ge("b"), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )

    check_series(
        assert_type(left.lt(other), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left.le(other), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left.gt(other), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left.ge(other), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
