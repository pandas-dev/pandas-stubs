from typing import assert_type

import numpy as np
import pandas as pd

from tests import check


def test_divmod() -> None:
    s = pd.Series([7, 8, 9])
    s2 = pd.Series([2, 3, 4])

    check(
        assert_type(divmod(s, 2), "tuple[pd.Series[int], pd.Series[int]]"),
        tuple,
        pd.Series,
    )
    check(
        assert_type(s.divmod(2), "tuple[pd.Series[int], pd.Series[int]]"),
        tuple,
        pd.Series,
    )
    check(
        assert_type(
            s.divmod(s2, fill_value=0), "tuple[pd.Series[int], pd.Series[int]]"
        ),
        tuple,
        pd.Series,
    )

    quotient, remainder = s.divmod(2)
    check(assert_type(quotient, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(remainder, "pd.Series[int]"), pd.Series, np.integer)


def test_rdivmod() -> None:
    s = pd.Series([7, 8, 9])
    s2 = pd.Series([20, 30, 40])

    check(
        assert_type(divmod(20, s), "tuple[pd.Series[int], pd.Series[int]]"),
        tuple,
        pd.Series,
    )
    check(
        assert_type(s.rdivmod(20), "tuple[pd.Series[int], pd.Series[int]]"),
        tuple,
        pd.Series,
    )
    check(
        assert_type(
            s.rdivmod(s2, fill_value=0), "tuple[pd.Series[int], pd.Series[int]]"
        ),
        tuple,
        pd.Series,
    )
