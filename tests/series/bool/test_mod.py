from datetime import timedelta
from typing import assert_type

import numpy as np
import pandas as pd
import pytest

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
)


@pytest.fixture
def left() -> "pd.Series[bool]":
    """Left operand"""
    lo = pd.Series([True, False, True])
    return check(assert_type(lo, "pd.Series[bool]"), pd.Series, np.bool_)


def test_mod_timedelta_scalar(left: "pd.Series[bool]") -> None:
    """Test timedelta scalars % pd.Series[bool]"""
    # GH 2023
    s, a, d = timedelta(days=1), np.timedelta64(1, "D"), pd.Timedelta(days=1)

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = s % left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _1 = a % left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _2 = d % left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
