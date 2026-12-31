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
def left() -> "pd.Index[bool]":
    """Left operand"""
    lo = pd.Index([True, False, True])
    return check(assert_type(lo, "pd.Index[bool]"), pd.Index, np.bool_)


def test_mod_timedelta_scalar(left: "pd.Index[bool]") -> None:
    """Test timedelta scalars % pd.Index[bool]"""
    # GH 2023
    s, a, d = timedelta(days=1), np.timedelta64(1, "D"), pd.Timedelta(days=1)

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = s % left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _1 = a % left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _2 = d % left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]


def test_mod_timedelta_sequence(left: "pd.Index[bool]") -> None:
    """Test sequences of timedelta scalars % pd.Index[bool]"""
    # GH 2023
    s = [timedelta(days=d) for d in (1, 2, 3)]
    a = [np.timedelta64(d, "D") for d in (1, 2, 3)]
    d = [pd.Timedelta(days=d) for d in (1, 2, 3)]

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = s % left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _1 = a % left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _2 = d % left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
