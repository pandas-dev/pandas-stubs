from typing import assert_type

import numpy as np
import pandas as pd

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
)


def test_types_clip() -> None:
    """Test different overloads of Series.clip GH984."""
    s = pd.Series([-10, 2, 3, 10])
    lower = pd.Series([-10, -10, -3, -10])
    upper = pd.Series([50, 52, 53, 51])
    check(
        assert_type(s.clip(lower=None, upper=None), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(s.clip(lower=0, upper=5), "pd.Series[int]"), pd.Series, np.integer
    )
    check(
        assert_type(s.clip(lower=0, upper=None), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(s.clip(lower=None, upper=5), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(s.clip(lower=None, upper=None, inplace=True), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(s.clip(lower=0, upper=5, inplace=True), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(s.clip(lower=0, upper=None, inplace=True), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(s.clip(lower=None, upper=None, inplace=True), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(s.clip(lower=None, upper=5, inplace=True), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(s.clip(lower=lower, upper=upper), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(s.clip(lower=lower, upper=upper, axis=0), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(s.clip(lower=lower, upper=upper, axis="index"), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(s.clip(lower=lower, upper=upper, inplace=True), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(
            s.clip(lower=lower, upper=upper, axis=0, inplace=True), "pd.Series[int]"
        ),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(
            s.clip(lower=lower, upper=upper, axis="index", inplace=True),
            "pd.Series[int]",
        ),
        pd.Series,
        np.integer,
    )

    # without lower
    check(assert_type(s.clip(upper=None), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(s.clip(upper=5), "pd.Series[int]"), pd.Series, np.integer)
    check(
        assert_type(s.clip(upper=None, inplace=True), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(s.clip(upper=5, inplace=True), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(assert_type(s.clip(upper=upper), "pd.Series[int]"), pd.Series, np.integer)
    check(
        assert_type(s.clip(upper=upper, axis=0), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(s.clip(upper=upper, axis="index"), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(s.clip(upper=upper, inplace=True), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(s.clip(upper=upper, axis=0, inplace=True), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(s.clip(upper=upper, axis="index", inplace=True), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )

    # without upper
    check(assert_type(s.clip(lower=None), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(s.clip(lower=0), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(s.clip(lower=None), "pd.Series[int]"), pd.Series, np.integer)
    check(
        assert_type(s.clip(lower=None, inplace=True), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(s.clip(lower=0, inplace=True), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(s.clip(lower=None, inplace=True), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(assert_type(s.clip(lower=lower), "pd.Series[int]"), pd.Series, np.integer)
    check(
        assert_type(s.clip(lower=lower, axis=0), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(s.clip(lower=lower, axis="index"), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(s.clip(lower=lower, inplace=True), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(s.clip(lower=lower, axis=0, inplace=True), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(s.clip(lower=lower, axis="index", inplace=True), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        s.clip(lower=lower, axis=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        s.clip(lower=lower, axis="column")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_AnyArrayLike_and_clip() -> None:
    ser = pd.Series([1, 2, 3])
    s1 = ser.clip(lower=ser)
    s2 = ser.clip(upper=ser)
    check(assert_type(s1, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(s2, "pd.Series[int]"), pd.Series, np.integer)
