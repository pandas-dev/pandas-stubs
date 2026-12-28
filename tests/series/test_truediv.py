from datetime import (
    datetime,
    timedelta,
)
from pathlib import Path
from typing import (
    Any,
    Never,
    assert_type,
)

import numpy as np
import pandas as pd
import pytest

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
)
from tests._typing import np_ndarray


@pytest.fixture
def left_i() -> pd.Series:
    """Left operand"""
    lo = pd.DataFrame({"a": [1, 2, 3]})["a"]
    return check(assert_type(lo, pd.Series), pd.Series, np.integer)


@pytest.fixture
def left_td() -> pd.Series:
    """Left operand"""
    lo = pd.DataFrame({"a": [timedelta(hours=h, minutes=1) for h in range(3)]})["a"]
    return check(assert_type(lo, pd.Series), pd.Series, pd.Timedelta)


def test_truediv_py_scalar(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) / Python native scalars"""
    b, i, f, c = True, 1, 1.0, 1j
    s, d = datetime(2025, 11, 5), timedelta(seconds=1)

    check(assert_type(left_i / b, pd.Series), pd.Series)
    check(assert_type(left_i / i, pd.Series), pd.Series)
    check(assert_type(left_i / f, pd.Series), pd.Series)
    check(assert_type(left_i / c, pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        _04 = left_i / s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _05 = left_i / d  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]

    check(assert_type(b / left_i, pd.Series), pd.Series)
    check(assert_type(i / left_i, pd.Series), pd.Series)
    check(assert_type(f / left_i, pd.Series), pd.Series)
    check(assert_type(c / left_i, pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        _14 = s / left_i  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(d / left_i, pd.Series), pd.Series)

    check(assert_type(left_i.truediv(b), pd.Series), pd.Series)
    check(assert_type(left_i.truediv(i), pd.Series), pd.Series)
    check(assert_type(left_i.truediv(f), pd.Series), pd.Series)
    check(assert_type(left_i.truediv(c), pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.truediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.truediv(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check(assert_type(left_i.div(b), pd.Series), pd.Series)
    check(assert_type(left_i.div(i), pd.Series), pd.Series)
    check(assert_type(left_i.div(f), pd.Series), pd.Series)
    check(assert_type(left_i.div(c), pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.div(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.div(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check(assert_type(left_i.rtruediv(b), pd.Series), pd.Series)
    check(assert_type(left_i.rtruediv(i), pd.Series), pd.Series)
    check(assert_type(left_i.rtruediv(f), pd.Series), pd.Series)
    check(assert_type(left_i.rtruediv(c), pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rtruediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_i.rtruediv(d), pd.Series), pd.Series)

    check(assert_type(left_i.rdiv(b), pd.Series), pd.Series)
    check(assert_type(left_i.rdiv(i), pd.Series), pd.Series)
    check(assert_type(left_i.rdiv(f), pd.Series), pd.Series)
    check(assert_type(left_i.rdiv(c), pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rdiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_i.rdiv(d), pd.Series), pd.Series)


def test_truediv_py_sequence(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) / Python native sequences"""
    b, i, f, c = [True, False, True], [2, 3, 5], [1.0, 2.0, 3.0], [1j, 1j, 4j]
    s = [datetime(2025, 11, 1 + d) for d in range(3)]
    d = [timedelta(seconds=s) for s in range(3)]

    check(assert_type(left_i / b, pd.Series), pd.Series)
    check(assert_type(left_i / i, pd.Series), pd.Series)
    check(assert_type(left_i / f, pd.Series), pd.Series)
    check(assert_type(left_i / c, pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        _04 = left_i / s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _05 = left_i / d  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]

    check(assert_type(b / left_i, pd.Series), pd.Series)
    check(assert_type(i / left_i, pd.Series), pd.Series)
    check(assert_type(f / left_i, pd.Series), pd.Series)
    check(assert_type(c / left_i, pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        _14 = s / left_i  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(d / left_i, pd.Series), pd.Series)

    check(assert_type(left_i.truediv(b), pd.Series), pd.Series)
    check(assert_type(left_i.truediv(i), pd.Series), pd.Series)
    check(assert_type(left_i.truediv(f), pd.Series), pd.Series)
    check(assert_type(left_i.truediv(c), pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.truediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.truediv(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check(assert_type(left_i.div(b), pd.Series), pd.Series)
    check(assert_type(left_i.div(i), pd.Series), pd.Series)
    check(assert_type(left_i.div(f), pd.Series), pd.Series)
    check(assert_type(left_i.div(c), pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.div(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.div(d)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    check(assert_type(left_i.rtruediv(b), pd.Series), pd.Series)
    check(assert_type(left_i.rtruediv(i), pd.Series), pd.Series)
    check(assert_type(left_i.rtruediv(f), pd.Series), pd.Series)
    check(assert_type(left_i.rtruediv(c), pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rtruediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_i.rtruediv(d), pd.Series), pd.Series)

    check(assert_type(left_i.rdiv(b), pd.Series), pd.Series)
    check(assert_type(left_i.rdiv(i), pd.Series), pd.Series)
    check(assert_type(left_i.rdiv(f), pd.Series), pd.Series)
    check(assert_type(left_i.rdiv(c), pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rdiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_i.rdiv(d), pd.Series), pd.Series)


def test_truediv_numpy_array(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) / numpy arrays"""
    b = np.array([True, False, True], np.bool_)
    i = np.array([2, 3, 5], np.int64)
    f = np.array([1.0, 2.0, 3.0], np.float64)
    c = np.array([1.1j, 2.2j, 4.1j], np.complex64)
    s = np.array(
        [np.datetime64(f"2025-10-{d:02d}") for d in (23, 24, 25)], np.datetime64
    )
    d = np.array([np.timedelta64(s + 1, "s") for s in range(3)], np.timedelta64)

    check(assert_type(left_i / b, pd.Series), pd.Series)
    check(assert_type(left_i / i, pd.Series), pd.Series)
    check(assert_type(left_i / f, pd.Series), pd.Series)
    check(assert_type(left_i / c, pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        assert_type(left_i / s, Never)
        # left_i / d  # This invalid one cannot be detected by static type checking

    # `numpy` typing gives the corresponding `ndarray`s in the static type
    # checking, where our `__rtruediv__` cannot override. At runtime, they return
    # `Series`.
    # microsoft/pyright#10924
    # https://github.com/pandas-dev/pandas-stubs/issues/1781
    check(
        # pyrefly: ignore[assert-type]
        assert_type(b / left_i, Any),  # pyright: ignore[reportAssertTypeFailure]
        pd.Series,
    )
    check(
        # pyrefly: ignore[assert-type]
        assert_type(i / left_i, Any),  # pyright: ignore[reportAssertTypeFailure]
        pd.Series,
    )
    check(
        # pyrefly: ignore[assert-type]
        assert_type(f / left_i, Any),  # pyright: ignore[reportAssertTypeFailure]
        pd.Series,
    )
    check(
        # pyrefly: ignore[assert-type]
        assert_type(c / left_i, Any),  # pyright: ignore[reportAssertTypeFailure]
        pd.Series,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        assert_type(s / left_i, Any)  # TODO: numpy/numpy#30173 numpy should reject this
        # pyrefly: ignore[assert-type]
        assert_type(d / left_i, Any)  # pyright: ignore[reportAssertTypeFailure]

    check(assert_type(left_i.truediv(b), pd.Series), pd.Series)
    check(assert_type(left_i.truediv(i), pd.Series), pd.Series)
    check(assert_type(left_i.truediv(f), pd.Series), pd.Series)
    check(assert_type(left_i.truediv(c), pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.truediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    # left_i.truediv(d)  # This invalid one cannot be detected by static type checking

    check(assert_type(left_i.div(b), pd.Series), pd.Series)
    check(assert_type(left_i.div(i), pd.Series), pd.Series)
    check(assert_type(left_i.div(f), pd.Series), pd.Series)
    check(assert_type(left_i.div(c), pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.div(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    # left_i.div(d)  # This invalid one cannot be detected by static type checking

    check(assert_type(left_i.rtruediv(b), pd.Series), pd.Series)
    check(assert_type(left_i.rtruediv(i), pd.Series), pd.Series)
    check(assert_type(left_i.rtruediv(f), pd.Series), pd.Series)
    check(assert_type(left_i.rtruediv(c), pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rtruediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_i.rtruediv(d), pd.Series), pd.Series)

    check(assert_type(left_i.rdiv(b), pd.Series), pd.Series)
    check(assert_type(left_i.rdiv(i), pd.Series), pd.Series)
    check(assert_type(left_i.rdiv(f), pd.Series), pd.Series)
    check(assert_type(left_i.rdiv(c), pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rdiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_i.rdiv(d), pd.Series), pd.Series)


def test_truediv_pd_index(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) / pandas Indexes"""
    a = pd.MultiIndex.from_tuples([(1,), (2,), (3,)]).levels[0]
    b = pd.Index([True, False, True])
    i = pd.Index([2, 3, 5])
    f = pd.Index([1.0, 2.0, 3.0])
    c = pd.Index([1.1j, 2.2j, 4.1j])
    s = pd.Index([datetime(2025, 11, 1 + d) for d in range(3)])
    d = pd.Index([timedelta(seconds=s) for s in range(3)])

    check(assert_type(left_i / a, pd.Series), pd.Series)
    check(assert_type(left_i / b, pd.Series), pd.Series)
    check(assert_type(left_i / i, pd.Series), pd.Series)
    check(assert_type(left_i / f, pd.Series), pd.Series)
    check(assert_type(left_i / c, pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        _05 = left_i / s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        # left_i / d  # This invalid one cannot be detected by static type checking

    check(assert_type(a / left_i, pd.Series), pd.Series)
    check(assert_type(b / left_i, pd.Series), pd.Series)
    check(assert_type(i / left_i, pd.Series), pd.Series)
    check(assert_type(f / left_i, pd.Series), pd.Series)
    check(assert_type(c / left_i, pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        _15 = s / left_i  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(d / left_i, pd.Series), pd.Series)

    check(assert_type(left_i.truediv(a), pd.Series), pd.Series)
    check(assert_type(left_i.truediv(b), pd.Series), pd.Series)
    check(assert_type(left_i.truediv(i), pd.Series), pd.Series)
    check(assert_type(left_i.truediv(f), pd.Series), pd.Series)
    check(assert_type(left_i.truediv(c), pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.truediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    # left_i.truediv(d)  # This invalid one cannot be detected by static type checking

    check(assert_type(left_i.div(a), pd.Series), pd.Series)
    check(assert_type(left_i.div(b), pd.Series), pd.Series)
    check(assert_type(left_i.div(i), pd.Series), pd.Series)
    check(assert_type(left_i.div(f), pd.Series), pd.Series)
    check(assert_type(left_i.div(c), pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.div(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

    # left_i.div(d)  # This invalid one cannot be detected by static type checking

    check(assert_type(left_i.rtruediv(a), pd.Series), pd.Series)
    check(assert_type(left_i.rtruediv(b), pd.Series), pd.Series)
    check(assert_type(left_i.rtruediv(i), pd.Series), pd.Series)
    check(assert_type(left_i.rtruediv(f), pd.Series), pd.Series)
    check(assert_type(left_i.rtruediv(c), pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rtruediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_i.rtruediv(d), pd.Series), pd.Series)

    check(assert_type(left_i.rdiv(a), pd.Series), pd.Series)
    check(assert_type(left_i.rdiv(b), pd.Series), pd.Series)
    check(assert_type(left_i.rdiv(i), pd.Series), pd.Series)
    check(assert_type(left_i.rdiv(f), pd.Series), pd.Series)
    check(assert_type(left_i.rdiv(c), pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rdiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_i.rdiv(d), pd.Series), pd.Series)


def test_truediv_pd_series(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) / pandas Series"""
    a = pd.DataFrame({"a": [1, 2, 3]})["a"]
    b = pd.Series([True, False, True])
    i = pd.Series([2, 3, 5])
    f = pd.Series([1.0, 2.0, 3.0])
    c = pd.Series([1.1j, 2.2j, 4.1j])
    s = pd.Series([datetime(2025, 11, 1 + d) for d in range(3)])
    d = pd.Series([timedelta(seconds=s) for s in range(3)])

    check(assert_type(left_i / a, pd.Series), pd.Series)
    check(assert_type(left_i / b, pd.Series), pd.Series)
    check(assert_type(left_i / i, pd.Series), pd.Series)
    check(assert_type(left_i / f, pd.Series), pd.Series)
    check(assert_type(left_i / c, pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        _04 = left_i / s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        # _05 = left_i / d  # This invalid one cannot be detected by static type checking

    check(assert_type(a / left_i, pd.Series), pd.Series)
    check(assert_type(b / left_i, pd.Series), pd.Series)
    check(assert_type(i / left_i, pd.Series), pd.Series)
    check(assert_type(f / left_i, pd.Series), pd.Series)
    check(assert_type(c / left_i, pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        _14 = s / left_i  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(d / left_i, pd.Series), pd.Series)

    check(assert_type(left_i.truediv(a), pd.Series), pd.Series)
    check(assert_type(left_i.truediv(b), pd.Series), pd.Series)
    check(assert_type(left_i.truediv(i), pd.Series), pd.Series)
    check(assert_type(left_i.truediv(f), pd.Series), pd.Series)
    check(assert_type(left_i.truediv(c), pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.truediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        # left_i.truediv(d)  # This invalid one cannot be detected by static type checking

    check(assert_type(left_i.div(a), pd.Series), pd.Series)
    check(assert_type(left_i.div(b), pd.Series), pd.Series)
    check(assert_type(left_i.div(i), pd.Series), pd.Series)
    check(assert_type(left_i.div(f), pd.Series), pd.Series)
    check(assert_type(left_i.div(c), pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.div(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        # left_i.div(d)  # This invalid one cannot be detected by static type checking

    check(assert_type(left_i.rtruediv(a), pd.Series), pd.Series)
    check(assert_type(left_i.rtruediv(b), pd.Series), pd.Series)
    check(assert_type(left_i.rtruediv(i), pd.Series), pd.Series)
    check(assert_type(left_i.rtruediv(f), pd.Series), pd.Series)
    check(assert_type(left_i.rtruediv(c), pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rtruediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_i.rtruediv(d), pd.Series), pd.Series)

    check(assert_type(left_i.rdiv(a), pd.Series), pd.Series)
    check(assert_type(left_i.rdiv(b), pd.Series), pd.Series)
    check(assert_type(left_i.rdiv(i), pd.Series), pd.Series)
    check(assert_type(left_i.rdiv(f), pd.Series), pd.Series)
    check(assert_type(left_i.rdiv(c), pd.Series), pd.Series)
    if TYPE_CHECKING_INVALID_USAGE:
        left_i.rdiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_i.rdiv(d), pd.Series), pd.Series)


def test_truediv_paths(tmp_path: Path) -> None:
    """Test pd.Series of paths / path object.

    Also GH 682."""
    fpath = Path("a.png")
    folders, fpaths = pd.Series([tmp_path, tmp_path]), pd.Series([fpath, fpath])

    check(assert_type(folders / fpath, pd.Series), pd.Series, Path)
    check(assert_type(folders.truediv(fpath), pd.Series), pd.Series, Path)
    check(assert_type(folders.div(fpath), pd.Series), pd.Series, Path)

    # mypy thinks it's `Path`, in contrast to Series.__rtruediv__(self, other: Path) -> Series: ...
    check(assert_type(tmp_path / fpaths, pd.Series), pd.Series, Path)  # type: ignore[assert-type]
    check(assert_type(fpaths.rtruediv(tmp_path), pd.Series), pd.Series, Path)
    check(assert_type(fpaths.rdiv(tmp_path), pd.Series), pd.Series, Path)


def test_truediv_path(tmp_path: Path) -> None:
    """Test pd.Series / path object.

    Also GH 682."""
    fnames = pd.Series(["a.png", "b.gz", "c.txt"])

    check(assert_type(fnames / tmp_path, pd.Series), pd.Series, Path)
    check(assert_type(tmp_path / fnames, pd.Series), pd.Series, Path)

    check(assert_type(fnames.truediv(tmp_path), pd.Series), pd.Series, Path)
    check(assert_type(fnames.div(tmp_path), pd.Series), pd.Series, Path)

    check(assert_type(fnames.rtruediv(tmp_path), pd.Series), pd.Series, Path)
    check(assert_type(fnames.rdiv(tmp_path), pd.Series), pd.Series, Path)


def test_truediv_str_py_str(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) / Python str"""
    s = "abc"

    if TYPE_CHECKING_INVALID_USAGE:
        _00 = left_i / s  # type: ignore[operator] # pyright:ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _01 = s / left_i  # type: ignore[operator] # pyright:ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]

        left_i.truediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.div(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]

        left_i.rtruediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.rdiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]


def test_truediv_td_scalar(left_td: pd.Series) -> None:
    """Test pd.Series[Any] (Timedelta) / Python native scalars. GH 1904."""
    i, f = 1, 1.0
    s, d = datetime(2025, 11, 5), timedelta(seconds=1)
    d64, td = np.timedelta64(1, "s"), pd.Timedelta(seconds=1)

    # bool and complex operands fail at runtime, which static type checking cannot detect

    check(assert_type(left_td / i, pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td / f, pd.Series), pd.Series, pd.Timedelta)
    if TYPE_CHECKING_INVALID_USAGE:
        _02 = left_td / s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    # Valid at runtime, but mypy and pyright reject `Series[Any] / timedelta`
    check(assert_type(left_td / d, "pd.Series[float]"), pd.Series, np.floating)  # type: ignore[operator] # pyright: ignore[reportAssertTypeFailure,reportOperatorIssue]
    check(assert_type(left_td / d64, "pd.Series[float]"), pd.Series, np.floating)  # type: ignore[assert-type,operator] # pyright: ignore[reportAssertTypeFailure,reportOperatorIssue]
    check(assert_type(left_td / td, "pd.Series[float]"), pd.Series, np.floating)  # type: ignore[assert-type,operator] # pyright: ignore[reportAssertTypeFailure,reportOperatorIssue]

    # _10 = i / left_td  # This invalid one cannot be detected by static type checking
    # _11 = f / left_td  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        _12 = s / left_td  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(d / left_td, pd.Series), pd.Series, np.floating)
    check(assert_type(d64 / left_td, pd.Series), pd.Series, np.floating)
    check(assert_type(td / left_td, pd.Series), pd.Series, np.floating)

    check(assert_type(left_td.truediv(i), pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td.truediv(f), pd.Series), pd.Series, pd.Timedelta)
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.truediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.truediv(d), "pd.Series[float]"), pd.Series, np.floating)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportAssertTypeFailure,reportCallIssue]
    check(assert_type(left_td.truediv(d64), "pd.Series[float]"), pd.Series, np.floating)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportAssertTypeFailure,reportCallIssue]
    check(assert_type(left_td.truediv(td), "pd.Series[float]"), pd.Series, np.floating)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportAssertTypeFailure,reportCallIssue]

    check(assert_type(left_td.div(i), pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td.div(f), pd.Series), pd.Series, pd.Timedelta)
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.div(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.div(d), "pd.Series[float]"), pd.Series, np.floating)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportAssertTypeFailure,reportCallIssue]
    check(assert_type(left_td.div(d64), "pd.Series[float]"), pd.Series, np.floating)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportAssertTypeFailure,reportCallIssue]
    check(assert_type(left_td.div(td), "pd.Series[float]"), pd.Series, np.floating)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportAssertTypeFailure,reportCallIssue]

    # left_td.rtruediv(i)  # This invalid one cannot be detected by static type checking
    # left_td.rtruediv(f)  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.rtruediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.rtruediv(d), pd.Series), pd.Series, np.floating)
    check(assert_type(left_td.rtruediv(d64), pd.Series), pd.Series, np.floating)
    check(assert_type(left_td.rtruediv(td), pd.Series), pd.Series, np.floating)

    # left_td.rdiv(i)  # This invalid one cannot be detected by static type checking
    # left_td.rdiv(f)  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.rdiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.rdiv(d), pd.Series), pd.Series, np.floating)
    check(assert_type(left_td.rdiv(d64), pd.Series), pd.Series, np.floating)
    check(assert_type(left_td.rdiv(td), pd.Series), pd.Series, np.floating)


def test_truediv_td_sequence(left_td: pd.Series) -> None:
    """Test pd.Series[Any] (Timedelta) / Python native sequences. GH 1904."""
    i, f = [2, 3, 5], [1.0, 2.0, 3.0]
    s = [datetime(2025, 10, 27 + x) for x in range(3)]
    d = [timedelta(seconds=x + 1) for x in range(3)]
    d64 = [np.timedelta64(x + 1, "s") for x in range(3)]
    td = [pd.Timedelta(seconds=x + 1) for x in range(3)]

    # bool and complex operands fail at runtime, which static type checking cannot detect

    check(assert_type(left_td / i, pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td / f, pd.Series), pd.Series, pd.Timedelta)
    if TYPE_CHECKING_INVALID_USAGE:
        _02 = left_td / s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    # Valid at runtime, but mypy and pyright reject `Series[Any] / timedelta`
    check(assert_type(left_td / d, "pd.Series[float]"), pd.Series, np.floating)  # type: ignore[assert-type,operator] # pyright: ignore[reportAssertTypeFailure,reportOperatorIssue]
    check(assert_type(left_td / d64, "pd.Series[float]"), pd.Series, np.floating)  # type: ignore[assert-type,operator] # pyright: ignore[reportAssertTypeFailure,reportOperatorIssue]
    check(assert_type(left_td / td, "pd.Series[float]"), pd.Series, np.floating)  # type: ignore[assert-type,operator] # pyright: ignore[reportAssertTypeFailure,reportOperatorIssue]

    # _10 = i / left_td  # This invalid one cannot be detected by static type checking
    # _11 = f / left_td  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        _12 = s / left_td  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(d / left_td, pd.Series), pd.Series, np.floating)
    check(assert_type(d64 / left_td, pd.Series), pd.Series, np.floating)
    check(assert_type(td / left_td, pd.Series), pd.Series, np.floating)

    check(assert_type(left_td.truediv(i), pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td.truediv(f), pd.Series), pd.Series, pd.Timedelta)
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.truediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.truediv(d), "pd.Series[float]"), pd.Series, np.floating)  # type: ignore[arg-type,assert-type] # pyright: ignore[reportArgumentType,reportAssertTypeFailure,reportCallIssue]
    check(assert_type(left_td.truediv(d64), "pd.Series[float]"), pd.Series, np.floating)  # type: ignore[arg-type,assert-type] # pyright: ignore[reportArgumentType,reportAssertTypeFailure,reportCallIssue]
    check(assert_type(left_td.truediv(td), "pd.Series[float]"), pd.Series, np.floating)  # type: ignore[arg-type,assert-type] # pyright: ignore[reportArgumentType,reportAssertTypeFailure,reportCallIssue]

    check(assert_type(left_td.div(i), pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td.div(f), pd.Series), pd.Series, pd.Timedelta)
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.div(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.div(d), "pd.Series[float]"), pd.Series, np.floating)  # type: ignore[arg-type,assert-type] # pyright: ignore[reportArgumentType,reportAssertTypeFailure,reportCallIssue]
    check(assert_type(left_td.div(d64), "pd.Series[float]"), pd.Series, np.floating)  # type: ignore[arg-type,assert-type] # pyright: ignore[reportArgumentType,reportAssertTypeFailure,reportCallIssue]
    check(assert_type(left_td.div(td), "pd.Series[float]"), pd.Series, np.floating)  # type: ignore[arg-type,assert-type] # pyright: ignore[reportArgumentType,reportAssertTypeFailure,reportCallIssue]

    # left_td.rtruediv(i)  # This invalid one cannot be detected by static type checking
    # left_td.rtruediv(f)  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.rtruediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.rtruediv(d), pd.Series), pd.Series, np.floating)
    check(assert_type(left_td.rtruediv(d64), pd.Series), pd.Series, np.floating)
    check(assert_type(left_td.rtruediv(td), pd.Series), pd.Series, np.floating)

    # left_td.rdiv(i)  # This invalid one cannot be detected by static type checking
    # left_td.rdiv(f)  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.rdiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.rdiv(d), pd.Series), pd.Series, np.floating)
    check(assert_type(left_td.rdiv(d64), pd.Series), pd.Series, np.floating)
    check(assert_type(left_td.rdiv(td), pd.Series), pd.Series, np.floating)


def test_truediv_td_numpy_array(left_td: pd.Series) -> None:
    """Test pd.Series[Any] (Timedelta) / numpy arrays. GH 1904."""
    i = np.array([2, 3, 5], np.int64)
    f = np.array([1.0, 2.0, 3.0], np.float64)
    s = np.array([np.datetime64(f"2025-10-{x}") for x in (23, 24, 25)], np.datetime64)
    d = np.array([np.timedelta64(x + 1, "s") for x in range(3)], np.timedelta64)

    # bool and complex operands fail at runtime, which static type checking cannot detect

    check(assert_type(left_td / i, pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td / f, pd.Series), pd.Series, pd.Timedelta)

    def _02() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(left_td / s, Never)

    # _10 = i / left_td  # This invalid one cannot be detected by static type checking
    # _11 = f / left_td  # This invalid one cannot be detected by static type checking
    # _12 = s / left_td  # This invalid one cannot be detected by static type checking
    check(assert_type(d / left_td, np_ndarray[tuple[Any, ...], np.float64]), pd.Series, np.floating)  # type: ignore[assert-type]

    check(assert_type(left_td.truediv(i), pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td.truediv(f), pd.Series), pd.Series, pd.Timedelta)
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.truediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.truediv(d), "pd.Series[float]"), pd.Series, np.floating)

    check(assert_type(left_td.div(i), pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td.div(f), pd.Series), pd.Series, pd.Timedelta)
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.div(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.div(d), "pd.Series[float]"), pd.Series, np.floating)

    # left_td.rtruediv(i)  # This invalid one cannot be detected by static type checking
    # left_td.rtruediv(f)  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.rtruediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.rtruediv(d), pd.Series), pd.Series, np.floating)

    # left_td.rdiv(i)  # This invalid one cannot be detected by static type checking
    # left_td.rdiv(f)  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.rdiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.rdiv(d), pd.Series), pd.Series, np.floating)

    # TODO: microsoft/pyright#12091 facebook/pyrefly#5205
    check(
        assert_type(  # pyrefly: ignore[assert-type]
            left_td / d,  # pyright: ignore[reportAssertTypeFailure]
            "pd.Series[float]",
        ),
        pd.Series,
        np.floating,
    )


def test_truediv_td_pd_index(left_td: pd.Series) -> None:
    """Test pd.Series[Any] (Timedelta) / pandas Indexes. GH 1904."""
    i = pd.Index([2, 3, 5])
    f = pd.Index([1.0, 2.0, 3.0])
    s = pd.Index([datetime(2025, 10, x) for x in (27, 28, 29)])
    d = pd.Index([timedelta(seconds=x + 1) for x in range(3)])

    # bool and complex operands fail at runtime, which static type checking cannot detect

    check(assert_type(left_td / i, pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td / f, pd.Series), pd.Series, pd.Timedelta)
    if TYPE_CHECKING_INVALID_USAGE:
        _02 = left_td / s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(left_td / d, "pd.Series[float]"), pd.Series, np.floating)

    # _10 = i / left_td  # This invalid one cannot be detected by static type checking
    # _11 = f / left_td  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        _12 = s / left_td  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(d / left_td, pd.Series), pd.Series, np.floating)

    check(assert_type(left_td.truediv(i), pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td.truediv(f), pd.Series), pd.Series, pd.Timedelta)
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.truediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.truediv(d), "pd.Series[float]"), pd.Series, np.floating)

    check(assert_type(left_td.div(i), pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td.div(f), pd.Series), pd.Series, pd.Timedelta)
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.div(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.div(d), "pd.Series[float]"), pd.Series, np.floating)

    # left_td.rtruediv(i)  # This invalid one cannot be detected by static type checking
    # left_td.rtruediv(f)  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.rtruediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.rtruediv(d), pd.Series), pd.Series, np.floating)

    # left_td.rdiv(i)  # This invalid one cannot be detected by static type checking
    # left_td.rdiv(f)  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.rdiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.rdiv(d), pd.Series), pd.Series, np.floating)


def test_truediv_td_pd_series(left_td: pd.Series) -> None:
    """Test pd.Series[Any] (Timedelta) / pandas Series. GH 1904."""
    i = pd.Series([2, 3, 5])
    f = pd.Series([1.0, 2.0, 3.0])
    s = pd.Series([datetime(2025, 10, x) for x in (27, 28, 29)])
    d = pd.Series([timedelta(seconds=x + 1) for x in range(3)])

    # bool and complex operands fail at runtime, which static type checking cannot detect

    check(assert_type(left_td / i, pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td / f, pd.Series), pd.Series, pd.Timedelta)
    if TYPE_CHECKING_INVALID_USAGE:
        _02 = left_td / s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(left_td / d, "pd.Series[float]"), pd.Series, np.floating)

    # _10 = i / left_td  # This invalid one cannot be detected by static type checking
    # _11 = f / left_td  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        _12 = s / left_td  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
    check(assert_type(d / left_td, pd.Series), pd.Series, np.floating)

    check(assert_type(left_td.truediv(i), pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td.truediv(f), pd.Series), pd.Series, pd.Timedelta)
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.truediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.truediv(d), "pd.Series[float]"), pd.Series, np.floating)

    check(assert_type(left_td.div(i), pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(left_td.div(f), pd.Series), pd.Series, pd.Timedelta)
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.div(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.div(d), "pd.Series[float]"), pd.Series, np.floating)

    # left_td.rtruediv(i)  # This invalid one cannot be detected by static type checking
    # left_td.rtruediv(f)  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.rtruediv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.rtruediv(d), pd.Series), pd.Series, np.floating)

    # left_td.rdiv(i)  # This invalid one cannot be detected by static type checking
    # left_td.rdiv(f)  # This invalid one cannot be detected by static type checking
    if TYPE_CHECKING_INVALID_USAGE:
        left_td.rdiv(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left_td.rdiv(d), pd.Series), pd.Series, np.floating)
