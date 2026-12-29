from __future__ import annotations

from collections.abc import (
    Generator,
    Iterable,
)
from contextlib import (
    AbstractContextManager,
    nullcontext,
    suppress,
)
import sys
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
    Literal,
    TypeVar,
    cast,
    get_args,
    get_origin,
)

import numpy as np
import pandas as pd

# Next set of imports is to keep the private imports needed for testing
# in one place
from pandas.core.groupby.groupby import BaseGroupBy
from pandas.util.version import Version
import pytest

from pandas.errors import Pandas4Warning

from pandas.core.dtypes.base import ExtensionDtype

if TYPE_CHECKING:
    from pandas.api.typing.aliases import DtypeObj

    from pandas._typing import S1

    T = TypeVar("T")

TYPE_CHECKING_INVALID_USAGE: Final = TYPE_CHECKING
LINUX = sys.platform == "linux"
WINDOWS = sys.platform in {"win32", "cygwin"}
MAC = sys.platform == "darwin"
PD_LT_32 = Version(Version(pd.__version__).base_version) < Version("3.2.0")
NP_GTE_25 = Version(np.__version__) >= Version("2.5.0")


def check_series_elements(
    actual: pd.Series[S1, DtypeObj], series_dtype: type, scalar_type: type | None = None
) -> pd.Series[S1, DtypeObj]:
    # For ambiguous overloads mypy erases both Series parameters to Any.
    # Keep the inferred element type while normalizing the unspecified dtype.
    return check_series(actual, series_dtype, scalar_type)


def check_series(
    actual: T,
    series_dtype: type | tuple[type, ...] | DtypeObj,
    scalar_type: type | None = None,
    *,
    index_to_check_for_type: Literal[0, -1] = 0,
) -> T:
    """Check the Series dtype and optionally the scalar at the selected position."""
    __tracebackhide__ = True
    check(
        actual, pd.Series, scalar_type, index_to_check_for_type=index_to_check_for_type
    )
    actual_dtype = cast(pd.Series, actual).dtype
    if isinstance(series_dtype, (type, tuple)):
        matches = isinstance(actual_dtype, series_dtype)
    else:
        matches = actual_dtype == series_dtype
    if not matches:
        raise RuntimeError(
            f"Expected Series dtype {series_dtype!r} but got {actual_dtype!r}"
        )
    return actual


def check(
    actual: T,
    klass: type,
    dtype: type | None = None,
    attr: str = "left",
    index_to_check_for_type: Literal[0, -1] = 0,
) -> T:
    __tracebackhide__ = True
    if klass is np.ndarray:  # noqa: TID251
        raise RuntimeError("use an np_*darray alias from tests._typing")
    origin = get_origin(klass)
    if not isinstance(actual, origin or klass):
        raise RuntimeError(f"Expected type '{klass}' but got '{type(actual)}'")
    if origin is np.ndarray:  # noqa: TID251
        # Check shape and dtype
        args = get_args(klass)
        shape_type = args[0] if len(args) >= 1 else None
        dtype_type = args[1] if len(args) >= 2 else None
        if (
            shape_type
            and get_origin(shape_type) is tuple
            and (tuple_args := get_args(shape_type))
            and ... not in tuple_args  # fixed-length tuple
            and (arr_ndim := getattr(actual, "ndim"))  # noqa: B009
            != (expected_ndim := len(tuple_args))
        ):
            raise RuntimeError(
                f"Array has wrong dimension {arr_ndim}, expected {expected_ndim}"
            )

        if (
            dtype_type
            and get_origin(dtype_type) is np.dtype
            and (dtype_args := get_args(dtype_type))
            and isinstance((expected_dtype := dtype_args[0]), type)
            and issubclass(expected_dtype, np.generic)
            and (arr_dtype := getattr(actual, "dtype")) != expected_dtype  # noqa: B009
        ):
            raise RuntimeError(
                f"Array has wrong dtype {arr_dtype}, expected {expected_dtype.__name__}"
            )

    if dtype is None:
        return actual

    value: Any
    if isinstance(actual, pd.Series):
        # cast is by design microsoft/pyright#11191
        value = cast(pd.Series, actual).iloc[index_to_check_for_type]
    elif isinstance(actual, pd.Index):
        # cast is by design microsoft/pyright#11191
        value = cast(pd.Index, actual)[index_to_check_for_type]
    elif isinstance(actual, BaseGroupBy):
        # `BaseGroupBy.obj` is internal and untyped
        value = actual.obj  # type: ignore[attr-defined] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[missing-attribute] # ty: ignore[missing-attribute]
    elif isinstance(actual, Iterable):
        # T_co in Iterable[T_co] does not have a default value and `actual` is Iterable[Unknown] by pyright
        value = next(iter(cast("Iterable[Any]", actual)))
    else:
        assert hasattr(actual, attr)
        value = getattr(actual, attr)

    if not isinstance(value, dtype):
        # pyright ignore is by design microsoft/pyright#11191
        raise RuntimeError(f"Expected type '{dtype}' but got '{type(value)}'")
    # pyright ignore is by design microsoft/pyright#11190
    return actual  # pyright: ignore[reportUnknownVariableType]


def pytest_warns_bounded(
    warning: type[Warning],
    match: str,
    *,
    lower: str,
    upper: str,
    version_str: str | None = None,
    upper_exception: type[Exception] | None = None,
) -> AbstractContextManager[Any]:
    """
    Version conditional pytest.warns context manager

    Returns a context manager that will raise an error if
    the warning is not issued when ``lower <= version < upper``.

    Parameters
    ----------
    warning : type[Warning]
        The warning class to check for.
    match : str
        The string to match in the warning message.
    lower : str
        The first release that emits the warning (inclusive).
    upper : str
        The release that removes or changes the warning (exclusive);
        ``"4.0.0"`` for ``Pandas4Warning``.
    version_str: str, optional
        The version string to use.  If None, then uses the pandas version.
        Can be used to check a python version as well
    upper_exception: Exception, optional
        Exception to catch if the pandas version is greater than or equal to
        the upper bound

    Notes
    -----
    The bounds are compared against the base version, so that development
    builds and release candidates count as the release they lead to
    (``3.2.0.dev0`` and ``3.2.0rc1`` count as ``3.2.0``).

    Examples
    --------
    with pytest_warns_bounded(
        Pandas4Warning, match="foo", lower="3.1.0", upper="4.0.0"
    ):
        # Versions 3.1.0 up to, but excluding, 4.0.0 will raise an error
        # if the warning is not issued
        pass

    with pytest_warns_bounded(
        UserWarning, match="foo", lower="3.12", upper="3.14",
        version_str = platform.python_version()
    ):
        # Python versions 3.12 and 3.13 will raise an error
        # if the warning is not issued
        pass

    with pytest_warns_bounded(
        Pandas4Warning, match="foo", lower="3.1.0", upper="4.0.0",
        upper_exception=AttributeError
    ):
        # Versions 3.1.0 up to, but excluding, 4.0.0 will raise an error
        # From 4.0.0 on, we expect an `AttributeError` to be raised
        pass

    """
    version = Version(pd.__version__ if version_str is None else version_str)
    current = Version(version.base_version)
    if current < Version(lower):
        return nullcontext()
    return pytest_warns_conditioned(
        warning, match, current < Version(upper), upper_exception
    )


def pytest_warns_conditioned(
    warning: type[Warning],
    match: str,
    condition: bool,
    upper_exception: type[Exception] | None = None,
) -> AbstractContextManager[Any]:
    if condition:
        return pytest.warns(warning, match=match)
    if upper_exception is None:
        return nullcontext()
    return suppress(upper_exception)


def pytest_warns_excel_pandas4() -> AbstractContextManager[Any]:
    return pytest_warns_bounded(
        Pandas4Warning,
        "The default engine for reading 'xlsx' files will ch",
        lower="3.1.0",
        upper="4.0.0",
    )


def pytest_warns_complex_pandas4() -> AbstractContextManager[Any]:
    return pytest_warns_bounded(
        Pandas4Warning, r"deprecated on complex data", lower="3.2.0", upper="4.0.0"
    )


def pytest_warns_dt_alias_pandas4() -> AbstractContextManager[Any]:
    return pytest_warns_bounded(
        Pandas4Warning,
        "is deprecated and will be removed in a future version.",
        lower="3.1.0",
        upper="4.0.0",
        upper_exception=AttributeError,
    )


def pytest_warns_inplace_pandas4(
    cls: Literal["Series", "DataFrame"],
) -> AbstractContextManager[Any]:
    return pytest_warns_bounded(
        Pandas4Warning, f"The inplace keyword in {cls}", lower="3.1.0", upper="4.0.0"
    )


def pytest_warns_listlike_pandas4(
    kind: Literal["tuple", "range"],
) -> AbstractContextManager[Any]:
    return pytest_warns_bounded(
        Pandas4Warning,
        f"Operation with {kind} is deprecated",
        lower="3.1.0",
        upper="4.0.0",
    )


def exception_on_platform(dtype: type | str | ExtensionDtype) -> type[Exception] | None:
    if (WINDOWS or MAC) and dtype in {"f16", "float128", "c32", "complex256"}:
        return TypeError
    return None


def get_dtype(dtype: object) -> Generator[Any, None, None]:
    """Extract types and string literals from a Union or Literal type."""
    if isinstance(dtype, str):
        yield dtype
    # isinstance(type[bool], type) is True in py310, but not in newer versions
    elif isinstance(dtype, type) and not str(dtype).startswith("type["):
        yield dtype
    else:
        for arg in get_args(dtype):
            yield from get_dtype(arg)
