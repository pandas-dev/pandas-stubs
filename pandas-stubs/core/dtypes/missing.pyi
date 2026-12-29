from typing import (
    Any,
    overload,
)

from pandas import (
    DataFrame,
    Index,
    Series,
)
from pandas.core.arrays import ExtensionArray
from typing_extensions import (
    TypeIs,
    TypeVar,
)

from pandas._libs.missing import NAType
from pandas._libs.tslibs import NaTType
from pandas._typing import (
    ExtScalarOrNA,
    ExtScalarT,
    ScalarT,
    ShapeT,
    np_1darray_bool,
    np_ndarray,
    np_ndarray_bool,
)

# Bind the input type to preserve mypy's ndarray overload selection with Any.
_ObjectT = TypeVar("_ObjectT", bound=object)

# A union argument only matches an overload as a whole, and the catch-all
# `object` overload prevents type checkers from expanding a union across the
# single-type overloads.  The union overloads below therefore type any union of
# array-likes (e.g. `Series | Index`) with the union of their results; they
# must stay after the more precise single-type overloads and before the
# catch-all.

@overload
def isna(obj: DataFrame) -> DataFrame: ...  # type: ignore[overload-overlap] # pyright: ignore[reportOverlappingOverload]
@overload
def isna(obj: Series) -> Series[bool]: ...  # type: ignore[overload-overlap]
@overload
def isna(obj: Index | ExtensionArray | list[ScalarT]) -> np_1darray_bool: ...
@overload
def isna(obj: np_ndarray[ShapeT]) -> np_ndarray_bool[ShapeT]: ...
@overload
def isna(obj: list[Any]) -> np_ndarray_bool: ...
@overload
def isna(  # type: ignore[overload-overlap]
    obj: Series | Index | ExtensionArray | np_ndarray | list[Any],
) -> Series[bool] | np_ndarray_bool: ...
@overload
def isna(  # type: ignore[overload-overlap]
    obj: DataFrame | Series | Index | ExtensionArray | np_ndarray | list[Any],
) -> DataFrame | Series[bool] | np_ndarray_bool: ...
@overload
def isna(obj: tuple[Any, ...]) -> bool: ...
@overload
def isna(obj: ExtScalarOrNA) -> TypeIs[NaTType | NAType | None]: ...
@overload
def isna(
    obj: _ObjectT,  # pyright: ignore[reportInvalidTypeVarUse]
) -> bool | np_ndarray_bool: ...

isnull = isna

@overload
def notna(  # type: ignore[overload-overlap] # pyright: ignore[reportOverlappingOverload]
    obj: DataFrame,
) -> DataFrame: ...
@overload
def notna(obj: Series) -> Series[bool]: ...  # type: ignore[overload-overlap]
@overload
def notna(obj: Index | ExtensionArray | list[ScalarT]) -> np_1darray_bool: ...
@overload
def notna(obj: np_ndarray[ShapeT]) -> np_ndarray_bool[ShapeT]: ...
@overload
def notna(obj: list[Any]) -> np_ndarray_bool: ...
@overload
def notna(  # type: ignore[overload-overlap]
    obj: Series | Index | ExtensionArray | np_ndarray | list[Any],
) -> Series[bool] | np_ndarray_bool: ...
@overload
def notna(  # type: ignore[overload-overlap]
    obj: DataFrame | Series | Index | ExtensionArray | np_ndarray | list[Any],
) -> DataFrame | Series[bool] | np_ndarray_bool: ...
@overload
def notna(obj: tuple[Any, ...]) -> bool: ...
@overload
def notna(obj: ExtScalarT | NaTType | NAType | None) -> TypeIs[ExtScalarT]: ...
@overload
def notna(
    obj: _ObjectT,  # pyright: ignore[reportInvalidTypeVarUse]
) -> bool | np_ndarray_bool: ...

notnull = notna
