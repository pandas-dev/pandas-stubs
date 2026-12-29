from collections.abc import (
    Iterator,
    Sequence,
)
from enum import Enum
from typing import (
    Any,
    Literal,
    Protocol,
    Self,
    TypeAlias,
    final,
    overload,
    type_check_only,
)

from pandas.core.arraylike import OpsMixin
from pandas.core.arrays import ExtensionArray
from pandas.core.series import Series
from typing_extensions import override

from pandas._libs.lib import NoDefault
from pandas._libs.missing import NAType
from pandas._libs.sparse import SparseIndex
from pandas._typing import (
    AnyArrayLikeInt,
    Axis,
    AxisInt,
    ListLike,
    NpDtype,
    NpDtypeNoStr,
    Scalar,
    ScalarIndexer,
    SequenceIndexer,
    np_1darray,
    np_1darray_int32,
)

from pandas.core.dtypes.dtypes import SparseDtype

SparseIndexKind: TypeAlias = Literal["integer", "block"]
_SparseData: TypeAlias = ListLike | Sequence[float | complex] | Iterator[Scalar]

@type_check_only
class _SparseMatrixLike(Protocol):
    @property
    def shape(self, /) -> tuple[int, int]: ...

@final
class ellipsis(Enum):
    Ellipsis = "..."

class SparseArray(OpsMixin, ExtensionArray):
    def __init__(
        self,
        data: _SparseData,
        sparse_index: SparseIndex | NoDefault | None = ...,
        fill_value: Scalar | NAType | None = None,
        kind: SparseIndexKind = "integer",
        dtype: NpDtypeNoStr | SparseDtype | None = None,
        copy: bool = False,
    ) -> None: ...
    @classmethod
    def from_indices(
        cls,
        data: _SparseData,
        indices: AnyArrayLikeInt | Sequence[int],
        length: int,
        fill_value: Scalar | NAType | None = None,
        kind: SparseIndexKind = "integer",
        dtype: NpDtype | None = None,
    ) -> Self: ...
    @classmethod
    def from_spmatrix(cls, data: _SparseMatrixLike) -> Self: ...
    def __array__(
        self, dtype: NpDtype | None = None, copy: bool | None = None
    ) -> np_1darray: ...
    @property
    def sp_index(self) -> SparseIndex: ...
    @property
    def sp_values(self) -> np_1darray: ...
    @property
    @override
    def dtype(self) -> SparseDtype: ...
    @property
    def fill_value(self) -> Any: ...
    @fill_value.setter
    def fill_value(self, value: Any) -> None: ...
    @property
    def kind(self) -> SparseIndexKind: ...
    @property
    def density(self) -> float: ...
    @property
    def npoints(self) -> int: ...
    @override
    def shift(self, periods: int = 1, fill_value: Scalar | None = None) -> Self: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-method-override]
    @override
    def unique(self) -> Self: ...
    def value_counts(self, dropna: bool = True) -> Series[int]: ...
    @overload
    @override
    def __getitem__(self, key: ScalarIndexer, /) -> Any: ...
    @overload
    def __getitem__(
        self, key: SequenceIndexer | tuple[int | ellipsis, ...], /
    ) -> Self: ...
    def to_dense(self) -> np_1darray: ...
    def nonzero(self) -> tuple[np_1darray_int32]: ...
    def all(self, axis: Axis | None = None, *args: Any, **kwargs: Any) -> bool: ...
    def any(self, axis: AxisInt = 0, *args: Any, **kwargs: Any) -> bool: ...
    def sum(
        self,
        axis: AxisInt = 0,
        min_count: int = 0,
        skipna: bool = True,
        *args: Any,
        **kwargs: Any,
    ) -> Scalar: ...
    def cumsum(self, axis: AxisInt = 0, *args: Any, **kwargs: Any) -> Self: ...
    def mean(self, axis: AxisInt = 0, *args: Any, **kwargs: Any) -> Self: ...
    @property
    def T(self) -> Self: ...
    def __abs__(self) -> Self: ...
