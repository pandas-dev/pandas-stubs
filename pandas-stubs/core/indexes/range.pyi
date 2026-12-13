from collections.abc import (
    Hashable,
    Sequence,
)
from typing import (
    Any,
    Literal,
    Self,
    overload,
)

import numpy as np
from pandas.core.arrays.boolean import BooleanArray
from pandas.core.base import IndexOpsMixin
from pandas.core.indexes.base import Index
from typing_extensions import override

from pandas._typing import (
    AnyArrayLike,
    Dtype,
    DTypeLike,
    GenericT,
    HashableT,
    MaskType,
    Scalar,
    SupportsDType,
    np_1darray,
    np_1darray_anyint,
    np_1darray_intp,
    np_ndarray_anyint,
    np_ndarray_bool,
)

class RangeIndex(Index[int]):
    def __new__(
        cls,
        start: int | RangeIndex | range | None = None,
        stop: int | None = None,
        step: int | None = None,
        dtype: Dtype | None = None,
        copy: bool = False,
        name: Hashable | None = None,
    ) -> Self: ...
    @classmethod
    def from_range(
        cls, data: range, name: Hashable | None = None, dtype: Dtype | None = None
    ) -> Self: ...
    @property
    def start(self) -> int: ...
    @property
    def stop(self) -> int: ...
    @property
    def step(self) -> int: ...
    @property
    @override
    def dtype(self) -> np.dtype: ...
    @override
    def factorize(
        self, sort: bool = False, use_na_sentinel: bool = True
    ) -> tuple[np_1darray_intp, RangeIndex]: ...
    @override
    def all(self, axis: None = None, out: None = None, keepdims: Literal[False] = False) -> bool: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-method-override]
    @override
    def any(self, axis: None = None, out: None = None, keepdims: Literal[False] = False) -> bool: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-method-override]
    @overload  # type: ignore[override]
    @override
    def union(  # pyrefly: ignore[bad-override]
        self, other: Sequence[int] | Index[int] | Self, sort: bool | None = None
    ) -> Index[int] | Self: ...
    @overload
    def union(  # ty: ignore[incompatible-method-override]
        self, other: Sequence[HashableT] | Index, sort: bool | None = None
    ) -> Index: ...
    @overload  # type: ignore[override]
    @override
    def __getitem__(  # pyrefly: ignore[bad-override]
        self, idx: slice | np_ndarray_anyint | Sequence[int] | Index | MaskType, /
    ) -> Index: ...
    @overload
    def __getitem__(  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]
        self, idx: int, /
    ) -> int: ...
    @override
    def where(  # type: ignore[override] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-method-override]
        self,
        cond: Sequence[bool] | np_ndarray_bool | BooleanArray | IndexOpsMixin[bool],
        other: Scalar | AnyArrayLike | None = None,
    ) -> Index: ...
    @overload  # type: ignore[override]
    @override
    def to_numpy(  # pyrefly: ignore[bad-override]
        self,
        dtype: None = None,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray_anyint: ...
    @overload
    def to_numpy(
        self,
        dtype: np.dtype[GenericT] | SupportsDType[GenericT] | type[GenericT],
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray[GenericT]: ...
    @overload
    def to_numpy(  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]
        self,
        dtype: DTypeLike,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray: ...
