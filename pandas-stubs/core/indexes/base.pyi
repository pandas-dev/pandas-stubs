from builtins import str as _str
from collections.abc import (
    Callable,
    Hashable,
    Iterable,
    Sequence,
)
from datetime import (
    datetime,
    timedelta,
)
from pathlib import Path
from typing import (
    Any,
    ClassVar,
    Literal,
    Never,
    Self,
    TypeAlias,
    final,
    overload,
)

from _typeshed import (
    SupportsAdd,
    SupportsDunderGE,
    SupportsDunderGT,
    SupportsDunderLE,
    SupportsDunderLT,
    SupportsGetItem,
    SupportsMul,
    SupportsRAdd,
    SupportsRMul,
)
import numpy as np
from pandas._stubs_only import (
    ArrayIndexBoolIntNoSeq,
    ArrayIndexBoolNoSeq,
    ArrayIndexTimedeltaNoSeq,
    ElementOpsMixin,
    IndexComplex,
    IndexReal,
    NumpyRealScalar,
    OrderableT,
    ScalarArrayIndexComplex,
    ScalarArrayIndexJustComplex,
    ScalarArrayIndexJustFloat,
    ScalarArrayIndexJustInt,
    ScalarArrayIndexReal,
    ScalarArrayIndexTimedelta,
    Supports_ProtoAdd,
    Supports_ProtoFloorDiv,
    Supports_ProtoMul,
    Supports_ProtoRAdd,
    Supports_ProtoRFloorDiv,
    Supports_ProtoRMul,
    Supports_ProtoRSub,
    Supports_ProtoRTrueDiv,
    Supports_ProtoSub,
    Supports_ProtoTrueDiv,
    SupportsSelfSub,
    T_contra,
)
from pandas.core.arrays.boolean import (
    BooleanArray,
    BooleanDtype,
)
from pandas.core.arrays.floating import FloatingArray
from pandas.core.base import (
    T_INTERVAL_NP,
    IndexOpsMixin,
)
from pandas.core.frame import DataFrame
from pandas.core.indexes.category import CategoricalIndex
from pandas.core.indexes.datetimes import DatetimeIndex
from pandas.core.indexes.frozen import FrozenList
from pandas.core.indexes.interval import IntervalIndex
from pandas.core.indexes.multi import MultiIndex
from pandas.core.indexes.period import PeriodIndex
from pandas.core.indexes.timedeltas import TimedeltaIndex
from pandas.core.series import Series
from pandas.core.strings.accessor import StrDescriptor
from typing_extensions import override

from pandas._libs.interval import Interval
from pandas._libs.lib import NoDefault
from pandas._libs.tslibs import BaseOffset
from pandas._libs.tslibs.period import Period
from pandas._libs.tslibs.timedeltas import Timedelta
from pandas._libs.tslibs.timestamps import Timestamp
from pandas._typing import (
    C2,
    S1,
    S2,
    S2_NSDT,
    T_COMPLEX,
    AnyAll,
    AnyArrayLike,
    AnyArrayLikeInt,
    ArrayLike,
    AxesData,
    Axis,
    BuiltinBooleanDtypeArg,
    BuiltinBytesDtypeArg,
    BuiltinComplexDtypeArg,
    BuiltinFloatDtypeArg,
    BuiltinIntDtypeArg,
    BuiltinObjectDtypeArg,
    BuiltinStrDtypeArg,
    CategoryDtypeArg,
    ComplexDtypeArg,
    DropKeep,
    Dtype,
    DtypeArg,
    DTypeLike,
    DtypeObj,
    GenericT,
    HashableT,
    IgnoreRaise,
    IndexReplaceValue,
    IntDtypeArg,
    JoinHow,
    Label,
    Level,
    MaskType,
    NaPosition,
    NDArrayT,
    NumpyBooleanDtypeArg,
    NumpyBytesDtypeArg,
    NumpyComplexDtypeArg,
    NumpyFloat16DtypeArg,
    NumpyFloatNot16DtypeArg,
    NumpyIntDtypeArg,
    NumpyNotTimeDtypeArg,
    NumpyObjectDtypeArg,
    NumpyStrDtypeArg,
    NumpyTimedeltaDtypeArg,
    NumpyTimestampDtypeArg,
    NumpyUIntDtypeArg,
    PandasFloatDtypeArg,
    PyArrowFloatDtypeArg,
    ReindexMethod,
    Renamer,
    S2_contra,
    Scalar,
    SequenceNotStr,
    SliceType,
    SupportsDType,
    TakeIndexer,
    TimedeltaDtypeArg,
    TimestampDtypeArg,
    UIntDtypeArg,
    np_1darray,
    np_1darray_anyint,
    np_1darray_bool,
    np_1darray_bytes,
    np_1darray_complex,
    np_1darray_dt,
    np_1darray_float,
    np_1darray_int64,
    np_1darray_intp,
    np_1darray_object,
    np_1darray_str,
    np_1darray_td,
    np_ndarray,
    np_ndarray_anyint,
    np_ndarray_bool,
    np_ndarray_complex,
    np_ndarray_dt,
    np_ndarray_float,
    np_ndarray_str,
    np_ndarray_td,
    type_t,
)

from pandas.core.dtypes.dtypes import PeriodDtype

FloatNotNumpy16DtypeArg: TypeAlias = (
    BuiltinFloatDtypeArg
    | PandasFloatDtypeArg
    | NumpyFloatNot16DtypeArg
    | PyArrowFloatDtypeArg
)

_FloatIndexOrderingOperand: TypeAlias = (
    float
    | NumpyRealScalar
    | Sequence[float | NumpyRealScalar]
    | np_ndarray_bool
    | np_ndarray_anyint
    | np_ndarray_float
    | IndexReal
)

class InvalidIndexError(Exception): ...

class Index(IndexOpsMixin[S1], ElementOpsMixin[S1]):
    __hash__: ClassVar[None]  # type: ignore[assignment] # pyright: ignore[reportIncompatibleMethodOverride]
    # overloads with additional dtypes
    @overload
    def __new__(  # pyright: ignore[reportOverlappingOverload]
        cls,
        data: Sequence[bool | np.bool_] | IndexOpsMixin[bool] | np_ndarray_bool,
        *,
        dtype: Literal["bool"] | type_t[bool | np.bool_] | None = None,
        copy: bool = False,
        name: Hashable = None,
        tupleize_cols: bool = True,
    ) -> Index[bool]: ...
    @overload
    def __new__(
        cls,
        data: Sequence[int | np.integer] | IndexOpsMixin[int] | np_ndarray_anyint,
        *,
        dtype: Literal["int"] | type_t[int | np.integer] | None = None,
        copy: bool = False,
        name: Hashable = None,
        tupleize_cols: bool = True,
    ) -> Index[int]: ...
    @overload
    def __new__(
        cls,
        data: AxesData,
        *,
        dtype: Literal["int"] | type_t[int | np.integer],
        copy: bool = False,
        name: Hashable = None,
        tupleize_cols: bool = True,
    ) -> Index[int]: ...
    @overload
    def __new__(
        cls,
        data: Sequence[float | np.floating] | np_ndarray_float | FloatingArray,
        dtype: None = None,
        copy: bool = False,
        name: Hashable = None,
        tupleize_cols: bool = True,
    ) -> Index[float]: ...
    @overload
    def __new__(
        cls,
        data: AxesData = ...,
        *,
        dtype: NumpyFloat16DtypeArg,
        copy: bool = ...,
        name: Hashable = ...,
        tupleize_cols: bool = ...,
    ) -> Never: ...
    @overload
    def __new__(
        cls,
        data: AxesData,
        dtype: FloatNotNumpy16DtypeArg,
        copy: bool = False,
        name: Hashable = None,
        tupleize_cols: bool = True,
    ) -> Index[float]: ...
    @overload
    def __new__(
        cls,
        data: (
            Sequence[complex | np.complexfloating]
            | IndexOpsMixin[complex]
            | np_ndarray_complex
        ),
        *,
        dtype: Literal["complex"] | type_t[complex | np.complexfloating] | None = None,
        copy: bool = False,
        name: Hashable = None,
        tupleize_cols: bool = True,
    ) -> Index[complex]: ...
    @overload
    def __new__(
        cls,
        data: AxesData,
        *,
        dtype: Literal["complex"] | type_t[complex | np.complexfloating],
        copy: bool = False,
        name: Hashable = None,
        tupleize_cols: bool = True,
    ) -> Index[complex]: ...
    # special overloads with dedicated Index-subclasses
    @overload
    def __new__(
        cls,
        data: (
            Sequence[np.datetime64 | datetime] | IndexOpsMixin[datetime] | DatetimeIndex
        ),
        *,
        dtype: TimestampDtypeArg | None = None,
        copy: bool = False,
        name: Hashable = None,
        tupleize_cols: bool = True,
    ) -> DatetimeIndex: ...
    @overload
    def __new__(
        cls,
        data: AxesData,
        *,
        dtype: TimestampDtypeArg,
        copy: bool = False,
        name: Hashable = None,
        tupleize_cols: bool = True,
    ) -> DatetimeIndex: ...
    @overload
    def __new__(
        cls,
        data: Sequence[Period] | IndexOpsMixin[Period],
        *,
        dtype: PeriodDtype | None = None,
        copy: bool = False,
        name: Hashable = None,
        tupleize_cols: bool = True,
    ) -> PeriodIndex: ...
    @overload
    def __new__(
        cls,
        data: AxesData,
        *,
        dtype: PeriodDtype,
        copy: bool = False,
        name: Hashable = None,
        tupleize_cols: bool = True,
    ) -> PeriodIndex: ...
    @overload
    def __new__(
        cls,
        data: Sequence[np.timedelta64 | timedelta] | IndexOpsMixin[timedelta],
        *,
        dtype: TimedeltaDtypeArg | None = None,
        copy: bool = False,
        name: Hashable = None,
        tupleize_cols: bool = True,
    ) -> TimedeltaIndex: ...
    @overload
    def __new__(
        cls,
        data: AxesData,
        *,
        dtype: TimedeltaDtypeArg,
        copy: bool = False,
        name: Hashable = None,
        tupleize_cols: bool = True,
    ) -> TimedeltaIndex: ...
    @overload
    def __new__(
        cls,
        data: AxesData,
        *,
        dtype: CategoryDtypeArg,
        copy: bool = False,
        name: Hashable = None,
        tupleize_cols: bool = True,
    ) -> CategoricalIndex: ...
    @overload
    def __new__(
        cls,
        data: Sequence[Interval[OrderableT]] | IndexOpsMixin[Interval[OrderableT]],
        *,
        dtype: Literal["Interval"] | None = None,
        copy: bool = False,
        name: Hashable = None,
        tupleize_cols: bool = True,
    ) -> IntervalIndex[Interval[OrderableT]]: ...
    @overload
    def __new__(
        cls,
        data: AxesData,
        *,
        dtype: Literal["Interval"],
        copy: bool = False,
        name: Hashable = None,
        tupleize_cols: bool = True,
    ) -> IntervalIndex[Interval]: ...
    @overload
    def __new__(
        cls,
        data: Iterable[tuple[Any, ...]],
        *,
        dtype: Dtype | None = None,
        copy: bool = False,
        name: Hashable = None,
        tupleize_cols: Literal[True] = True,
    ) -> MultiIndex: ...
    # generic overloads
    @overload
    def __new__(
        cls,
        data: Iterable[S1] | IndexOpsMixin[S1],
        *,
        dtype: type[S1] | None = None,
        copy: bool = False,
        name: Hashable = None,
        tupleize_cols: bool = True,
    ) -> Self: ...
    @overload
    def __new__(
        cls,
        data: AxesData | None = None,
        *,
        dtype: type[S1],
        copy: bool = False,
        name: Hashable = None,
        tupleize_cols: bool = True,
    ) -> Self: ...
    # fallback overload
    @overload
    def __new__(
        cls,
        data: AxesData,
        *,
        dtype: Dtype | None = None,
        copy: bool = False,
        name: Hashable = None,
        tupleize_cols: bool = True,
    ) -> Self: ...
    str = StrDescriptor()
    @final
    def is_(self, other: Any) -> bool: ...
    def __len__(self) -> int: ...
    def __array_ufunc__(
        self, ufunc: np.ufunc, method: _str, *inputs: Any, **kwargs: Any
    ) -> Any: ...
    def __array__(
        self, dtype: _str | np.dtype | None = None, copy: bool | None = None
    ) -> np_1darray: ...
    @property
    def dtype(self) -> DtypeObj: ...
    @final
    def ravel(self, order: Literal["K", "A", "C", "F"] = "C") -> Self: ...
    @overload
    def view(self, cls: None = None) -> Self: ...
    @overload
    def view(self, cls: type[NDArrayT]) -> NDArrayT: ...
    @overload
    def view(
        self,
        cls: NumpyNotTimeDtypeArg | NumpyTimedeltaDtypeArg | NumpyTimestampDtypeArg,
    ) -> np_1darray: ...
    @overload
    def astype(self, dtype: NumpyFloat16DtypeArg, copy: bool = True) -> Never: ...
    @overload
    def astype(
        self, dtype: IntDtypeArg | UIntDtypeArg, copy: bool = True
    ) -> Index[int]: ...
    @overload
    def astype(
        self, dtype: FloatNotNumpy16DtypeArg, copy: bool = True
    ) -> Index[float]: ...
    @overload
    def astype(self, dtype: ComplexDtypeArg, copy: bool = True) -> Index[complex]: ...
    @overload
    def astype(self, dtype: DtypeArg, copy: bool = True) -> Index: ...
    def take(
        self,
        indices: TakeIndexer,
        axis: Axis = 0,
        allow_fill: bool = True,
        fill_value: Scalar | None = None,
        **kwargs: Any,
    ) -> Self: ...
    def repeat(
        self, repeats: int | AnyArrayLikeInt | Sequence[int], axis: None = None
    ) -> Self: ...
    def copy(self, name: Hashable = None, deep: bool = False) -> Self: ...
    def to_series(
        self, index: Index | None = None, name: Hashable | None = None
    ) -> Series[S1]: ...
    def to_frame(self, index: bool = True, name: Hashable = ...) -> DataFrame: ...
    def to_flat_index(self) -> Self: ...
    @property
    def name(self) -> Hashable | None: ...
    @name.setter
    def name(self, value: Hashable) -> None: ...
    @property
    def names(self) -> FrozenList[Hashable | None]: ...
    @names.setter
    def names(self, names: SequenceNotStr[Hashable | None]) -> None: ...
    def set_names(
        self,
        names: Hashable | Sequence[Hashable],
        *,
        level: Level | Sequence[Level] | None = None,
        inplace: bool = False,
    ) -> Self: ...
    @overload
    def rename(self, name: Hashable, *, inplace: Literal[False] = False) -> Self: ...
    @overload
    def rename(self, name: Hashable, *, inplace: Literal[True]) -> None: ...
    @property
    def nlevels(self) -> int: ...
    def get_level_values(self, level: int | _str) -> Index: ...
    @property
    def has_duplicates(self) -> bool: ...
    @property
    def inferred_type(self) -> _str: ...
    @final
    def isna(self) -> Index[bool]: ...
    @final
    def notna(self) -> Index[bool]: ...
    def fillna(self, value: Scalar) -> Index: ...
    def dropna(self, how: AnyAll = "any") -> Self: ...
    def unique(self, level: Hashable | None = None) -> Self: ...
    @override
    def drop_duplicates(self, *, keep: DropKeep = "first") -> Self: ...
    def droplevel(self, level: Sequence[Never]) -> Self: ...
    def duplicated(self, keep: DropKeep = "first") -> np_1darray_bool: ...
    def any(
        self, axis: None = None, out: None = None, keepdims: Literal[False] = False
    ) -> np.bool: ...
    def all(
        self, axis: None = None, out: None = None, keepdims: Literal[False] = False
    ) -> np.bool: ...
    @override
    def __and__(self, other: Never, /) -> Never: ...
    @override
    def __rand__(self, other: Never, /) -> Never: ...
    @override
    def __or__(self, other: Never, /) -> Never: ...
    @override
    def __ror__(self, other: Never, /) -> Never: ...
    @override
    def __xor__(self, other: Never, /) -> Never: ...
    @override
    def __rxor__(self, other: Never, /) -> Never: ...
    def __neg__(self) -> Self: ...
    @final
    def __nonzero__(self) -> None: ...
    __bool__ = ...
    def union(
        self, other: list[HashableT] | Self, sort: bool | None = None
    ) -> Self: ...
    def intersection(
        self, other: list[S1] | Self, sort: bool | None = False
    ) -> Self: ...
    def difference(self, other: list[Any] | Self, sort: bool | None = None) -> Self: ...
    @overload
    def diff(self: Index[bool], periods: int = ...) -> Index: ...
    @overload
    def diff(self: Index[int], periods: int = ...) -> Index[float]: ...
    @overload
    def diff(self: Index[BooleanDtype], periods: int = ...) -> Index[BooleanDtype]: ...
    @overload
    def diff(
        self: SupportsGetItem[int, SupportsSelfSub[S2]], periods: int = ...
    ) -> Index[S2]: ...
    def symmetric_difference(
        self,
        other: list[S1] | Self,
        result_name: Hashable = None,
        sort: bool | None = None,
    ) -> Self: ...
    def get_loc(self, key: Label) -> int | slice | np_1darray_bool: ...
    def get_indexer(
        self,
        target: Index,
        method: ReindexMethod | None = None,
        limit: int | None = None,
        tolerance: Scalar | AnyArrayLike | Sequence[Scalar] | None = None,
    ) -> np_1darray_intp: ...
    def reindex(
        self,
        target: Iterable[Any],
        method: ReindexMethod | None = None,
        level: int | None = None,
        limit: int | None = None,
        tolerance: Scalar | AnyArrayLike | Sequence[Scalar] | None = None,
    ) -> tuple[Index, np_1darray_intp | None]: ...
    @overload
    def join(
        self,
        other: Index,
        *,
        how: JoinHow = "left",
        level: Level | None = None,
        return_indexers: Literal[True],
        sort: bool = False,
    ) -> tuple[Index, np_1darray_intp | None, np_1darray_intp | None]: ...
    @overload
    def join(
        self,
        other: Index,
        *,
        how: JoinHow = "left",
        level: Level | None = None,
        return_indexers: Literal[False] = False,
        sort: bool = False,
    ) -> Index: ...
    @property
    def values(self) -> np_1darray: ...
    def memory_usage(self, deep: bool = False) -> int: ...
    def replace(
        self,
        to_replace: IndexReplaceValue = None,
        value: IndexReplaceValue | NoDefault = ...,
        regex: IndexReplaceValue = False,
    ) -> Index: ...
    @overload
    def where(
        self,
        cond: Sequence[bool] | np_ndarray_bool | BooleanArray | IndexOpsMixin[bool],
        other: S1 | Series[S1] | Self,
    ) -> Self: ...
    @overload
    def where(
        self,
        cond: Sequence[bool] | np_ndarray_bool | BooleanArray | IndexOpsMixin[bool],
        other: Scalar | AnyArrayLike | None = None,
    ) -> Index: ...
    def __contains__(self, key: Hashable, /) -> bool: ...
    @overload
    def __getitem__(
        self, idx: slice | np_ndarray_anyint | Sequence[int] | Index | MaskType, /
    ) -> Self: ...
    @overload
    def __getitem__(self, idx: int | tuple[np_ndarray_anyint, ...], /) -> S1: ...
    @overload
    def append(
        self: Index[C2], other: Index[C2] | Sequence[Index[C2]]
    ) -> Index[C2]: ...
    @overload
    def append(self, other: Index | Sequence[Index]) -> Index: ...
    def putmask(
        self,
        mask: Sequence[bool] | np_ndarray_bool | BooleanArray | IndexOpsMixin[bool],
        value: Scalar,
    ) -> Index: ...
    def equals(self, other: Any) -> bool: ...
    @final
    def identical(self, other: Any) -> bool: ...
    @final
    def asof(self, label: Scalar) -> Scalar: ...
    def asof_locs(
        self, where: DatetimeIndex, mask: np_ndarray_bool
    ) -> np_1darray_intp: ...
    @overload
    def sort_values(
        self,
        *,
        return_indexer: Literal[False] = False,
        ascending: bool = True,
        na_position: NaPosition = "last",
        key: Callable[[Index], Index] | None = None,
    ) -> Self: ...
    @overload
    def sort_values(
        self,
        *,
        return_indexer: Literal[True],
        ascending: bool = True,
        na_position: NaPosition = "last",
        key: Callable[[Index], Index] | None = None,
    ) -> tuple[Self, np_1darray_intp]: ...
    def argsort(self, *args: Any, **kwargs: Any) -> np_1darray_intp: ...
    def get_indexer_non_unique(
        self, target: Index
    ) -> tuple[np_1darray_intp, np_1darray_intp]: ...
    @final
    def get_indexer_for(self, target: Index) -> np_1darray_intp: ...
    def map(
        self, mapper: Renamer, na_action: Literal["ignore"] | None = None
    ) -> Index: ...
    def isin(
        self, values: Iterable[Any], level: Level | None = None
    ) -> np_1darray_bool: ...
    def slice_indexer(
        self,
        start: Label | None = None,
        end: Label | None = None,
        step: int | None = None,
    ) -> slice: ...
    def get_slice_bound(self, label: Scalar, side: Literal["left", "right"]) -> int: ...
    def slice_locs(
        self, start: SliceType = None, end: SliceType = None, step: int | None = None
    ) -> tuple[int | np.intp, int | np.intp]: ...
    def delete(
        self, loc: np.integer | int | AnyArrayLikeInt | Sequence[int]
    ) -> Self: ...
    @overload
    def insert(self, loc: int, item: S1) -> Self: ...
    @overload
    def insert(self, loc: int, item: object) -> Index: ...
    def drop(
        self,
        labels: IndexOpsMixin | np_ndarray | Iterable[Hashable],
        errors: IgnoreRaise = "raise",
    ) -> Self: ...
    @property
    @override
    def shape(self) -> tuple[int, ...]: ...
    # Extra methods from old stubs
    @override
    def __eq__(self, other: object, /) -> np_1darray_bool: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-method-override]
    @override
    def __ne__(self, other: object, /) -> np_1darray_bool: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-method-override]
    # The ordering operand is intentionally unconstrained: Index subclasses such
    # as IntervalIndex order generic IntervalT values, which checkers cannot
    # prove compatible with S1.
    @overload  # type: ignore[override]
    @override
    def __le__(  # pyrefly: ignore[bad-override]
        self: Index[float],
        other: _FloatIndexOrderingOperand,
        /,
    ) -> np_1darray_bool: ...
    @overload
    def __le__(  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]
        self: Iterable[SupportsDunderLE[Any]], other: Index[S1] | S1, /
    ) -> np_1darray_bool: ...
    @overload  # type: ignore[override]
    @override
    def __ge__(  # pyrefly: ignore[bad-override]
        self: Index[float],
        other: _FloatIndexOrderingOperand,
        /,
    ) -> np_1darray_bool: ...
    @overload
    def __ge__(  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]
        self: Iterable[SupportsDunderGE[Any]], other: Index[S1] | S1, /
    ) -> np_1darray_bool: ...
    @overload  # type: ignore[override]
    @override
    def __lt__(  # pyrefly: ignore[bad-override]
        self: Index[float],
        other: _FloatIndexOrderingOperand,
        /,
    ) -> np_1darray_bool: ...
    @overload
    def __lt__(  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]
        self: Iterable[SupportsDunderLT[Any]], other: Index[S1] | S1, /
    ) -> np_1darray_bool: ...
    @overload  # type: ignore[override]
    @override
    def __gt__(  # pyrefly: ignore[bad-override]
        self: Index[float],
        other: _FloatIndexOrderingOperand,
        /,
    ) -> np_1darray_bool: ...
    @overload
    def __gt__(  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]
        self: Iterable[SupportsDunderGT[Any]], other: Index[S1] | S1, /
    ) -> np_1darray_bool: ...
    @overload
    def __add__(self: Index[Never], other: _str, /) -> Index[_str]: ...
    @overload
    def __add__(
        self: Index[Never],
        other: complex | Period | ArrayLike | SequenceNotStr[S1] | Index,
        /,
    ) -> Index: ...
    @overload
    def __add__(self, other: Index[Never], /) -> Index: ...
    @overload
    def __add__(
        self: Index[_str],
        other: (
            np_ndarray_bool | np_ndarray_anyint | np_ndarray_float | np_ndarray_complex
        ),
        /,
    ) -> Never: ...
    @overload
    def __add__(
        self: Index[_str],
        other: _str | SequenceNotStr[_str] | np_ndarray_str | Index[_str],
        /,
    ) -> Index[_str]: ...
    @overload
    def __add__(
        self: Index[T_COMPLEX], other: np_ndarray_bool | Index[bool], /
    ) -> Index[T_COMPLEX]: ...
    @overload
    def __add__(
        self: Index[bool], other: np_ndarray_anyint | Index[int], /
    ) -> Index[int]: ...
    @overload
    def __add__(
        self: Index[T_COMPLEX], other: np_ndarray_anyint | Index[int], /
    ) -> Index[T_COMPLEX]: ...
    @overload
    def __add__(
        self: Index[bool] | Index[int], other: np_ndarray_float | Index[float], /
    ) -> Index[float]: ...
    @overload
    def __add__(
        self: Index[T_COMPLEX], other: np_ndarray_float | Index[float], /
    ) -> Index[T_COMPLEX]: ...
    @overload
    def __add__(
        self: Index[T_COMPLEX], other: np_ndarray_complex | Index[complex], /
    ) -> Index[complex]: ...
    @overload
    def __add__(
        self: Supports_ProtoAdd[T_contra, S2], other: T_contra | Sequence[T_contra], /
    ) -> Index[S2]: ...
    @overload
    def __add__(
        self: Index[S2_contra],
        other: (
            SupportsRAdd[S2_contra, S2_NSDT]
            | Sequence[SupportsRAdd[S2_contra, S2_NSDT]]
        ),
        /,
    ) -> Index[S2_NSDT]: ...
    @overload
    def __radd__(self: Index[Never], other: _str, /) -> Index[_str]: ...
    @overload
    def __radd__(
        self: Index[Never],
        other: complex | Period | ArrayLike | SequenceNotStr[S1] | Index,
        /,
    ) -> Index: ...
    @overload
    def __radd__(self, other: Index[Never], /) -> Index: ...
    @overload
    def __radd__(
        self: Index[_str],
        other: (
            np_ndarray_bool | np_ndarray_anyint | np_ndarray_float | np_ndarray_complex
        ),
        /,
    ) -> Never: ...
    @overload
    def __radd__(
        self: Index[_str],
        other: _str | SequenceNotStr[_str] | np_ndarray_str | Index[_str],
        /,
    ) -> Index[_str]: ...
    @overload
    def __radd__(
        self: Index[T_COMPLEX], other: np_ndarray_bool | Index[bool], /
    ) -> Index[T_COMPLEX]: ...
    @overload
    def __radd__(
        self: Index[bool], other: np_ndarray_anyint | Index[int], /
    ) -> Index[int]: ...
    @overload
    def __radd__(
        self: Index[T_COMPLEX], other: np_ndarray_anyint | Index[int], /
    ) -> Index[T_COMPLEX]: ...
    @overload
    def __radd__(
        self: Index[bool] | Index[int], other: np_ndarray_float | Index[float], /
    ) -> Index[float]: ...
    @overload
    def __radd__(
        self: Index[T_COMPLEX], other: np_ndarray_float | Index[float], /
    ) -> Index[T_COMPLEX]: ...
    @overload
    def __radd__(
        self: Index[T_COMPLEX], other: np_ndarray_complex | Index[complex], /
    ) -> Index[complex]: ...
    @overload
    def __radd__(
        self: Supports_ProtoRAdd[T_contra, S2], other: T_contra | Sequence[T_contra], /
    ) -> Index[S2]: ...
    @overload
    def __radd__(
        self: Index[S2_contra],
        other: (
            SupportsAdd[S2_contra, S2_NSDT] | Sequence[SupportsAdd[S2_contra, S2_NSDT]]
        ),
        /,
    ) -> Index[S2_NSDT]: ...
    @overload
    def __sub__(self: Index[Never], other: DatetimeIndex, /) -> Never: ...
    @overload
    def __sub__(  # type: ignore[overload-overlap]
        self: Index[Never], other: complex | ArrayLike | SequenceNotStr[S1] | Index, /
    ) -> Index: ...
    @overload
    def __sub__(self, other: Index[Never], /) -> Index: ...
    # Must precede `Supports_ProtoSub`: mypy and pyrefly match it for `bool` (python/mypy#20061, facebook/pyrefly#5089)
    @overload
    def __sub__(self: Index[bool], other: bool | SequenceNotStr[bool], /) -> Never: ...
    @overload
    def __sub__(self: Index[int], other: ArrayIndexBoolNoSeq, /) -> Index[int]: ...
    @overload
    def __sub__(
        self: Index[bool] | Index[int], other: ScalarArrayIndexJustInt, /
    ) -> Index[int]: ...
    @overload
    def __sub__(
        self: Index[float], other: ArrayIndexBoolIntNoSeq, /
    ) -> Index[float]: ...
    @overload
    def __sub__(
        self: Index[complex], other: ArrayIndexBoolIntNoSeq, /
    ) -> Index[complex]: ...
    @overload
    def __sub__(
        self: Index[bool] | Index[int], other: ScalarArrayIndexJustFloat, /
    ) -> Index[float]: ...
    @overload
    def __sub__(
        self: Index[T_COMPLEX], other: ScalarArrayIndexJustFloat, /
    ) -> Index[T_COMPLEX]: ...
    @overload
    def __sub__(
        self: IndexComplex, other: ScalarArrayIndexJustComplex, /
    ) -> Index[complex]: ...
    # `-` follows `/`, not `+`/`*`: only the internal, self-bound
    # `Supports_ProtoSub` plus explicit `Never` guards, with no external
    # `_typeshed.Supports*` overload. `bool <: int` plus `Index[bool]`'s
    # `Never`-guarded dunders structurally satisfy `SupportsRSub[bool, Never]`,
    # so an external `Supports*` overload would greedily capture `Index[bool]`
    # and resolve the invalid `Index[bool] - Index[bool]` to `Index[Never]`.
    # See ADR-0023.
    @overload
    def __sub__(
        self: Supports_ProtoSub[T_contra, S2], other: T_contra | Sequence[T_contra], /
    ) -> Index[S2]: ...
    @overload
    def __rsub__(self: Index[Never], other: DatetimeIndex, /) -> Never: ...  # type: ignore[misc]
    @overload
    def __rsub__(  # type: ignore[overload-overlap]
        self: Index[Never], other: complex | ArrayLike | SequenceNotStr[S1] | Index, /
    ) -> Index: ...
    @overload
    def __rsub__(self, other: Index[Never], /) -> Index: ...
    # Must precede `Supports_ProtoRSub`: mypy and pyrefly match it for `bool` (python/mypy#20061, facebook/pyrefly#5089)
    @overload
    def __rsub__(self: Index[bool], other: bool | SequenceNotStr[bool], /) -> Never: ...
    @overload
    def __rsub__(self: Index[int], other: ArrayIndexBoolNoSeq, /) -> Index[int]: ...
    @overload
    def __rsub__(
        self: Index[bool] | Index[int], other: ScalarArrayIndexJustInt, /
    ) -> Index[int]: ...
    @overload
    def __rsub__(  # type: ignore[misc]
        self: Index[float], other: ArrayIndexBoolIntNoSeq, /
    ) -> Index[float]: ...
    @overload
    def __rsub__(
        self: Index[complex], other: ArrayIndexBoolIntNoSeq, /
    ) -> Index[complex]: ...
    @overload
    def __rsub__(
        self: Index[bool] | Index[int], other: ScalarArrayIndexJustFloat, /
    ) -> Index[float]: ...
    @overload
    def __rsub__(
        self: Index[T_COMPLEX], other: ScalarArrayIndexJustFloat, /
    ) -> Index[T_COMPLEX]: ...
    @overload
    def __rsub__(
        self: IndexComplex, other: ScalarArrayIndexJustComplex, /
    ) -> Index[complex]: ...
    # `-` follows `/`, not `+`/`*`: only the internal, self-bound
    # `Supports_ProtoRSub` plus explicit `Never` guards, with no external
    # `_typeshed.Supports*` overload. `bool <: int` plus `Index[bool]`'s
    # `Never`-guarded dunders structurally satisfy `SupportsSub[bool, Never]`,
    # so an external `Supports*` overload would greedily capture `Index[bool]`
    # and resolve the invalid `Index[bool] - Index[bool]` to `Index[Never]`.
    # See ADR-0023.
    @overload
    def __rsub__(
        self: Supports_ProtoRSub[T_contra, S2], other: T_contra | Sequence[T_contra], /
    ) -> Index[S2]: ...
    @overload
    def __mul__(
        self: Index[Never], other: complex | ArrayLike | SequenceNotStr[S1] | Index, /
    ) -> Index: ...
    @overload
    def __mul__(self, other: Index[Never], /) -> Index: ...
    @overload
    def __mul__(self, other: np_ndarray_dt, /) -> Never: ...
    @overload
    def __mul__(
        self: Index[bool] | Index[complex], other: np_ndarray_td, /
    ) -> Never: ...
    @overload
    def __mul__(
        self: Index[int] | Index[float],
        other: timedelta | Sequence[Timedelta] | np.timedelta64 | np_ndarray_td,
        /,
    ) -> TimedeltaIndex: ...
    @overload
    def __mul__(
        self: Index[_str],
        other: (
            np_ndarray_bool
            | np_ndarray_float
            | np_ndarray_complex
            | np_ndarray_dt
            | np_ndarray_td
        ),
        /,
    ) -> Never: ...
    @overload
    def __mul__(
        self: Index[_str], other: np_ndarray_anyint | Index[int], /
    ) -> Index[_str]: ...
    @overload
    def __mul__(
        self: Index[T_COMPLEX], other: np_ndarray_bool | Index[bool], /
    ) -> Index[T_COMPLEX]: ...
    @overload
    def __mul__(
        self: Index[bool], other: np_ndarray_anyint | Index[int], /
    ) -> Index[int]: ...
    @overload
    def __mul__(
        self: Index[T_COMPLEX], other: np_ndarray_anyint | Index[int], /
    ) -> Index[T_COMPLEX]: ...
    @overload
    def __mul__(
        self: Index[bool] | Index[int], other: np_ndarray_float | Index[float], /
    ) -> Index[float]: ...
    @overload
    def __mul__(
        self: Index[T_COMPLEX], other: np_ndarray_float | Index[float], /
    ) -> Index[T_COMPLEX]: ...
    @overload
    def __mul__(
        self: Index[T_COMPLEX], other: np_ndarray_complex | Index[complex], /
    ) -> Index[complex]: ...
    @overload
    def __mul__(
        self: Supports_ProtoMul[T_contra, S2], other: T_contra | Sequence[T_contra], /
    ) -> Index[S2]: ...
    @overload
    def __mul__(
        self: Index[S2_contra],
        other: (
            SupportsRMul[S2_contra, S2_NSDT]
            | Sequence[SupportsRMul[S2_contra, S2_NSDT]]
        ),
        /,
    ) -> Index[S2_NSDT]: ...
    @overload
    def __rmul__(
        self: Index[Never], other: complex | ArrayLike | SequenceNotStr[S1] | Index, /
    ) -> Index: ...
    @overload
    def __rmul__(self, other: Index[Never], /) -> Index: ...
    @overload
    def __rmul__(self, other: np_ndarray_dt, /) -> Never: ...
    @overload
    def __rmul__(
        self: Index[bool] | Index[complex], other: np_ndarray_td, /
    ) -> Never: ...
    @overload
    def __rmul__(
        self: Index[int] | Index[float],
        other: timedelta | Sequence[Timedelta] | np.timedelta64 | np_ndarray_td,
        /,
    ) -> TimedeltaIndex: ...
    @overload
    def __rmul__(
        self: Index[_str],
        other: (
            np_ndarray_bool
            | np_ndarray_float
            | np_ndarray_complex
            | np_ndarray_dt
            | np_ndarray_td
        ),
        /,
    ) -> Never: ...
    @overload
    def __rmul__(
        self: Index[_str], other: np_ndarray_anyint | Index[int], /
    ) -> Index[_str]: ...
    @overload
    def __rmul__(
        self: Index[T_COMPLEX], other: np_ndarray_bool | Index[bool], /
    ) -> Index[T_COMPLEX]: ...
    @overload
    def __rmul__(
        self: Index[bool], other: np_ndarray_anyint | Index[int], /
    ) -> Index[int]: ...
    @overload
    def __rmul__(
        self: Index[T_COMPLEX], other: np_ndarray_anyint | Index[int], /
    ) -> Index[T_COMPLEX]: ...
    @overload
    def __rmul__(
        self: Index[bool] | Index[int], other: np_ndarray_float | Index[float], /
    ) -> Index[float]: ...
    @overload
    def __rmul__(
        self: Index[T_COMPLEX], other: np_ndarray_float | Index[float], /
    ) -> Index[T_COMPLEX]: ...
    @overload
    def __rmul__(
        self: Index[T_COMPLEX], other: np_ndarray_complex | Index[complex], /
    ) -> Index[complex]: ...
    @overload
    def __rmul__(
        self: Supports_ProtoRMul[T_contra, S2], other: T_contra | Sequence[T_contra], /
    ) -> Index[S2]: ...
    @overload
    def __rmul__(
        self: Index[S2_contra],
        other: (
            SupportsMul[S2_contra, S2_NSDT] | Sequence[SupportsMul[S2_contra, S2_NSDT]]
        ),
        /,
    ) -> Index[S2_NSDT]: ...
    @overload
    def __truediv__(self, other: np_ndarray_dt, /) -> Never: ...
    @overload
    def __truediv__(  # type: ignore[overload-overlap]
        self: Index[Never], other: ScalarArrayIndexComplex, /
    ) -> Index: ...
    @overload
    def __truediv__(
        self: Index[Never], other: ArrayIndexTimedeltaNoSeq, /
    ) -> Never: ...
    @overload
    def __truediv__(self: Index[T_COMPLEX], other: np_ndarray_td, /) -> Never: ...
    @overload
    def __truediv__(self: Index[bool], other: np_ndarray_bool, /) -> Never: ...
    @overload
    def __truediv__(self: IndexComplex, other: Index[Never], /) -> Index: ...
    @overload
    def __truediv__(
        self: Index[int], other: np_ndarray_bool | Index[bool], /
    ) -> Index[float]: ...
    @overload
    def __truediv__(
        self: Index[bool] | Index[int], other: ScalarArrayIndexJustInt, /
    ) -> Index[float]: ...
    @overload
    def __truediv__(
        self: Index[float],
        other: np_ndarray_bool | np_ndarray_anyint | Index[bool] | Index[int],
        /,
    ) -> Index[float]: ...
    @overload
    def __truediv__(
        self: Index[complex],
        other: np_ndarray_bool | np_ndarray_anyint | Index[bool] | Index[int],
        /,
    ) -> Index[complex]: ...
    @overload
    def __truediv__(
        self: Index[bool] | Index[int], other: ScalarArrayIndexJustFloat, /
    ) -> Index[float]: ...
    @overload
    def __truediv__(
        self: Index[T_COMPLEX], other: ScalarArrayIndexJustFloat, /
    ) -> Index[T_COMPLEX]: ...
    @overload
    def __truediv__(
        self: IndexComplex, other: ScalarArrayIndexJustComplex, /
    ) -> Index[complex]: ...
    @overload
    def __truediv__(self: Index[_str], other: Path, /) -> Index: ...
    @overload
    def __truediv__(
        self: Supports_ProtoTrueDiv[T_contra, S2],
        other: T_contra | Sequence[T_contra],
        /,
    ) -> Index[S2]: ...
    @overload
    def __rtruediv__(self, other: np_ndarray_dt, /) -> Never: ...
    @overload
    def __rtruediv__(  # type: ignore[overload-overlap]
        self: Index[Never],
        other: ScalarArrayIndexComplex | ScalarArrayIndexTimedelta,
        /,
    ) -> Index: ...
    @overload
    def __rtruediv__(  # type: ignore[overload-overlap]
        self: IndexComplex, other: Index[Never], /
    ) -> Index: ...
    @overload
    def __rtruediv__(  # type: ignore[overload-overlap] # pyright: ignore[reportOverlappingOverload]
        self: Index[int] | Index[float], other: Sequence[timedelta | np.timedelta64], /
    ) -> Index: ...
    @overload
    def __rtruediv__(
        self: Index[int], other: np_ndarray_bool | Index[bool], /
    ) -> Index[float]: ...
    @overload
    def __rtruediv__(
        self: Index[bool] | Index[int], other: ScalarArrayIndexJustInt, /
    ) -> Index[float]: ...
    @overload
    def __rtruediv__(  # type: ignore[misc]
        self: Index[float],
        other: np_ndarray_bool | np_ndarray_anyint | Index[bool] | Index[int],
        /,
    ) -> Index[float]: ...
    @overload
    def __rtruediv__(
        self: Index[complex],
        other: np_ndarray_bool | np_ndarray_anyint | Index[bool] | Index[int],
        /,
    ) -> Index[complex]: ...
    @overload
    def __rtruediv__(
        self: Index[bool] | Index[int], other: ScalarArrayIndexJustFloat, /
    ) -> Index[float]: ...
    @overload
    def __rtruediv__(
        self: Index[T_COMPLEX], other: ScalarArrayIndexJustFloat, /
    ) -> Index[T_COMPLEX]: ...
    @overload
    def __rtruediv__(
        self: IndexComplex, other: ScalarArrayIndexJustComplex, /
    ) -> Index[complex]: ...
    @overload
    def __rtruediv__(
        self: Index[int] | Index[float], other: ScalarArrayIndexTimedelta, /
    ) -> TimedeltaIndex: ...
    @overload
    def __rtruediv__(self: Index[_str], other: Path, /) -> Index: ...
    @overload
    def __rtruediv__(
        self: Supports_ProtoRTrueDiv[T_contra, S2],
        other: T_contra | Sequence[T_contra],
        /,
    ) -> Index[S2]: ...
    @overload
    def __floordiv__(self, other: np_ndarray_dt, /) -> Never: ...
    @overload
    def __floordiv__(self: Index[Never], other: np_ndarray_td, /) -> Never: ...
    @overload
    def __floordiv__(
        self: Index[int] | Index[float], other: np_ndarray_complex | np_ndarray_td, /
    ) -> Never: ...
    @overload
    def __floordiv__(self: Index[Never], other: ScalarArrayIndexReal, /) -> Index: ...
    @overload
    def __floordiv__(self: IndexReal, other: Index[Never], /) -> Index: ...
    @overload
    def __floordiv__(
        self: Index[bool] | Index[complex], other: np_ndarray, /
    ) -> Never: ...
    @overload
    def __floordiv__(
        self: Index[int], other: np_ndarray_bool | Index[bool], /
    ) -> Index[int]: ...
    @overload
    def __floordiv__(
        self: Index[float], other: np_ndarray_bool | Index[bool], /
    ) -> Index[float]: ...
    @overload
    def __floordiv__(
        self: Index[bool] | Index[int], other: np_ndarray_anyint | Index[int], /
    ) -> Index[int]: ...
    @overload
    def __floordiv__(
        self: Index[float], other: np_ndarray_anyint | Index[int], /
    ) -> Index[float]: ...
    @overload
    def __floordiv__(
        self: Supports_ProtoFloorDiv[T_contra, S2],
        other: T_contra | Sequence[T_contra],
        /,
    ) -> Index[S2]: ...
    @overload
    def __floordiv__(
        self: Index[int] | Index[float],
        other: float | Sequence[float] | np_ndarray_float | Index[float],
        /,
    ) -> Index[float]: ...
    @overload
    def __rfloordiv__(  # type: ignore[overload-overlap]
        self: Index[Never], other: ScalarArrayIndexReal, /
    ) -> Index: ...
    @overload
    def __rfloordiv__(self, other: np_ndarray_complex | np_ndarray_dt, /) -> Never: ...
    @overload
    def __rfloordiv__(
        self: Index[bool] | Index[complex], other: np_ndarray, /
    ) -> Never: ...
    @overload
    def __rfloordiv__(  # type: ignore[overload-overlap]
        self: IndexReal, other: Index[Never], /
    ) -> Index: ...
    @overload
    def __rfloordiv__(
        self: Index[int], other: np_ndarray_bool | Index[bool], /
    ) -> Index[int]: ...
    @overload
    def __rfloordiv__(
        self: Index[float], other: np_ndarray_bool | Index[bool], /
    ) -> Index[float]: ...
    @overload
    def __rfloordiv__(
        self: Index[bool] | Index[int], other: np_ndarray_anyint | Index[int], /
    ) -> Index[int]: ...
    @overload
    def __rfloordiv__(
        self: Index[float], other: np_ndarray_anyint | Index[int], /
    ) -> Index[float]: ...
    @overload
    def __rfloordiv__(
        self: Index[int] | Index[float],
        other: timedelta | np.timedelta64 | ArrayIndexTimedeltaNoSeq,
        /,
    ) -> TimedeltaIndex: ...
    @overload
    def __rfloordiv__(
        self: Index[int] | Index[float], other: Sequence[timedelta | np.timedelta64], /
    ) -> Index: ...
    @overload
    def __rfloordiv__(
        self: Supports_ProtoRFloorDiv[T_contra, S2],
        other: T_contra | Sequence[T_contra],
        /,
    ) -> Index[S2]: ...
    @overload
    def __rfloordiv__(
        self: Index[int] | Index[float],
        other: float | Sequence[float] | np_ndarray_float | Index[float],
        /,
    ) -> Index[float]: ...
    def infer_objects(self, copy: bool = True) -> Self: ...
    @overload
    def to_numpy(
        self: Index[Never],
        dtype: DTypeLike | None = None,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray: ...
    @overload
    def to_numpy(
        self: Index[Timestamp],
        dtype: type[np.datetime64] | NumpyTimestampDtypeArg | None = None,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray_dt: ...
    @overload
    def to_numpy(
        self: Index[Timestamp],
        dtype: np.dtype[GenericT] | SupportsDType[GenericT] | type[GenericT],
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray[GenericT]: ...
    @overload
    def to_numpy(
        self: Index[Timedelta],
        dtype: type[np.timedelta64] | NumpyTimedeltaDtypeArg | None = None,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray_td: ...
    @overload
    def to_numpy(
        self: Index[Timedelta],
        dtype: np.dtype[GenericT] | SupportsDType[GenericT] | type[GenericT],
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray[GenericT]: ...
    @overload
    def to_numpy(
        self: Index[Period],
        dtype: None = None,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray_object: ...
    @overload
    def to_numpy(
        self: Index[Period],
        dtype: type[np.int64],
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray_int64: ...
    @overload
    def to_numpy(
        self: Index[BaseOffset],
        dtype: None = None,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray_object: ...
    @overload
    def to_numpy(
        self: Index[BaseOffset],
        dtype: type[np.bytes_],
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray: ...
    @overload
    def to_numpy(
        self: Index[Interval],
        dtype: type[np.object_] | None = None,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray_object: ...
    @overload
    def to_numpy(
        self: Index[Interval],
        dtype: type[T_INTERVAL_NP],
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray: ...
    @overload
    def to_numpy(
        self: Index[int],
        dtype: DTypeLike | None = None,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray_anyint: ...
    @overload
    def to_numpy(
        self: Index[float],
        dtype: DTypeLike | None = None,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray_float: ...
    @overload
    def to_numpy(
        self: Index[complex],
        dtype: DTypeLike | None = None,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray_complex: ...
    @overload
    def to_numpy(
        self: Index[bool],
        dtype: DTypeLike | None = None,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray_bool: ...
    @overload
    def to_numpy(
        self: Index[_str],
        dtype: NumpyStrDtypeArg,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray_str: ...
    @overload
    def to_numpy(
        self: Index[_str],
        dtype: DTypeLike,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray: ...
    @overload
    def to_numpy(
        self: Index[_str],
        dtype: None = None,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray_object: ...
    @overload
    def to_numpy(
        self: Index[bytes],
        dtype: DTypeLike | None = None,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray_bytes: ...
    @overload
    def to_numpy(
        self,
        dtype: NumpyFloat16DtypeArg | NumpyFloatNot16DtypeArg | BuiltinFloatDtypeArg,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray_float: ...
    @overload
    def to_numpy(
        self,
        dtype: NumpyIntDtypeArg | NumpyUIntDtypeArg | BuiltinIntDtypeArg,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray_anyint: ...
    @overload
    def to_numpy(
        self,
        dtype: NumpyBooleanDtypeArg | BuiltinBooleanDtypeArg,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray_bool: ...
    @overload
    def to_numpy(
        self,
        dtype: NumpyComplexDtypeArg | BuiltinComplexDtypeArg,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray_complex: ...
    @overload
    def to_numpy(
        self,
        dtype: NumpyStrDtypeArg | BuiltinStrDtypeArg,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray_str: ...
    @overload
    def to_numpy(
        self,
        dtype: NumpyBytesDtypeArg | BuiltinBytesDtypeArg,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray_bytes: ...
    @overload
    def to_numpy(
        self,
        dtype: NumpyObjectDtypeArg | BuiltinObjectDtypeArg,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray_object: ...
    @overload
    def to_numpy(
        self,
        dtype: np.dtype[GenericT] | SupportsDType[GenericT] | type[GenericT],
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray[GenericT]: ...
    @overload
    def to_numpy(
        self,
        dtype: DTypeLike | None = None,
        copy: bool = False,
        na_value: Scalar = ...,
        **kwargs: Any,
    ) -> np_1darray: ...
