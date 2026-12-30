from collections.abc import (
    Callable,
    Hashable,
    Iterable,
    Iterator,
    Sequence,
)
import datetime as dt
from typing import (
    Any,
    Concatenate,
    Generic,
    Literal,
    Never,
    Self,
    TypeAlias,
    TypeVar,
    final,
    overload,
)

from pandas.core.frame import DataFrame
from pandas.core.groupby.generic import (
    DataFrameGroupBy,
    SeriesGroupBy,
)
from pandas.core.groupby.indexing import (
    GroupByIndexingMixin,
    GroupByNthSelector,
)
from pandas.core.indexers import BaseIndexer
from pandas.core.indexes.api import Index
from pandas.core.resample import (
    DatetimeIndexResamplerGroupBy,
    PeriodIndexResamplerGroupBy,
    TimedeltaIndexResamplerGroupBy,
)
from pandas.core.series import Series
from pandas.core.window import (
    ExpandingGroupBy,
    ExponentialMovingWindowGroupBy,
    RollingGroupBy,
)
from typing_extensions import override

from pandas._libs.tslibs import BaseOffset
from pandas._typing import (
    S1,
    CalculationMethod,
    CovariantList,
    Dtype,
    Frequency,
    IntervalClosedType,
    MaskType,
    NDFrameT,
    P,
    QuantileFloatInterpolation,
    QuantileInterpolation,
    RandomState,
    Scalar,
    T,
    TimedeltaConvertibleTypes,
    TimeGrouperOrigin,
    TimestampConvention,
    TimestampConvertibleTypes,
    WindowingEngine,
    WindowingEngineKwargs,
    np_1darray_anyint,
    np_1darray_int64,
    np_ndarray_dt,
    np_ndarray_float,
)

from pandas.plotting import PlotAccessor

ResamplerGroupBy: TypeAlias = (
    DatetimeIndexResamplerGroupBy[NDFrameT]
    | PeriodIndexResamplerGroupBy[NDFrameT]
    | TimedeltaIndexResamplerGroupBy[NDFrameT]
)

class GroupBy(BaseGroupBy[NDFrameT]):
    def __getattr__(self, attr: str, /) -> Any: ...
    @overload
    def apply(
        self, func: Callable[[NDFrameT], Any], *, include_groups: Literal[False]
    ) -> NDFrameT: ...
    @overload
    def apply(
        self,
        func: Callable[Concatenate[NDFrameT, ...], Any],
        *args: Any,
        include_groups: Literal[False],
        **kwargs: Any,
    ) -> NDFrameT: ...
    @overload
    def apply(
        self,
        func: Callable[Concatenate[NDFrameT, P], Any],
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> NDFrameT: ...
    @overload
    def apply(
        self,
        func: str,
        *args: Any,
        include_groups: Literal[False] = False,
        **kwargs: Any,
    ) -> NDFrameT: ...
    @final
    @overload
    def any(self: GroupBy[Series], skipna: bool = ...) -> Series[bool]: ...
    @overload
    def any(self: GroupBy[DataFrame], skipna: bool = ...) -> DataFrame: ...
    @final
    @overload
    def all(self: GroupBy[Series], skipna: bool = ...) -> Series[bool]: ...
    @overload
    def all(self: GroupBy[DataFrame], skipna: bool = ...) -> DataFrame: ...
    @final
    @overload
    def count(self: GroupBy[Series]) -> Series[int]: ...
    @overload
    def count(self: GroupBy[DataFrame]) -> DataFrame: ...
    @final
    def mean(
        self,
        numeric_only: bool = False,
        skipna: bool = True,
        engine: WindowingEngine = None,
        engine_kwargs: WindowingEngineKwargs = None,
    ) -> NDFrameT: ...
    @final
    def median(self, numeric_only: bool = False, skipna: bool = True) -> NDFrameT: ...
    @final
    @overload
    def std(
        self: GroupBy[Series],
        ddof: int = 1,
        engine: WindowingEngine = None,
        engine_kwargs: WindowingEngineKwargs = None,
        numeric_only: bool = False,
        skipna: bool = True,
    ) -> Series[float]: ...
    @overload
    def std(
        self: GroupBy[DataFrame],
        ddof: int = 1,
        engine: WindowingEngine = None,
        engine_kwargs: WindowingEngineKwargs = None,
        numeric_only: bool = False,
        skipna: bool = True,
    ) -> DataFrame: ...
    @final
    @overload
    def var(
        self: GroupBy[Series],
        ddof: int = 1,
        engine: WindowingEngine = None,
        engine_kwargs: WindowingEngineKwargs = None,
        numeric_only: bool = False,
        skipna: bool = True,
    ) -> Series[float]: ...
    @overload
    def var(
        self: GroupBy[DataFrame],
        ddof: int = 1,
        engine: WindowingEngine = None,
        engine_kwargs: WindowingEngineKwargs = None,
        numeric_only: bool = False,
        skipna: bool = True,
    ) -> DataFrame: ...
    @final
    @overload
    def sem(
        self: GroupBy[Series],
        ddof: int = 1,
        numeric_only: bool = False,
        skipna: bool = True,
    ) -> Series[float]: ...
    @overload
    def sem(
        self: GroupBy[DataFrame],
        ddof: int = 1,
        numeric_only: bool = False,
        skipna: bool = True,
    ) -> DataFrame: ...
    def size(self: GroupBy[Series]) -> Series[int]: ...
    @final
    def sum(
        self,
        numeric_only: bool = False,
        min_count: int = 0,
        skipna: bool = True,
        engine: WindowingEngine = None,
        engine_kwargs: WindowingEngineKwargs = None,
    ) -> NDFrameT: ...
    @final
    def prod(
        self, numeric_only: bool = False, min_count: int = 0, skipna: bool = True
    ) -> NDFrameT: ...
    @final
    def min(
        self,
        numeric_only: bool = False,
        min_count: int = -1,
        skipna: bool = True,
        engine: WindowingEngine = None,
        engine_kwargs: WindowingEngineKwargs = None,
    ) -> NDFrameT: ...
    @final
    def max(
        self,
        numeric_only: bool = False,
        min_count: int = -1,
        skipna: bool = True,
        engine: WindowingEngine = None,
        engine_kwargs: WindowingEngineKwargs = None,
    ) -> NDFrameT: ...
    @final
    def first(
        self, numeric_only: bool = False, min_count: int = -1, skipna: bool = True
    ) -> NDFrameT: ...
    @final
    def last(
        self, numeric_only: bool = False, min_count: int = -1, skipna: bool = True
    ) -> NDFrameT: ...
    @final
    def ohlc(self) -> DataFrame: ...
    def describe(
        self,
        percentiles: Iterable[float] | None = ...,
        include: Literal["all"] | list[Dtype] | None = ...,
        exclude: list[Dtype] | None = ...,
    ) -> DataFrame: ...
    @final
    def resample(
        self,
        rule: Frequency | dt.timedelta,
        closed: Literal["left", "right"] | None = None,
        label: Literal["left", "right"] | None = None,
        convention: TimestampConvention | None = None,
        on: Hashable | None = None,
        origin: TimeGrouperOrigin | TimestampConvertibleTypes = "start_day",
        offset: TimedeltaConvertibleTypes | None = None,
        group_keys: bool = False,
        *,
        include_groups: Literal[False] = False,
        obj: DataFrame | Series | None = None,
        level: Hashable | None = None,
        dropna: bool = True,
    ) -> ResamplerGroupBy[NDFrameT]: ...
    @final
    def rolling(
        self,
        window: int | dt.timedelta | str | BaseOffset | BaseIndexer,
        min_periods: int | None = None,
        center: bool | None = False,
        win_type: str | None = None,
        on: str | Index | None = None,
        closed: IntervalClosedType | None = None,
        method: CalculationMethod = "single",
    ) -> RollingGroupBy[NDFrameT]: ...
    @final
    def expanding(
        self, min_periods: int = 1, method: CalculationMethod = "single"
    ) -> ExpandingGroupBy[NDFrameT]: ...
    @final
    def ewm(
        self,
        com: float | None = None,
        span: float | None = None,
        halflife: TimedeltaConvertibleTypes | None = None,
        alpha: float | None = None,
        min_periods: int | None = 0,
        adjust: bool = True,
        ignore_na: bool = False,
        times: np_ndarray_dt | Series | None = None,  # pandas-dev/pandas#48842
        method: CalculationMethod = "single",
    ) -> ExponentialMovingWindowGroupBy[NDFrameT]: ...
    @final
    def ffill(self, limit: int | None = ...) -> NDFrameT: ...
    @final
    def bfill(self, limit: int | None = ...) -> NDFrameT: ...
    @final
    @property
    def nth(
        self,
    ) -> GroupByNthSelector[Self]: ...
    @final
    @overload
    def quantile(
        self: GroupBy[Series[Never]],
        q: (
            float | Sequence[float] | np_ndarray_float | Index[float] | Series[float]
        ) = 0.5,
        interpolation: QuantileInterpolation = "linear",
        numeric_only: bool = False,
    ) -> Series: ...
    @overload
    def quantile(
        self: GroupBy[Series[int]],
        q: (
            float | Sequence[float] | np_ndarray_float | Index[float] | Series[float]
        ) = 0.5,
        interpolation: QuantileFloatInterpolation = "linear",
        numeric_only: bool = False,
    ) -> Series[float]: ...
    @overload
    def quantile(
        self,
        q: (
            float | Sequence[float] | np_ndarray_float | Index[float] | Series[float]
        ) = 0.5,
        interpolation: QuantileInterpolation = "linear",
        numeric_only: bool = False,
    ) -> NDFrameT: ...
    @final
    def ngroup(self, ascending: bool = True) -> Series[int]: ...
    @final
    def cumcount(self, ascending: bool = True) -> Series[int]: ...
    @final
    def rank(
        self,
        method: str = "average",
        ascending: bool = True,
        na_option: str = "keep",
        pct: bool = False,
        numeric_only: bool = False,
    ) -> NDFrameT: ...
    @final
    def cumprod(self, numeric_only: bool = False, skipna: bool = True) -> NDFrameT: ...
    @final
    def cumsum(self, numeric_only: bool = False, skipna: bool = True) -> NDFrameT: ...
    @final
    def cummin(
        self, numeric_only: bool = False, skipna: bool = True, **kwargs: Any
    ) -> NDFrameT: ...
    @final
    def cummax(
        self, numeric_only: bool = False, skipna: bool = True, **kwargs: Any
    ) -> NDFrameT: ...
    @overload
    def shift(
        self,
        periods: int = 1,
        freq: None = None,
        fill_value: Scalar | None = None,
    ) -> NDFrameT: ...
    @overload
    def shift(
        self,
        periods: int = 1,
        freq: Frequency | None = ...,
    ) -> NDFrameT: ...
    @overload
    def shift(
        self,
        periods: Sequence[int] | np_1darray_anyint,
        freq: None = None,
        fill_value: Scalar | None = None,
        suffix: str | None = ...,
    ) -> DataFrame: ...
    @overload
    def shift(
        self,
        periods: Sequence[int] | np_1darray_anyint,
        freq: Frequency | None = ...,
        *,
        suffix: str | None = ...,
    ) -> DataFrame: ...
    @final
    def diff(self, periods: int = 1) -> NDFrameT: ...
    @final
    def pct_change(
        self,
        periods: int = 1,
        freq: Frequency | None = None,
    ) -> NDFrameT: ...
    @final
    def head(self, n: int = ...) -> NDFrameT: ...
    @final
    def tail(self, n: int = ...) -> NDFrameT: ...
    @final
    def sample(
        self,
        n: int | None = None,
        frac: float | None = None,
        replace: bool = False,
        weights: Sequence[float] | Series | None = ...,
        random_state: RandomState | None = ...,
    ) -> NDFrameT: ...

_GroupByT = TypeVar("_GroupByT", bound=GroupBy[Any])

# GroupByPlot does not really inherit from PlotAccessor but it delegates
# to it using __call__ and __getattr__. We lie here to avoid repeating the
# whole stub of PlotAccessor
@final
class GroupByPlot(PlotAccessor, Generic[_GroupByT]):
    def __init__(self, groupby: _GroupByT) -> None: ...
    # The following methods are inherited from the fake parent class PlotAccessor
    # def __call__(self, *args: Any, **kwargs: Any): ...
    # def __getattr__(self, name: str, /): ...

class BaseGroupBy(GroupByIndexingMixin, Generic[NDFrameT]):
    @final
    def __len__(self) -> int: ...
    @final
    @override
    def __repr__(self) -> str: ...  # noqa: PYI029 __repr__ here is final
    @final
    @property
    def groups(self) -> dict[Hashable, Index]: ...
    @final
    @property
    def ngroups(self) -> int: ...
    @final
    @property
    def indices(self) -> dict[Hashable, Index | np_1darray_int64 | list[int]]: ...
    @overload
    def pipe(
        self,
        func: Callable[Concatenate[Self, P], T],
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> T: ...
    @overload
    def pipe(
        self,
        func: tuple[Callable[..., T], str],
        *args: Any,
        **kwargs: Any,
    ) -> T: ...
    @final
    def get_group(self, name: Hashable) -> NDFrameT: ...
    @final
    def __iter__(self) -> Iterator[tuple[Hashable, NDFrameT]]: ...
    @overload
    def __getitem__(
        self: BaseGroupBy[DataFrame], key: Scalar, /
    ) -> SeriesGroupBy[Any, Any]: ...
    @overload
    def __getitem__(
        self: BaseGroupBy[DataFrame], key: CovariantList[Hashable], /
    ) -> DataFrameGroupBy[Any, Any]: ...
    @overload
    def __getitem__(
        self: BaseGroupBy[Series[S1]],
        idx: list[str] | Index | Series[S1] | MaskType | tuple[Hashable | slice, ...],
        /,
    ) -> SeriesGroupBy[Any, Any]: ...
    @overload
    def __getitem__(self: BaseGroupBy[Series[S1]], idx: Scalar, /) -> S1: ...
