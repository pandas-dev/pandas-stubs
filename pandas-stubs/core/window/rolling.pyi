from collections.abc import (
    Callable,
    Hashable,
    Iterator,
    Mapping,
    Sequence,
)
import datetime as dt
from typing import (
    Any,
    Concatenate,
    Generic,
    Self,
    TypeAlias,
    overload,
)

from pandas import (
    DataFrame,
    Index,
    Series,
)
from pandas.core.indexers import BaseIndexer
from typing_extensions import override

from pandas._libs.tslibs import BaseOffset
from pandas._typing import (
    AxisInt,
    CalculationMethod,
    HashableT,
    IntervalClosedType,
    NDFrameT,
    P,
    QuantileInterpolation,
    T,
    WindowAggFuncTypeBase,
    WindowAggFuncTypeFrame,
    WindowAggFuncTypeSeriesToFrame,
    WindowingEngine,
    WindowingEngineKwargs,
    WindowingRankType,
    WindowWeightedAggName,
)

# A list or dict callable gets a Window, never forwarded arguments: a per-column
# Series window, except a scalar dict value of a DataFrame (a DataFrame window).
_WindowWeightedAggElement: TypeAlias = str | Callable[[Window[Series]], Any]
_WindowWeightedAggFuncTypeSeriesToFrame: TypeAlias = (
    list[_WindowWeightedAggElement]
    | tuple[_WindowWeightedAggElement, ...]
    | Mapping[HashableT, _WindowWeightedAggElement]
)
_WindowWeightedAggFuncTypeFrame: TypeAlias = (
    WindowWeightedAggName
    | list[_WindowWeightedAggElement]
    | tuple[_WindowWeightedAggElement, ...]
    | Mapping[
        HashableT,
        str | Callable[[Window[Any]], Any] | Sequence[_WindowWeightedAggElement],
    ]
)

class BaseWindow(Generic[NDFrameT]):
    on: str | Index | None
    closed: IntervalClosedType | None
    step: int | None
    window: int | dt.timedelta | str | BaseOffset | BaseIndexer | None
    min_periods: int | None
    center: bool | None
    win_type: str | None
    axis: AxisInt
    method: CalculationMethod
    def __getitem__(self, key: Hashable | Sequence[Hashable], /) -> Self: ...
    def __getattr__(self, attr: str, /) -> Self: ...
    def __iter__(self) -> Iterator[NDFrameT]: ...
    # A callable gets a Series, even from a DataFrame window, plus the forwarded
    # arguments. `Any`, not `Series`: pyrefly cannot match an overloaded `np.mean`.
    @overload
    def aggregate(
        self: BaseWindow[Series],
        func: Callable[Concatenate[Any, P], Any],
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> Series: ...
    @overload
    def aggregate(
        self: BaseWindow[DataFrame],
        func: Callable[Concatenate[Any, P], Any],
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> DataFrame: ...
    @overload
    def aggregate(
        self: BaseWindow[Series],
        func: WindowAggFuncTypeBase,
        *args: Any,
        **kwargs: Any,
    ) -> Series: ...
    @overload
    def aggregate(
        self: BaseWindow[Series],
        func: WindowAggFuncTypeSeriesToFrame[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> DataFrame: ...
    @overload
    def aggregate(
        self: BaseWindow[DataFrame],
        func: WindowAggFuncTypeFrame[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> DataFrame: ...
    agg = aggregate

class BaseWindowGroupBy(BaseWindow[NDFrameT]): ...

class Window(BaseWindow[NDFrameT]):
    def sum(self, numeric_only: bool = False, **kwargs: Any) -> NDFrameT: ...
    def mean(self, numeric_only: bool = False, **kwargs: Any) -> NDFrameT: ...
    def var(
        self, ddof: int = ..., numeric_only: bool = False, **kwargs: Any
    ) -> NDFrameT: ...
    def std(
        self, ddof: int = ..., numeric_only: bool = False, **kwargs: Any
    ) -> NDFrameT: ...
    @overload  # type: ignore[override]
    @override
    def aggregate(self, func: Callable[[Self], T]) -> T: ...
    @overload
    def aggregate(
        self: BaseWindow[Series],
        func: WindowWeightedAggName,
        *args: Any,
        **kwargs: Any,
    ) -> Series: ...
    @overload
    def aggregate(self, func: list[str], *args: Any, **kwargs: Any) -> DataFrame: ...
    @overload
    def aggregate(
        self: BaseWindow[Series],
        func: _WindowWeightedAggFuncTypeSeriesToFrame[Any],
        *args: Any,
        **kwargs: Any,
    ) -> DataFrame: ...
    @overload
    def aggregate(  # pyright: ignore[reportIncompatibleMethodOverride]
        self: BaseWindow[DataFrame],
        func: _WindowWeightedAggFuncTypeFrame[Any],
        *args: Any,
        **kwargs: Any,
    ) -> DataFrame: ...
    agg = aggregate  # type: ignore[assignment]

class RollingAndExpandingMixin(BaseWindow[NDFrameT]):
    def count(self, numeric_only: bool = ...) -> NDFrameT: ...
    def apply(
        self,
        func: Callable[..., Any],
        raw: bool = ...,
        engine: WindowingEngine = ...,
        engine_kwargs: WindowingEngineKwargs = ...,
        args: tuple[Any, ...] | None = ...,
        kwargs: dict[str, Any] | None = ...,
    ) -> NDFrameT: ...
    def sum(
        self,
        numeric_only: bool = ...,
        engine: WindowingEngine = ...,
        engine_kwargs: WindowingEngineKwargs = ...,
    ) -> NDFrameT: ...
    def max(
        self,
        numeric_only: bool = ...,
        *args: Any,
        engine: WindowingEngine = ...,
        engine_kwargs: WindowingEngineKwargs = ...,
    ) -> NDFrameT: ...
    def min(
        self,
        numeric_only: bool = ...,
        engine: WindowingEngine = ...,
        engine_kwargs: WindowingEngineKwargs = ...,
    ) -> NDFrameT: ...
    def mean(
        self,
        numeric_only: bool = ...,
        engine: WindowingEngine = ...,
        engine_kwargs: WindowingEngineKwargs = ...,
    ) -> NDFrameT: ...
    def median(
        self,
        numeric_only: bool = ...,
        engine: WindowingEngine = ...,
        engine_kwargs: WindowingEngineKwargs = ...,
    ) -> NDFrameT: ...
    def std(
        self,
        ddof: int = ...,
        numeric_only: bool = ...,
        engine: WindowingEngine = ...,
        engine_kwargs: WindowingEngineKwargs = ...,
    ) -> NDFrameT: ...
    def var(
        self,
        ddof: int = ...,
        numeric_only: bool = ...,
        engine: WindowingEngine = ...,
        engine_kwargs: WindowingEngineKwargs = ...,
    ) -> NDFrameT: ...
    def skew(self, numeric_only: bool = ...) -> NDFrameT: ...
    def sem(self, ddof: int = ..., numeric_only: bool = ...) -> NDFrameT: ...
    def kurt(self, numeric_only: bool = ...) -> NDFrameT: ...
    def quantile(
        self,
        q: float,
        interpolation: QuantileInterpolation = ...,
        numeric_only: bool = ...,
    ) -> NDFrameT: ...
    def rank(
        self,
        method: WindowingRankType = ...,
        ascending: bool = ...,
        pct: bool = ...,
        numeric_only: bool = ...,
    ) -> NDFrameT: ...
    def cov(
        self,
        other: DataFrame | Series | None = ...,
        pairwise: bool | None = ...,
        ddof: int = ...,
        numeric_only: bool = ...,
    ) -> NDFrameT: ...
    def corr(
        self,
        other: DataFrame | Series | None = ...,
        pairwise: bool | None = ...,
        ddof: int = ...,
        numeric_only: bool = ...,
    ) -> NDFrameT: ...
    def first(self, numeric_only: bool = False) -> NDFrameT: ...
    def last(self, numeric_only: bool = False) -> NDFrameT: ...
    def nunique(self, numeric_only: bool = False) -> NDFrameT: ...
    @overload
    def pipe(
        self,
        func: Callable[Concatenate[NDFrameT, P], Any],
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> NDFrameT: ...
    @overload
    def pipe(
        self,
        func: tuple[Callable[Concatenate[NDFrameT, P], Any], str],
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> NDFrameT: ...

class Rolling(RollingAndExpandingMixin[NDFrameT]): ...
class RollingGroupBy(BaseWindowGroupBy[NDFrameT], Rolling[NDFrameT]): ...
