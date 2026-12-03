import datetime as dt
from datetime import (
    date,
    time,
    timedelta,
    tzinfo as _tzinfo,
)
from typing import (
    Any,
    Generic,
    Literal,
    Never,
    TypeVar,
    overload,
    type_check_only,
)

from pandas.core.accessor import PandasDelegate
from pandas.core.arrays.base import ExtensionArray
from pandas.core.arrays.categorical import Categorical
from pandas.core.arrays.datetimes import DatetimeArray
from pandas.core.arrays.interval import IntervalArray
from pandas.core.arrays.timedeltas import TimedeltaArray
from pandas.core.base import IndexOpsMixin
from pandas.core.frame import DataFrame
from pandas.core.indexes.base import Index
from pandas.core.indexes.datetimes import DatetimeIndex
from pandas.core.indexes.period import PeriodIndex
from pandas.core.indexes.timedeltas import TimedeltaIndex
from pandas.core.series import Series

from pandas._libs.interval import Interval
from pandas._libs.tslibs import BaseOffset
from pandas._libs.tslibs.period import Period
from pandas._libs.tslibs.timedeltas import Timedelta
from pandas._libs.tslibs.timestamps import Timestamp
from pandas._typing import (
    Frequency,
    PeriodFrequency,
    TimeAmbiguous,
    TimeNonexistent,
    TimestampConvention,
    TimeUnit,
    TimeZones,
    np_1darray_bool,
    np_1darray_object,
)

from pandas.core.dtypes.dtypes import (
    CategoricalDtype,
    CategoricalValueT,
)

class Properties(PandasDelegate): ...

_DTFieldOpsReturnType = TypeVar("_DTFieldOpsReturnType", bound=Series[int] | Index[int])

class _DayLikeFieldOps(Generic[_DTFieldOpsReturnType]):
    @property
    def year(self) -> _DTFieldOpsReturnType: ...
    @property
    def month(self) -> _DTFieldOpsReturnType: ...
    @property
    def day(self) -> _DTFieldOpsReturnType: ...
    @property
    def hour(self) -> _DTFieldOpsReturnType: ...
    @property
    def minute(self) -> _DTFieldOpsReturnType: ...
    @property
    def second(self) -> _DTFieldOpsReturnType: ...
    # TODO: remove weekday once pandas removes it; use day_of_week (pandas-dev/pandas#12816)
    @property
    def weekday(self) -> _DTFieldOpsReturnType: ...
    # TODO: remove dayofweek once pandas removes it; use day_of_week (pandas-dev/pandas#64729)
    @property
    def dayofweek(self) -> _DTFieldOpsReturnType: ...
    @property
    def day_of_week(self) -> _DTFieldOpsReturnType: ...
    # TODO: remove dayofyear once pandas removes it; use day_of_year (pandas-dev/pandas#64729)
    @property
    def dayofyear(self) -> _DTFieldOpsReturnType: ...
    @property
    def day_of_year(self) -> _DTFieldOpsReturnType: ...
    @property
    def quarter(self) -> _DTFieldOpsReturnType: ...
    @property
    def days_in_month(self) -> _DTFieldOpsReturnType: ...
    # TODO: remove daysinmonth once pandas removes it; use days_in_month (pandas-dev/pandas#64729)
    @property
    def daysinmonth(self) -> _DTFieldOpsReturnType: ...

class _MiniSeconds(Generic[_DTFieldOpsReturnType]):
    @property
    def microsecond(self) -> _DTFieldOpsReturnType: ...
    @property
    def nanosecond(self) -> _DTFieldOpsReturnType: ...

class _DatetimeFieldOps(
    _DayLikeFieldOps[_DTFieldOpsReturnType], _MiniSeconds[_DTFieldOpsReturnType]
): ...

_DTBoolOpsReturnType = TypeVar(
    "_DTBoolOpsReturnType", bound=Series[bool] | np_1darray_bool
)

class _IsLeapYearProperty(Generic[_DTBoolOpsReturnType]):
    @property
    def is_leap_year(self) -> _DTBoolOpsReturnType: ...

class _DatetimeBoolOps(
    _IsLeapYearProperty[_DTBoolOpsReturnType], Generic[_DTBoolOpsReturnType]
):
    @property
    def is_month_start(self) -> _DTBoolOpsReturnType: ...
    @property
    def is_month_end(self) -> _DTBoolOpsReturnType: ...
    @property
    def is_quarter_start(self) -> _DTBoolOpsReturnType: ...
    @property
    def is_quarter_end(self) -> _DTBoolOpsReturnType: ...
    @property
    def is_year_start(self) -> _DTBoolOpsReturnType: ...
    @property
    def is_year_end(self) -> _DTBoolOpsReturnType: ...

_DTFreqReturnType = TypeVar("_DTFreqReturnType", bound=str | BaseOffset)

class _FreqProperty(Generic[_DTFreqReturnType]):
    @property
    def freq(self) -> _DTFreqReturnType | None: ...

class _TZProperty:
    @property
    def tz(self) -> _tzinfo | None: ...

class _DatetimeObjectOps(
    _FreqProperty[_DTFreqReturnType], _TZProperty, Generic[_DTFreqReturnType]
): ...

_DTOtherOpsDateReturnType = TypeVar(
    "_DTOtherOpsDateReturnType", bound=Series[date] | np_1darray_object
)
_DTOtherOpsTimeReturnType = TypeVar(
    "_DTOtherOpsTimeReturnType", bound=Series[time] | np_1darray_object
)

class _DatetimeOtherOps(Generic[_DTOtherOpsDateReturnType, _DTOtherOpsTimeReturnType]):
    @property
    def date(self) -> _DTOtherOpsDateReturnType: ...
    @property
    def time(self) -> _DTOtherOpsTimeReturnType: ...
    @property
    def timetz(self) -> _DTOtherOpsTimeReturnType: ...

class _DatetimeLikeOps(
    _DatetimeFieldOps[_DTFieldOpsReturnType],
    _DatetimeObjectOps[_DTFreqReturnType],
    _DatetimeBoolOps[_DTBoolOpsReturnType],
    _DatetimeOtherOps[_DTOtherOpsDateReturnType, _DTOtherOpsTimeReturnType],
    Generic[
        _DTFieldOpsReturnType,
        _DTBoolOpsReturnType,
        _DTOtherOpsDateReturnType,
        _DTOtherOpsTimeReturnType,
        _DTFreqReturnType,
    ],
): ...

# Using DatetimeIndex or TimedeltaIndex in the bound makes Pyright's inference depend
# on file order because both inherit from _DatetimeRoundingMethods
# (microsoft/pyright#6009).
_DTTimestampTimedeltaReturnType = TypeVar(
    "_DTTimestampTimedeltaReturnType", bound=Series | Index
)

class _DatetimeRoundingMethods(Generic[_DTTimestampTimedeltaReturnType]):
    def round(
        self,
        freq: Frequency | timedelta | None,
        ambiguous: TimeAmbiguous = "raise",
        nonexistent: TimeNonexistent = "raise",
    ) -> _DTTimestampTimedeltaReturnType: ...
    def floor(
        self,
        freq: Frequency | timedelta | None,
        ambiguous: TimeAmbiguous = "raise",
        nonexistent: TimeNonexistent = "raise",
    ) -> _DTTimestampTimedeltaReturnType: ...
    def ceil(
        self,
        freq: Frequency | timedelta | None,
        ambiguous: TimeAmbiguous = "raise",
        nonexistent: TimeNonexistent = "raise",
    ) -> _DTTimestampTimedeltaReturnType: ...

_DTNormalizeReturnType = TypeVar(
    "_DTNormalizeReturnType", Series[Timestamp], DatetimeIndex
)
_DTStrKindReturnType = TypeVar("_DTStrKindReturnType", bound=Series[str] | Index)
_DTToPeriodReturnType = TypeVar(
    "_DTToPeriodReturnType", bound=Series[Period] | PeriodIndex
)

class _DatetimeLikeNoTZMethods(
    _DatetimeRoundingMethods[_DTTimestampTimedeltaReturnType],
    Generic[
        _DTTimestampTimedeltaReturnType,
        _DTNormalizeReturnType,
        _DTStrKindReturnType,
        _DTToPeriodReturnType,
    ],
):
    def to_period(
        self, freq: PeriodFrequency | None = None
    ) -> _DTToPeriodReturnType: ...
    def tz_localize(
        self,
        tz: TimeZones,
        ambiguous: TimeAmbiguous = "raise",
        nonexistent: TimeNonexistent = "raise",
    ) -> _DTNormalizeReturnType: ...
    def tz_convert(self, tz: TimeZones) -> _DTNormalizeReturnType: ...
    def normalize(self) -> _DTNormalizeReturnType: ...
    def strftime(self, date_format: str) -> _DTStrKindReturnType: ...
    def month_name(self, locale: str | None = None) -> _DTStrKindReturnType: ...
    def day_name(self, locale: str | None = None) -> _DTStrKindReturnType: ...

class _DatetimeNoTZProperties(
    _DatetimeLikeOps[
        _DTFieldOpsReturnType,
        _DTBoolOpsReturnType,
        _DTOtherOpsDateReturnType,
        _DTOtherOpsTimeReturnType,
        _DTFreqReturnType,
    ],
    _DatetimeLikeNoTZMethods[
        _DTTimestampTimedeltaReturnType,
        _DTNormalizeReturnType,
        _DTStrKindReturnType,
        _DTToPeriodReturnType,
    ],
    Generic[
        _DTFieldOpsReturnType,
        _DTBoolOpsReturnType,
        _DTTimestampTimedeltaReturnType,
        _DTOtherOpsDateReturnType,
        _DTOtherOpsTimeReturnType,
        _DTFreqReturnType,
        _DTNormalizeReturnType,
        _DTStrKindReturnType,
        _DTToPeriodReturnType,
    ],
): ...

class DatetimeProperties(
    Properties,
    _DatetimeNoTZProperties[
        _DTFieldOpsReturnType,
        _DTBoolOpsReturnType,
        _DTTimestampTimedeltaReturnType,
        _DTOtherOpsDateReturnType,
        _DTOtherOpsTimeReturnType,
        _DTFreqReturnType,
        _DTNormalizeReturnType,
        _DTStrKindReturnType,
        _DTToPeriodReturnType,
    ],
    Generic[
        _DTFieldOpsReturnType,
        _DTBoolOpsReturnType,
        _DTTimestampTimedeltaReturnType,
        _DTOtherOpsDateReturnType,
        _DTOtherOpsTimeReturnType,
        _DTFreqReturnType,
        _DTNormalizeReturnType,
        _DTStrKindReturnType,
        _DTToPeriodReturnType,
    ],
):
    def to_pydatetime(self) -> Series: ...
    def isocalendar(self) -> DataFrame: ...
    @property
    def unit(self) -> TimeUnit: ...
    def as_unit(self, unit: TimeUnit) -> _DTTimestampTimedeltaReturnType: ...

_TDNoRoundingMethodReturnType = TypeVar(
    "_TDNoRoundingMethodReturnType", bound=Series[int] | Index
)
_TDTotalSecondsReturnType = TypeVar(
    "_TDTotalSecondsReturnType", bound=Series[float] | Index
)

class _TimedeltaPropertiesNoRounding(
    Generic[_TDNoRoundingMethodReturnType, _TDTotalSecondsReturnType]
):
    def to_pytimedelta(self) -> np_1darray_object: ...
    @property
    def components(self) -> DataFrame: ...
    @property
    def days(self) -> _TDNoRoundingMethodReturnType: ...
    @property
    def seconds(self) -> _TDNoRoundingMethodReturnType: ...
    @property
    def microseconds(self) -> _TDNoRoundingMethodReturnType: ...
    @property
    def nanoseconds(self) -> _TDNoRoundingMethodReturnType: ...
    def total_seconds(self) -> _TDTotalSecondsReturnType: ...

class TimedeltaProperties(
    Properties,
    _TimedeltaPropertiesNoRounding[Series[int], Series[float]],
    _DatetimeRoundingMethods[Series[Timedelta]],
):
    @property
    def unit(self) -> TimeUnit: ...
    def as_unit(self, unit: TimeUnit) -> Series[Timedelta]: ...

_PeriodDTReturnTypes = TypeVar(
    "_PeriodDTReturnTypes", bound=Series[Timestamp] | DatetimeIndex
)
_PeriodIntReturnTypes = TypeVar("_PeriodIntReturnTypes", bound=Series[int] | Index[int])
_PeriodStrReturnTypes = TypeVar("_PeriodStrReturnTypes", bound=Series[str] | Index)
_PeriodPAReturnTypes = TypeVar(
    "_PeriodPAReturnTypes", bound=Series[Period] | PeriodIndex
)

class _PeriodProperties(
    Generic[
        _PeriodDTReturnTypes,
        _PeriodIntReturnTypes,
        _PeriodStrReturnTypes,
        _PeriodPAReturnTypes,
    ]
):
    @property
    def start_time(self) -> _PeriodDTReturnTypes: ...
    @property
    def end_time(self) -> _PeriodDTReturnTypes: ...
    @property
    def qyear(self) -> _PeriodIntReturnTypes: ...
    def strftime(self, date_format: str) -> _PeriodStrReturnTypes: ...
    def to_timestamp(
        self,
        freq: PeriodFrequency | None = None,
        how: TimestampConvention = "start",
    ) -> _PeriodDTReturnTypes: ...
    def asfreq(
        self,
        freq: PeriodFrequency | None = None,
        how: Literal["E", "END", "FINISH", "S", "START", "BEGIN"] = "E",
    ) -> _PeriodPAReturnTypes: ...

class PeriodIndexFieldOps(
    _DayLikeFieldOps[Index[int]],
    _PeriodProperties[DatetimeIndex, Index[int], Index, PeriodIndex],
): ...
class PeriodProperties(
    Properties,
    _PeriodProperties[Series[Timestamp], Series[int], Series[str], Series[Period]],
    _DatetimeFieldOps[Series[int]],
    _IsLeapYearProperty[_DTBoolOpsReturnType],
    _FreqProperty[BaseOffset],
): ...
class CombinedDatetimelikeProperties(
    DatetimeProperties[
        Series[int],
        Series[bool],
        Series,
        Series[date],
        Series[time],
        str,
        Series[Timestamp],
        Series[str],
        Series[Period],
    ],
    _TimedeltaPropertiesNoRounding[Series[int], Series[float]],
    _PeriodProperties[Series[Timestamp], Series[int], Series[str], Series[Period]],
): ...

class DatetimeIndexProperties(
    Properties,
    _DatetimeNoTZProperties[
        Index[int],
        np_1darray_bool,
        DatetimeIndex,
        np_1darray_object,
        np_1darray_object,
        BaseOffset,
        DatetimeIndex,
        Index,
        PeriodIndex,
    ],
    _TZProperty,
):
    @property
    def is_normalized(self) -> bool: ...
    @property
    def tzinfo(self) -> _tzinfo | None: ...
    def to_pydatetime(self) -> np_1darray_object: ...
    def std(
        self,
        axis: int | None = None,
        ddof: int = 1,
        keepdims: bool | None = False,
        skipna: bool = True,
    ) -> Timedelta: ...

class TimedeltaIndexProperties(
    Properties,
    _TimedeltaPropertiesNoRounding[Index, Index],
    _DatetimeRoundingMethods[TimedeltaIndex],
): ...

_DtS = TypeVar("_DtS", bound=Timestamp | Timedelta | Period)

# Without the `Never` overload, pyright takes the first match for `Series[Any].dt.freq`
# (microsoft/pyright#12091); the other checkers already infer `Any`.
@type_check_only
class _DtFreqDescriptor:
    @overload
    def __get__(
        self,
        instance: SeriesDtProperties[Never],
        owner: type[SeriesDtProperties[Any]],
        /,
    ) -> Any: ...
    @overload
    def __get__(
        self,
        instance: SeriesDtProperties[Period],
        owner: type[SeriesDtProperties[Any]],
        /,
    ) -> BaseOffset | None: ...
    @overload
    def __get__(
        self,
        instance: SeriesDtProperties[Timestamp] | SeriesDtProperties[Timedelta],
        owner: type[SeriesDtProperties[Any]],
        /,
    ) -> str | None: ...

# Like SeriesStringMethods: each member's `self` names the dtypes that have it,
# so `Series[Any].dt` is checked leniently and needs no `Series[Never]` overload.
@type_check_only
class SeriesDtProperties(Properties, Generic[_DtS]):
    @property
    def year(
        self: SeriesDtProperties[Timestamp] | SeriesDtProperties[Period],
    ) -> Series[int]: ...
    @property
    def month(
        self: SeriesDtProperties[Timestamp] | SeriesDtProperties[Period],
    ) -> Series[int]: ...
    @property
    def day(
        self: SeriesDtProperties[Timestamp] | SeriesDtProperties[Period],
    ) -> Series[int]: ...
    @property
    def hour(
        self: SeriesDtProperties[Timestamp] | SeriesDtProperties[Period],
    ) -> Series[int]: ...
    @property
    def minute(
        self: SeriesDtProperties[Timestamp] | SeriesDtProperties[Period],
    ) -> Series[int]: ...
    @property
    def second(
        self: SeriesDtProperties[Timestamp] | SeriesDtProperties[Period],
    ) -> Series[int]: ...
    # TODO: remove weekday once pandas removes it; use day_of_week (pandas-dev/pandas#12816)
    @property
    def weekday(
        self: SeriesDtProperties[Timestamp] | SeriesDtProperties[Period],
    ) -> Series[int]: ...
    # TODO: remove dayofweek once pandas removes it; use day_of_week (pandas-dev/pandas#64729)
    @property
    def dayofweek(
        self: SeriesDtProperties[Timestamp] | SeriesDtProperties[Period],
    ) -> Series[int]: ...
    @property
    def day_of_week(
        self: SeriesDtProperties[Timestamp] | SeriesDtProperties[Period],
    ) -> Series[int]: ...
    # TODO: remove dayofyear once pandas removes it; use day_of_year (pandas-dev/pandas#64729)
    @property
    def dayofyear(
        self: SeriesDtProperties[Timestamp] | SeriesDtProperties[Period],
    ) -> Series[int]: ...
    @property
    def day_of_year(
        self: SeriesDtProperties[Timestamp] | SeriesDtProperties[Period],
    ) -> Series[int]: ...
    @property
    def quarter(
        self: SeriesDtProperties[Timestamp] | SeriesDtProperties[Period],
    ) -> Series[int]: ...
    @property
    def days_in_month(
        self: SeriesDtProperties[Timestamp] | SeriesDtProperties[Period],
    ) -> Series[int]: ...
    # TODO: remove daysinmonth once pandas removes it; use days_in_month (pandas-dev/pandas#64729)
    @property
    def daysinmonth(
        self: SeriesDtProperties[Timestamp] | SeriesDtProperties[Period],
    ) -> Series[int]: ...
    @property
    def is_leap_year(
        self: SeriesDtProperties[Timestamp] | SeriesDtProperties[Period],
    ) -> Series[bool]: ...
    def strftime(
        self: SeriesDtProperties[Timestamp] | SeriesDtProperties[Period],
        date_format: str,
    ) -> Series[str]: ...
    freq: _DtFreqDescriptor
    @property
    def microsecond(self: SeriesDtProperties[Timestamp]) -> Series[int]: ...
    @property
    def nanosecond(self: SeriesDtProperties[Timestamp]) -> Series[int]: ...
    @property
    def is_month_start(self: SeriesDtProperties[Timestamp]) -> Series[bool]: ...
    @property
    def is_month_end(self: SeriesDtProperties[Timestamp]) -> Series[bool]: ...
    @property
    def is_quarter_start(self: SeriesDtProperties[Timestamp]) -> Series[bool]: ...
    @property
    def is_quarter_end(self: SeriesDtProperties[Timestamp]) -> Series[bool]: ...
    @property
    def is_year_start(self: SeriesDtProperties[Timestamp]) -> Series[bool]: ...
    @property
    def is_year_end(self: SeriesDtProperties[Timestamp]) -> Series[bool]: ...
    @property
    def tz(self: SeriesDtProperties[Timestamp]) -> _tzinfo | None: ...
    @property
    def date(self: SeriesDtProperties[Timestamp]) -> Series[dt.date]: ...
    @property
    def time(self: SeriesDtProperties[Timestamp]) -> Series[dt.time]: ...
    @property
    def timetz(self: SeriesDtProperties[Timestamp]) -> Series[dt.time]: ...
    def to_period(
        self: SeriesDtProperties[Timestamp], freq: PeriodFrequency | None = None
    ) -> Series[Period]: ...
    def tz_localize(
        self: SeriesDtProperties[Timestamp],
        tz: TimeZones,
        ambiguous: TimeAmbiguous = "raise",
        nonexistent: TimeNonexistent = "raise",
    ) -> Series[Timestamp]: ...
    def tz_convert(
        self: SeriesDtProperties[Timestamp], tz: TimeZones
    ) -> Series[Timestamp]: ...
    def normalize(self: SeriesDtProperties[Timestamp]) -> Series[Timestamp]: ...
    def month_name(
        self: SeriesDtProperties[Timestamp], locale: str | None = None
    ) -> Series[str]: ...
    def day_name(
        self: SeriesDtProperties[Timestamp], locale: str | None = None
    ) -> Series[str]: ...
    def to_pydatetime(self: SeriesDtProperties[Timestamp]) -> Series: ...
    def isocalendar(self: SeriesDtProperties[Timestamp]) -> DataFrame: ...
    def round(
        self: SeriesDtProperties[Timestamp] | SeriesDtProperties[Timedelta],
        freq: Frequency | timedelta | None,
        ambiguous: TimeAmbiguous = "raise",
        nonexistent: TimeNonexistent = "raise",
    ) -> Series[_DtS]: ...
    def floor(
        self: SeriesDtProperties[Timestamp] | SeriesDtProperties[Timedelta],
        freq: Frequency | timedelta | None,
        ambiguous: TimeAmbiguous = "raise",
        nonexistent: TimeNonexistent = "raise",
    ) -> Series[_DtS]: ...
    def ceil(
        self: SeriesDtProperties[Timestamp] | SeriesDtProperties[Timedelta],
        freq: Frequency | timedelta | None,
        ambiguous: TimeAmbiguous = "raise",
        nonexistent: TimeNonexistent = "raise",
    ) -> Series[_DtS]: ...
    @property
    def unit(
        self: SeriesDtProperties[Timestamp] | SeriesDtProperties[Timedelta],
    ) -> TimeUnit: ...
    def as_unit(
        self: SeriesDtProperties[Timestamp] | SeriesDtProperties[Timedelta],
        unit: TimeUnit,
    ) -> Series[_DtS]: ...
    def to_pytimedelta(self: SeriesDtProperties[Timedelta]) -> np_1darray_object: ...
    @property
    def components(self: SeriesDtProperties[Timedelta]) -> DataFrame: ...
    @property
    def days(self: SeriesDtProperties[Timedelta]) -> Series[int]: ...
    @property
    def seconds(self: SeriesDtProperties[Timedelta]) -> Series[int]: ...
    @property
    def microseconds(self: SeriesDtProperties[Timedelta]) -> Series[int]: ...
    @property
    def nanoseconds(self: SeriesDtProperties[Timedelta]) -> Series[int]: ...
    def total_seconds(self: SeriesDtProperties[Timedelta]) -> Series[float]: ...
    @property
    def start_time(self: SeriesDtProperties[Period]) -> Series[Timestamp]: ...
    @property
    def end_time(self: SeriesDtProperties[Period]) -> Series[Timestamp]: ...
    @property
    def qyear(self: SeriesDtProperties[Period]) -> Series[int]: ...
    def to_timestamp(
        self: SeriesDtProperties[Period],
        freq: PeriodFrequency | None = None,
        how: TimestampConvention = "start",
    ) -> Series[Timestamp]: ...
    def asfreq(
        self: SeriesDtProperties[Period],
        freq: PeriodFrequency | None = None,
        how: Literal["E", "END", "FINISH", "S", "START", "BEGIN"] = "E",
    ) -> Series[Period]: ...

@type_check_only
class DtDescriptor:
    def __get__(
        self, instance: Series[_DtS], owner: type[Series], /
    ) -> SeriesDtProperties[_DtS]: ...

@type_check_only
class ArrayDescriptor:
    @overload
    def __get__(
        self, instance: IndexOpsMixin[Never], owner: type[IndexOpsMixin], /
    ) -> ExtensionArray: ...
    @overload
    def __get__(
        self,
        instance: IndexOpsMixin[CategoricalDtype[CategoricalValueT]],
        owner: type[IndexOpsMixin],
        /,
    ) -> Categorical[CategoricalValueT]: ...
    @overload
    def __get__(
        self, instance: IndexOpsMixin[Interval], owner: type[IndexOpsMixin], /
    ) -> IntervalArray: ...
    @overload
    def __get__(
        self, instance: IndexOpsMixin[Timestamp], owner: type[IndexOpsMixin], /
    ) -> DatetimeArray: ...
    @overload
    def __get__(
        self, instance: IndexOpsMixin[Timedelta], owner: type[IndexOpsMixin], /
    ) -> TimedeltaArray: ...
    # should be NumpyExtensionArray
    @overload
    def __get__(
        self, instance: IndexOpsMixin, owner: type[IndexOpsMixin], /
    ) -> ExtensionArray: ...
