from collections import defaultdict
from collections.abc import Generator
import csv
from functools import partial
import io
import os
from pathlib import Path
import sqlite3
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    assert_type,
    get_args,
)
import uuid

import numpy as np
from odf.opendocument import OpenDocument  # pyright: ignore[reportMissingTypeStubs]
from openpyxl.workbook.workbook import Workbook as OpenXlWorkbook
import pandas as pd
from pandas import (
    DataFrame,
    HDFStore,
    Series,
    errors,
    read_clipboard,
    read_csv,
    read_excel,
    read_feather,
    read_fwf,
    read_hdf,
    read_html,
    read_json,
    read_orc,
    read_parquet,
    read_pickle,
    read_sas,
    read_spss,
    read_sql,
    read_sql_query,
    read_sql_table,
    read_stata,
    read_table,
    read_xml,
)
from pandas.api.typing import JsonReader
from pandas.api.typing.aliases import DtypeObj  # noqa: F401
import pytest
import sqlalchemy
import sqlalchemy.orm
import sqlalchemy.orm.decl_api
from xlsxwriter.workbook import (  # pyright: ignore[reportMissingTypeStubs]
    Workbook as XlsxWorkbook,
)

from pandas._libs.lib import NoDefault
from pandas._typing import (
    CompressionOptions,
    DtypeBackend,
    JSONEngine,
    StorageOptions,
    TimeUnit,
)
from pandas.errors import Pandas4Warning

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    WINDOWS,
    check,
    check_series,
    pytest_warns_bounded,
    pytest_warns_excel_pandas4,
)

from pandas.io.iceberg import read_iceberg
from pandas.io.parsers import TextFileReader
from pandas.io.pytables import (
    TableIterator,
    Term,
)
from pandas.io.sas.sas7bdat import SAS7BDATReader
from pandas.io.sas.sas_xport import XportReader
from pandas.io.stata import StataReader

DF = DataFrame({"a": [1, 2, 3], "b": [0.0, 0.0, 0.0]})
CWD = Path(__file__).parent.resolve()


def test_orc(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    check(assert_type(DF.to_orc(path_str), None), type(None))
    check(assert_type(read_orc(path_str), DataFrame), DataFrame)


def test_orc_path(tmp_path: Path) -> None:
    path = tmp_path / str(uuid.uuid4())
    check(assert_type(DF.to_orc(path), None), type(None))
    check(assert_type(read_orc(path), DataFrame), DataFrame)


def test_orc_buffer(tmp_path: Path) -> None:
    path = tmp_path / str(uuid.uuid4())
    with path.open("wb") as file_w:
        check(assert_type(DF.to_orc(file_w), None), type(None))

    with path.open("rb") as file_r:
        check(assert_type(read_orc(file_r), DataFrame), DataFrame)


def test_orc_columns(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    check(assert_type(DF.to_orc(path_str, index=False), None), type(None))
    check(assert_type(read_orc(path_str, columns=["a"]), DataFrame), DataFrame)


def test_orc_bytes() -> None:
    check(assert_type(DF.to_orc(index=False), bytes), bytes)


def test_xml(tmp_path: Path) -> None:
    path = tmp_path / str(uuid.uuid4())
    path_str = str(path)
    check(assert_type(DF.to_xml(path_str), None), type(None))
    check(assert_type(read_xml(path_str), DataFrame), DataFrame)
    with path.open("rb") as f:
        check(assert_type(read_xml(f), DataFrame), DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        DF.to_xml(path_str, True)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_xml_str() -> None:
    out = check(assert_type(DF.to_xml(), str), str)
    check(assert_type(read_xml(io.StringIO(out)), DataFrame), DataFrame)


def test_pickle(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    check(assert_type(DF.to_pickle(path_str), None), type(None))
    check(assert_type(read_pickle(path_str), Any), DataFrame)


def test_pickle_file_handle(tmp_path: Path) -> None:
    path = tmp_path / str(uuid.uuid4())
    check(assert_type(DF.to_pickle(str(path)), None), type(None))
    with path.open("rb") as file:
        check(assert_type(read_pickle(file), Any), DataFrame)


def test_pickle_path(tmp_path: Path) -> None:
    path = tmp_path / str(uuid.uuid4())
    path_str = str(path)
    check(assert_type(DF.to_pickle(path_str), None), type(None))
    check(assert_type(read_pickle(path), Any), DataFrame)


def test_pickle_protocol(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    DF.to_pickle(path_str, protocol=3)
    check(assert_type(read_pickle(path_str), Any), DataFrame)


def test_pickle_compression(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    DF.to_pickle(path_str, compression="gzip")
    check(assert_type(read_pickle(path_str, compression="gzip"), Any), DataFrame)

    check(assert_type(read_pickle(path_str, compression="gzip"), Any), DataFrame)


def test_pickle_storage_options(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    DF.to_pickle(path_str, storage_options={})

    check(assert_type(read_pickle(path_str, storage_options={}), Any), DataFrame)


def test_to_pickle_series(tmp_path: Path) -> None:
    s: Series = DF["a"]
    path_str = str(tmp_path / str(uuid.uuid4()))
    check(assert_type(s.to_pickle(path_str), None), type(None))
    check_series(assert_type(read_pickle(path_str), Any), np.dtypes.Int64DType)


def test_read_stata_df(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    DF.to_stata(path_str)
    check(assert_type(read_stata(path_str), pd.DataFrame), pd.DataFrame)


def test_read_stata_iterator(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    DF.to_stata(path_str)
    check(assert_type(read_stata(path_str, iterator=True), StataReader), StataReader)
    reader = read_stata(path_str, chunksize=1)
    check(assert_type(reader, StataReader), StataReader)


def _true_if_b(s: str) -> bool:
    return s == "b"


def _true_if_greater_than_0(i: int) -> bool:
    return i > 0


def _true_if_first_param_is_head(t: tuple[str, int]) -> bool:
    return t[0] == "head"


def test_clipboard() -> None:
    try:
        DF.to_clipboard()
    except errors.PyperclipException:
        pytest.skip("clipboard not available for testing")
    check(assert_type(read_clipboard(), DataFrame), DataFrame)
    check(assert_type(read_clipboard(iterator=False), DataFrame), DataFrame)
    check(assert_type(read_clipboard(chunksize=None), DataFrame), DataFrame)
    check(
        assert_type(read_clipboard(dtype=defaultdict(lambda: "f8")), DataFrame),
        DataFrame,
    )
    check(
        assert_type(read_clipboard(dtype={"first": "f8"}), DataFrame),
        DataFrame,
    )
    # GH 1844
    clipboard_dtypes = {"first": "f8"}
    check(
        assert_type(read_clipboard(dtype=clipboard_dtypes), DataFrame),
        DataFrame,
    )
    check(assert_type(read_clipboard(names=None), DataFrame), DataFrame)
    check(
        assert_type(read_clipboard(names=("first", "second"), header=0), DataFrame),
        DataFrame,
    )
    check(assert_type(read_clipboard(names=range(2), header=0), DataFrame), DataFrame)
    check(assert_type(read_clipboard(names=(1, "two"), header=0), DataFrame), DataFrame)
    check(
        assert_type(
            read_clipboard(names=(("first", 1), ("last", 2)), header=0), DataFrame
        ),
        DataFrame,
    )
    check(
        assert_type(read_clipboard(usecols=None), DataFrame),
        DataFrame,
    )
    check(
        assert_type(read_clipboard(usecols=["a"]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(read_clipboard(usecols=(0,)), DataFrame),
        DataFrame,
    )
    check(
        assert_type(read_clipboard(usecols=range(1)), DataFrame),
        DataFrame,
    )
    check(
        assert_type(read_clipboard(usecols=_true_if_b), DataFrame),
        DataFrame,
    )
    check(
        assert_type(
            read_clipboard(
                names=[1, 2], usecols=_true_if_greater_than_0, header=0, index_col=0
            ),
            DataFrame,
        ),
        DataFrame,
    )
    check(
        assert_type(
            read_clipboard(
                names=(("head", 1), ("tail", 2)),
                usecols=_true_if_first_param_is_head,
                header=0,
                index_col=0,
            ),
            DataFrame,
        ),
        DataFrame,
    )
    # Passing kwargs for to_csv
    DF.to_clipboard(quoting=csv.QUOTE_ALL)
    DF.to_clipboard(sep=",", index=False)
    if TYPE_CHECKING_INVALID_USAGE:
        pd.read_clipboard(names="abcd")  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]
        pd.read_clipboard(usecols="abcd")  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]

    if TYPE_CHECKING_INVALID_USAGE:
        DF.to_clipboard(True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[bad-argument-count] # ty: ignore[too-many-positional-arguments]
        read_clipboard(verbose=False)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        read_clipboard(infer_datetime_format=False)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        read_clipboard(keep_date_col=False)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        read_clipboard(date_parser=None)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        read_clipboard(delim_whitespace=False)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        read_clipboard(delimiter=None)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        read_clipboard(sep=None)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]


def test_clipboard_iterator() -> None:
    try:
        DF.to_clipboard()
    except errors.PyperclipException:
        pytest.skip("clipboard not available for testing")
    check(assert_type(read_clipboard(iterator=True), TextFileReader), TextFileReader)
    check(
        assert_type(read_clipboard(iterator=True, chunksize=None), TextFileReader),
        TextFileReader,
    )
    check(assert_type(read_clipboard(chunksize=1), TextFileReader), TextFileReader)
    check(
        assert_type(read_clipboard(iterator=False, chunksize=1), TextFileReader),
        TextFileReader,
    )


def test_sas_bdat() -> None:
    path = Path(CWD, "data", "airline.sas7bdat")
    check(assert_type(read_sas(path), DataFrame), DataFrame)
    check(assert_type(read_sas(path, encoding="infer"), DataFrame), DataFrame)
    check(assert_type(read_sas(path, encoding=None), DataFrame), DataFrame)
    with check(
        assert_type(read_sas(path, iterator=True), SAS7BDATReader | XportReader),
        SAS7BDATReader,
    ):
        pass
    with check(
        assert_type(read_sas(path, iterator=True, format="sas7bdat"), SAS7BDATReader),
        SAS7BDATReader,
    ):
        pass
    with check(
        assert_type(read_sas(path, chunksize=1), SAS7BDATReader | XportReader),
        SAS7BDATReader,
    ):
        pass
    with check(
        assert_type(read_sas(path, chunksize=1, format="sas7bdat"), SAS7BDATReader),
        SAS7BDATReader,
    ):
        pass


def test_sas_xport() -> None:
    path = Path(CWD, "data", "SSHSV1_A.xpt")
    check(assert_type(read_sas(path), DataFrame), DataFrame)
    with check(
        assert_type(read_sas(path, iterator=True), SAS7BDATReader | XportReader),
        XportReader,
    ):
        pass
    with check(
        assert_type(read_sas(path, iterator=True, format="xport"), XportReader),
        XportReader,
    ):
        pass
    with check(
        assert_type(read_sas(path, chunksize=1), SAS7BDATReader | XportReader),
        XportReader,
    ):
        pass
    with check(
        assert_type(read_sas(path, chunksize=1, format="xport"), XportReader),
        XportReader,
    ):
        pass


@pytest.mark.filterwarnings("ignore:serializing objects with pickle:Warning")
def test_hdf(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    check(assert_type(DF.to_hdf(path_str, key="df"), None), type(None))
    check(
        assert_type(read_hdf(path_str), "DataFrame | Series[Any, DtypeObj]"), DataFrame
    )
    with pytest_warns_bounded(
        Pandas4Warning,
        match="The 'dropna' keyword in HDFStore.put is deprecated",
        lower="3.1.0",
        upper="4.0.0",
    ):
        check(assert_type(DF.to_hdf(path_str, key="df", dropna=True), None), type(None))


@pytest.mark.filterwarnings("ignore:serializing objects with pickle:Warning")
def test_hdfstore(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    store = HDFStore(path_str, model="w")
    check(assert_type(store, HDFStore), HDFStore)
    check(
        assert_type(store.put("df", DF, "table", track_times=False), None), type(None)
    )
    check(assert_type(store.append("df2", DF, "table"), None), type(None))
    with pytest_warns_bounded(
        Pandas4Warning,
        match="The default value of 'track_times' in HDFStore.put will change",
        lower="3.1.0",
        upper="4.0.0",
    ):
        check(assert_type(store.put("df5", DF), None), type(None))
    with pytest_warns_bounded(
        Pandas4Warning,
        match="The 'dropna' keyword in HDFStore.put is deprecated",
        lower="3.1.0",
        upper="4.0.0",
    ):
        check(
            assert_type(store.put("df3", DF, track_times=False, dropna=True), None),
            type(None),
        )
    with pytest_warns_bounded(
        Pandas4Warning,
        match="The 'dropna' keyword in HDFStore.append is deprecated",
        lower="3.1.0",
        upper="4.0.0",
    ):
        check(assert_type(store.append("df4", DF, dropna=True), None), type(None))
    check(assert_type(store.keys(), list[str]), list)
    check(assert_type(store.info(), str), str)
    check(
        assert_type(
            store.select("df", start=0, stop=1), "DataFrame | Series[Any, DtypeObj]"
        ),
        DataFrame,
    )
    check(
        assert_type(
            store.select("df", where="index>=1"), "DataFrame | Series[Any, DtypeObj]"
        ),
        DataFrame,
    )
    check(
        assert_type(
            store.select("df", where=Term("index>=1")),
            "DataFrame | Series[Any, DtypeObj]",
        ),
        DataFrame,
    )
    check(
        assert_type(
            store.select("df", where=[Term("index>=1")]),
            "DataFrame | Series[Any, DtypeObj]",
        ),
        DataFrame,
    )
    check(assert_type(store.get("df"), "DataFrame | Series[Any, DtypeObj]"), DataFrame)
    for key in store:
        check(assert_type(key, str), str)
    check(assert_type(store.close(), None), type(None))

    store = HDFStore(path_str, model="r")
    check(
        assert_type(read_hdf(store, "df"), "DataFrame | Series[Any, DtypeObj]"),
        DataFrame,
    )
    store.close()


@pytest.mark.filterwarnings("ignore:serializing objects with pickle:Warning")
def test_read_hdf_iterator(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    check(assert_type(DF.to_hdf(path_str, key="df", format="table"), None), type(None))
    ti = read_hdf(path_str, chunksize=1)
    check(assert_type(ti, TableIterator), TableIterator)
    ti.close()

    ti = read_hdf(path_str, "df", iterator=True)
    check(assert_type(ti, TableIterator), TableIterator)
    for _ in ti:
        pass
    ti.close()


@pytest.mark.filterwarnings("ignore:serializing objects with pickle:Warning")
def test_hdf_context_manager(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    check(assert_type(DF.to_hdf(path_str, key="df", format="table"), None), type(None))
    with HDFStore(path_str, mode="r") as store:
        check(assert_type(store.is_open, bool), bool)
        check(
            assert_type(store.get("df"), "DataFrame | Series[Any, DtypeObj]"), DataFrame
        )


@pytest.mark.filterwarnings("ignore:serializing objects with pickle:Warning")
def test_hdf_series(tmp_path: Path) -> None:
    s = DF["a"]
    path_str = str(tmp_path / str(uuid.uuid4()))
    check(assert_type(s.to_hdf(path_str, key="s"), None), type(None))
    check_series(
        assert_type(read_hdf(path_str, "s"), "DataFrame | Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )


def test_spss() -> None:
    path_str = Path(CWD, "data", "labelled-num.sav")
    check(
        assert_type(read_spss(path_str, convert_categoricals=True), DataFrame),
        DataFrame,
    )
    check(
        assert_type(read_spss(str(path_str), usecols=["VAR00002"]), DataFrame),
        DataFrame,
    )


def test_spss_kwargs() -> None:
    """Test passing kwargs to read_spss."""
    path_str = Path(CWD, "data", "labelled-num.sav")

    check(
        assert_type(
            pd.read_spss(path_str, convert_categoricals=True, row_limit=1), pd.DataFrame
        ),
        pd.DataFrame,
    )


def test_json(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    check(assert_type(DF.to_json(path_str), None), type(None))
    check(assert_type(read_json(path_str), DataFrame), DataFrame)
    with pytest_warns_bounded(
        Pandas4Warning,
        match="The 'convert_dates' keyword in read_json is deprecated",
        lower="3.1.0",
        upper="4.0.0",
    ):
        check(
            assert_type(read_json(path_str, convert_dates=False), DataFrame), DataFrame
        )
    with pytest_warns_bounded(
        Pandas4Warning,
        match="The 'keep_default_dates' keyword in read_json is deprecated",
        lower="3.1.0",
        upper="4.0.0",
    ):
        check(
            assert_type(read_json(path_str, keep_default_dates=False), DataFrame),
            DataFrame,
        )
    json_str = DF.to_json()
    check(assert_type(json_str, str), str)
    bin_json = io.StringIO(json_str)
    check(assert_type(read_json(bin_json), DataFrame), DataFrame)


def test_json_dataframe_bytes() -> None:
    """Test DataFrame.to_json with bytesIO buffer."""
    buffer = io.BytesIO()
    df = pd.DataFrame()
    check(assert_type(df.to_json(buffer, compression="gzip"), None), type(None))
    check(assert_type(df.to_json(buffer), None), type(None))


def test_json_series_bytes() -> None:
    """Test Series.to_json with bytesIO buffer."""
    buffer = io.BytesIO()
    sr = pd.Series()
    check(assert_type(sr.to_json(buffer, compression="gzip"), None), type(None))
    check(assert_type(sr.to_json(buffer), None), type(None))


def test_json_series(tmp_path: Path) -> None:
    s = DF["a"]
    path_str = str(tmp_path / str(uuid.uuid4()))
    check(assert_type(s.to_json(path_str), None), type(None))
    check_series(
        assert_type(read_json(path_str, typ="series"), "Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )
    check(assert_type(DF.to_json(), str), str)
    check_series(
        assert_type(
            read_json(io.StringIO(s.to_json(orient=None)), typ="series", orient=None),
            "Series[Any, DtypeObj]",
        ),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(
            read_json(
                io.StringIO(s.to_json(orient="split")), typ="series", orient="split"
            ),
            "Series[Any, DtypeObj]",
        ),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(
            read_json(
                io.StringIO(s.to_json(orient="records")), typ="series", orient="records"
            ),
            "Series[Any, DtypeObj]",
        ),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(
            read_json(
                io.StringIO(s.to_json(orient="index")), typ="series", orient="index"
            ),
            "Series[Any, DtypeObj]",
        ),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(
            read_json(
                io.StringIO(s.to_json(orient="table")), typ="series", orient="table"
            ),
            "Series[Any, DtypeObj]",
        ),
        np.dtypes.ObjectDType,
    )


def test_json_chunk(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    check(assert_type(DF.to_json(path_str), None), type(None))
    json_reader = read_json(path_str, chunksize=1, lines=True)
    check(assert_type(json_reader, "JsonReader[DataFrame]"), JsonReader)
    for sub_df in json_reader:
        check(assert_type(sub_df, DataFrame), DataFrame)
    check(assert_type(DF.to_json(), str), str)


def test_json_reader_init(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    DF.to_json(path_str, orient="records", lines=True)
    json_reader: JsonReader[DataFrame] = JsonReader(
        path_str,
        orient="records",
        typ="frame",
        dtype={"a": "int64"},
        convert_axes=True,
        convert_dates=["a"],
        keep_default_dates=False,
        precise_float=True,
        date_unit="ms",
        encoding="utf-8",
        lines=True,
        chunksize=1,
        compression="infer",
        nrows=5,
        storage_options=None,
        encoding_errors="ignore",
        dtype_backend="numpy_nullable",
        engine="ujson",
    )
    check(assert_type(json_reader, JsonReader[DataFrame]), JsonReader)

    check(assert_type(json_reader.typ, Literal["frame", "series"]), str)
    check(assert_type(json_reader.convert_axes, bool | None), bool)
    check(assert_type(json_reader.convert_dates, bool | list[str]), list)
    check(assert_type(json_reader.keep_default_dates, bool), bool)
    check(assert_type(json_reader.precise_float, bool), bool)
    check(assert_type(json_reader.lines, bool), bool)
    check(assert_type(json_reader.chunksize, int | None), int)
    check(assert_type(json_reader.nrows, int | None), int)
    check(assert_type(json_reader.nrows_seen, int), int)
    assert assert_type(
        json_reader.orient,
        Literal["split", "records", "index", "columns", "values", "table"] | None,
    ) in {"split", "records", "index", "columns", "values", "table"}
    check(assert_type(json_reader.date_unit, TimeUnit | None), str)
    check(assert_type(json_reader.encoding, str | None), str)
    assert assert_type(
        json_reader.encoding_errors,
        (
            Literal[
                "strict", "ignore", "replace", "backslashreplace", "surrogateescape"
            ]
            | None
        ),
    ) in {"strict", "ignore", "replace", "backslashreplace", "surrogateescape"}
    check(assert_type(json_reader.engine, JSONEngine), str)
    assert assert_type(json_reader.dtype_backend, DtypeBackend | NoDefault) in get_args(
        DtypeBackend
    )
    check(assert_type(json_reader.compression, CompressionOptions), str)
    check(assert_type(json_reader.storage_options, StorageOptions | None), type(None))

    for sub_df in json_reader:
        check(assert_type(sub_df, DataFrame), DataFrame)
    json_reader.close()


def test_parquet(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    check(assert_type(DF.to_parquet(path_str), None), type(None))
    check(assert_type(DF.to_parquet(), bytes), bytes)
    check(assert_type(read_parquet(path_str), DataFrame), DataFrame)
    with pytest_warns_bounded(
        Pandas4Warning,
        match="all arguments of read_parquet except for the argument 'source'",
        lower="3.2.0",
        upper="4.0.0",
    ):
        check(assert_type(read_parquet(path_str, "pyarrow"), DataFrame), DataFrame)
    with pytest_warns_bounded(
        Pandas4Warning,
        match="engine='auto' is deprecated",
        lower="3.1.0",
        upper="4.0.0",
    ):
        check(assert_type(read_parquet(path_str, engine="auto"), DataFrame), DataFrame)
    check(
        assert_type(
            read_parquet(
                path_str,
                engine="pyarrow",
                columns=["a"],
                filesystem=None,
            ),
            DataFrame,
        ),
        DataFrame,
    )


def test_parquet_to_pandas() -> None:
    """Test passing `to_pandas_kwargs` in read_parquet."""

    if TYPE_CHECKING_INVALID_USAGE:
        read_parquet(Path(), to_pandas_kwargs={"categories": ["a", "b"]})  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]


def test_parquet_options(tmp_path: Path) -> None:
    path_str = str(tmp_path / f"{uuid.uuid4()}test.parquet")
    check(
        assert_type(DF.to_parquet(path_str, compression=None, index=True), None),
        type(None),
    )
    check(assert_type(read_parquet(path_str), DataFrame), DataFrame)
    check(assert_type(read_parquet(path_str), DataFrame), DataFrame)

    sel = [("a", ">", 2)]
    check(assert_type(read_parquet(path_str, filters=sel), DataFrame), DataFrame)


def test_feather(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    check(assert_type(DF.to_feather(path_str), None), type(None))
    check(assert_type(read_feather(path_str), DataFrame), DataFrame)
    check(assert_type(read_feather(path_str, columns=["a"]), DataFrame), DataFrame)
    with io.BytesIO() as bio:
        check(assert_type(DF.to_feather(bio), None), type(None))
        bio.seek(0)
        check(assert_type(read_feather(bio), DataFrame), DataFrame)


def test_read_csv(tmp_path: Path) -> None:
    path = tmp_path / str(uuid.uuid4())
    path_str = str(path)
    check(assert_type(DF.to_csv(path_str), None), type(None))
    check(assert_type(read_csv(path_str), DataFrame), DataFrame)
    with path.open() as csv_file:
        check(assert_type(read_csv(csv_file), DataFrame), DataFrame)
    with path.open() as csv_file:
        sio = io.StringIO(csv_file.read())
        check(assert_type(read_csv(sio), DataFrame), DataFrame)
    check(assert_type(read_csv(path_str, iterator=False), DataFrame), DataFrame)
    check(assert_type(read_csv(path_str, chunksize=None), DataFrame), DataFrame)
    check(
        assert_type(read_csv(path_str, dtype=defaultdict(lambda: "f8")), DataFrame),
        DataFrame,
    )
    check(
        assert_type(read_csv(path_str, dtype={"first": "f8"}), DataFrame),
        DataFrame,
    )

    def cols(x: str) -> bool:
        return x in ["a", "b"]

    pd.read_csv(path_str, usecols=cols)

    if TYPE_CHECKING_INVALID_USAGE:
        pd.read_csv(path_str, keep_date_col=False)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        pd.read_csv(path_str, verbose=False)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        pd.read_csv(path_str, infer_datetime_format=False)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        pd.read_csv(path_str, date_parser=None)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        pd.read_csv(path_str, delim_whitespace=False)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_read_csv_iterator(tmp_path: Path) -> None:
    path = tmp_path / str(uuid.uuid4())
    path_str = str(path)
    check(assert_type(DF.to_csv(path_str), None), type(None))
    tfr = read_csv(path_str, iterator=True)
    check(assert_type(tfr, TextFileReader), TextFileReader)
    tfr.close()
    tfr2 = read_csv(path, chunksize=1)
    check(assert_type(tfr2, TextFileReader), TextFileReader)
    tfr2.close()


def _true_if_col1(s: str) -> bool:
    return s == "col1"


def test_types_read_csv_num(tmp_path: Path) -> None:
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]})
    check(assert_type(df.to_csv(), str), str)

    path_str = str(tmp_path / str(uuid.uuid4()))
    df.to_csv(path_str)
    check(assert_type(pd.read_csv(path_str), pd.DataFrame), pd.DataFrame)
    check(assert_type(pd.read_csv(path_str, sep="a"), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(pd.read_csv(path_str, sep=None, engine="python"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.read_csv(path_str, delimiter=None, engine="python"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(assert_type(pd.read_csv(path_str, header=None), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(
            pd.read_csv(
                path_str,
                engine="python",
                true_values=["no", "No", "NO"],
                na_filter=False,
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.read_csv(
                path_str,
                skiprows=lambda x: x in [0, 2],
                skip_blank_lines=True,
                dayfirst=False,
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(assert_type(pd.read_csv(path_str, nrows=2), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(pd.read_csv(path_str, dtype={"a": float, "b": int}), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(pd.read_csv(path_str, usecols=["col1"]), pd.DataFrame), pd.DataFrame
    )
    check(assert_type(pd.read_csv(path_str, usecols=[0]), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(pd.read_csv(path_str, usecols=np.array([0])), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(pd.read_csv(path_str, usecols=("col1",)), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.read_csv(path_str, usecols=pd.Series(data=["col1"])), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(pd.read_csv(path_str, converters=None), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(
            pd.read_csv(path_str, names=("first", "second"), header=0), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(pd.read_csv(path_str, names=range(2), header=0), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(pd.read_csv(path_str, names=(1, "two"), header=0), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.read_csv(path_str, names=(("first", 1), ("last", 2)), header=0),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(assert_type(pd.read_csv(path_str, usecols=None), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(pd.read_csv(path_str, usecols=["col1"]), pd.DataFrame), pd.DataFrame
    )
    check(assert_type(pd.read_csv(path_str, usecols=(0,)), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(pd.read_csv(path_str, usecols=range(1)), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(pd.read_csv(path_str, usecols=_true_if_col1), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.read_csv(
                path_str,
                names=[1, 2],
                usecols=_true_if_greater_than_0,
                header=0,
                index_col=0,
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.read_csv(
                path_str,
                names=(("head", 1), ("tail", 2)),
                usecols=_true_if_first_param_is_head,
                header=0,
                index_col=0,
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        pd.read_csv(path_str, names="abcd")  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]
        pd.read_csv(path_str, usecols="abcd")  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]

        def cols2(x: set[float]) -> bool:
            return sum(x) < 1.0

        pd.read_csv("file.csv", usecols=cols2)  # type: ignore[type-var] # pyright: ignore[reportArgumentType]

    tfr1 = pd.read_csv(path_str, nrows=2, iterator=True, chunksize=3)
    check(assert_type(tfr1, TextFileReader), TextFileReader)
    tfr1.close()

    tfr2 = pd.read_csv(path_str, nrows=2, chunksize=1)
    check(assert_type(tfr2, TextFileReader), TextFileReader)
    tfr2.close()

    tfr3 = pd.read_csv(path_str, nrows=2, iterator=False, chunksize=1)
    check(assert_type(tfr3, TextFileReader), TextFileReader)
    tfr3.close()

    tfr4 = pd.read_csv(path_str, nrows=2, iterator=True)
    check(assert_type(tfr4, TextFileReader), TextFileReader)
    tfr4.close()


def test_types_read_csv_date(tmp_path: Path) -> None:
    df_dates = pd.DataFrame(data={"col1": ["2023-03-15", "2023-04-20"]})

    path_str = str(tmp_path / str(uuid.uuid4()))
    df_dates.to_csv(path_str)

    check(
        assert_type(
            pd.read_csv(path_str, parse_dates=["col1"], date_format="%Y-%m-%d"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.read_csv(
                path_str, parse_dates=["col1"], date_format={"col1": "%Y-%m-%d"}
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.read_csv(path_str, parse_dates=["col1"], date_format={1: "%Y-%m-%d"}),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )


def test_read_csv_dtype_dict() -> None:
    # GH 1842
    csv = io.StringIO("i,f\n1,2.5\n")

    my_col_types = {
        "i": int,
        "f": float,
    }

    check(assert_type(pd.read_csv(csv, dtype=my_col_types), pd.DataFrame), pd.DataFrame)


def test_read_table(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    check(assert_type(DF.to_csv(path_str, sep="\t"), None), type(None))
    check(assert_type(read_table(path_str), DataFrame), DataFrame)
    check(
        assert_type(read_table(path_str, sep=None, engine="python"), DataFrame),
        DataFrame,
    )
    check(
        assert_type(read_table(path_str, delimiter=None, engine="python"), DataFrame),
        DataFrame,
    )
    check(assert_type(read_table(path_str, iterator=False), DataFrame), DataFrame)
    check(assert_type(read_table(path_str, chunksize=None), DataFrame), DataFrame)
    check(
        assert_type(read_table(path_str, dtype=defaultdict(lambda: "f8")), DataFrame),
        DataFrame,
    )
    check(
        assert_type(read_table(path_str, dtype={"first": "f8"}), DataFrame),
        DataFrame,
    )
    # GH 1844
    table_col_types = {"a": int, "b": float}
    check(
        assert_type(read_table(path_str, dtype=table_col_types), DataFrame),
        DataFrame,
    )
    check(
        assert_type(
            read_table(path_str, names=("first", "second"), header=0), DataFrame
        ),
        DataFrame,
    )
    check(
        assert_type(read_table(path_str, names=range(2), header=0), DataFrame),
        DataFrame,
    )
    check(
        assert_type(read_table(path_str, names=(1, "two"), header=0), DataFrame),
        DataFrame,
    )
    check(
        assert_type(
            read_table(path_str, names=(("first", 1), ("last", 2)), header=0), DataFrame
        ),
        DataFrame,
    )
    check(
        assert_type(read_table(path_str, usecols=None), DataFrame),
        DataFrame,
    )
    check(assert_type(read_table(path_str, usecols=["a"]), DataFrame), DataFrame)
    check(assert_type(read_table(path_str, usecols=(0,)), DataFrame), DataFrame)
    check(assert_type(read_table(path_str, usecols=range(1)), DataFrame), DataFrame)
    check(assert_type(read_table(path_str, usecols=_true_if_b), DataFrame), DataFrame)
    check(
        assert_type(
            read_table(
                path_str,
                names=[1, 2],
                usecols=_true_if_greater_than_0,
                header=0,
                index_col=0,
            ),
            DataFrame,
        ),
        DataFrame,
    )
    check(
        assert_type(
            read_table(
                path_str,
                names=(("head", 1), ("tail", 2)),
                usecols=_true_if_first_param_is_head,
                header=0,
                index_col=0,
            ),
            DataFrame,
        ),
        DataFrame,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        pd.read_table(path_str, names="abcd")  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]
        pd.read_table(path_str, usecols="abcd")  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]
        pd.read_table(path_str, keep_date_col=False)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        pd.read_table(path_str, verbose=False)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        pd.read_table(path_str, infer_datetime_format=False)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        pd.read_table(path_str, date_parser=None)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        pd.read_table(path_str, delim_whitespace=False)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_read_table_iterator(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    check(assert_type(DF.to_csv(path_str, sep="\t"), None), type(None))
    tfr = read_table(path_str, iterator=True)
    check(assert_type(tfr, TextFileReader), TextFileReader)
    tfr.close()
    tfr2 = read_table(path_str, chunksize=1)
    check(assert_type(tfr2, TextFileReader), TextFileReader)
    tfr2.close()


def test_types_read_table(tmp_path: Path) -> None:
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]})

    path_str = str(tmp_path / str(uuid.uuid4()))
    df.to_csv(path_str)
    check(
        assert_type(pd.read_table(path_str, sep=",", converters=None), pd.DataFrame),
        pd.DataFrame,
    )


def test_btest_read_fwf(tmp_path: Path) -> None:
    path = tmp_path / str(uuid.uuid4())
    path_str = str(path)
    DF.to_string(path_str, index=False)
    check(assert_type(read_fwf(path_str), DataFrame), DataFrame)
    check(assert_type(read_fwf(path), DataFrame), DataFrame)

    with path.open() as fwf_file:
        check(
            assert_type(read_fwf(fwf_file), DataFrame),
            DataFrame,
        )
    with path.open() as fwf_file:
        sio = io.StringIO(fwf_file.read())
        check(assert_type(read_fwf(sio), DataFrame), DataFrame)
    with path.open("rb") as fwf_file:
        bio = io.BytesIO(fwf_file.read())
        check(assert_type(read_fwf(bio), DataFrame), DataFrame)
    with read_fwf(path_str, iterator=True) as fwf_iterator:
        check(assert_type(fwf_iterator, TextFileReader), TextFileReader)
    with read_fwf(path_str, chunksize=1) as fwf_iterator2:
        check(assert_type(fwf_iterator2, TextFileReader), TextFileReader)


def test_text_file_reader(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    DF.to_string(path_str, index=False)
    tfr = TextFileReader(path_str, engine="python")
    check(assert_type(tfr, TextFileReader), TextFileReader)
    check(assert_type(tfr.read(1), DataFrame), DataFrame)
    check(assert_type(tfr.close(), None), type(None))
    with TextFileReader(path_str, engine="python") as tfr:
        check(assert_type(tfr.read(1), DataFrame), DataFrame)
    with TextFileReader(path_str, engine="python") as tfr:
        check(assert_type(tfr.__next__(), DataFrame), DataFrame)
        df_iter: DataFrame
        for df_iter in tfr:
            check(df_iter, DataFrame)


def test_to_csv_series(tmp_path: Path) -> None:
    s = DF.iloc[:, 0]
    check(assert_type(s.to_csv(), str), str)
    path_str = str(tmp_path / str(uuid.uuid4()))
    check(assert_type(s.to_csv(path_str), None), type(None))


def test_read_excel(tmp_path: Path) -> None:
    path_str = str(tmp_path / f"{uuid.uuid4()}test.xlsx")
    # https://github.com/pandas-dev/pandas-stubs/pull/33
    check(
        assert_type(pd.DataFrame({"A": [1, 2, 3]}).to_excel(path_str), None), type(None)
    )

    with pytest_warns_excel_pandas4():
        check(assert_type(pd.read_excel(path_str), pd.DataFrame), pd.DataFrame)

    with pytest_warns_excel_pandas4():
        check(
            assert_type(pd.read_excel(path_str, sheet_name="Sheet1"), pd.DataFrame),
            pd.DataFrame,
        )

    with pytest_warns_excel_pandas4():
        check(
            assert_type(
                pd.read_excel(path_str, sheet_name=["Sheet1"]), dict[str, pd.DataFrame]
            ),
            dict,
        )

    with pytest_warns_excel_pandas4():
        # GH 98
        check(
            assert_type(pd.read_excel(path_str, sheet_name=0), pd.DataFrame),
            pd.DataFrame,
        )

    with pytest_warns_excel_pandas4():
        check(
            assert_type(
                pd.read_excel(path_str, sheet_name=[0]), dict[int, pd.DataFrame]
            ),
            dict,
        )

    with pytest_warns_excel_pandas4():
        check(
            assert_type(
                pd.read_excel(path_str, sheet_name=[0, "Sheet1"]),
                dict[int | str, pd.DataFrame],
            ),
            dict,
        )

    with pytest_warns_excel_pandas4():
        # GH 641
        check(
            assert_type(
                pd.read_excel(path_str, sheet_name=None), dict[str, pd.DataFrame]
            ),
            dict,
        )

    with pytest_warns_excel_pandas4():
        check(
            assert_type(
                pd.read_excel(path_str, names=("test",), header=0), pd.DataFrame
            ),
            pd.DataFrame,
        )

    with pytest_warns_excel_pandas4():
        check(
            assert_type(pd.read_excel(path_str, names=(1,), header=0), pd.DataFrame),
            pd.DataFrame,
        )

    with pytest_warns_excel_pandas4():
        check(
            assert_type(
                pd.read_excel(path_str, names=(("higher", "lower"),), header=0),
                pd.DataFrame,
            ),
            pd.DataFrame,
        )

    with pytest_warns_excel_pandas4():
        check(
            assert_type(
                pd.read_excel(path_str, names=range(1), header=0), pd.DataFrame
            ),
            pd.DataFrame,
        )

    with pytest_warns_excel_pandas4():
        check(
            assert_type(pd.read_excel(path_str, usecols=None), pd.DataFrame),
            pd.DataFrame,
        )

    with pytest_warns_excel_pandas4():
        check(
            assert_type(pd.read_excel(path_str, usecols=["A"]), pd.DataFrame),
            pd.DataFrame,
        )

    with pytest_warns_excel_pandas4():
        check(
            assert_type(pd.read_excel(path_str, usecols=(0,)), pd.DataFrame),
            pd.DataFrame,
        )

    with pytest_warns_excel_pandas4():
        check(
            assert_type(pd.read_excel(path_str, usecols=range(1)), pd.DataFrame),
            pd.DataFrame,
        )

    with pytest_warns_excel_pandas4():
        check(
            assert_type(pd.read_excel(path_str, usecols=_true_if_b), pd.DataFrame),
            pd.DataFrame,
        )

    with pytest_warns_excel_pandas4():
        check(
            assert_type(
                pd.read_excel(
                    path_str,
                    names=[1, 2],
                    usecols=_true_if_greater_than_0,
                    header=0,
                    index_col=0,
                ),
                pd.DataFrame,
            ),
            pd.DataFrame,
        )

    with pytest_warns_excel_pandas4():
        check(
            assert_type(
                pd.read_excel(
                    path_str,
                    names=(("head", 1), ("tail", 2)),
                    usecols=_true_if_first_param_is_head,
                    header=0,
                    index_col=0,
                ),
                pd.DataFrame,
            ),
            pd.DataFrame,
        )

    with pytest_warns_excel_pandas4():
        check(
            assert_type(pd.read_excel(path_str, usecols="A"), pd.DataFrame),
            pd.DataFrame,
        )

    check(
        assert_type(pd.read_excel(path_str, engine="calamine"), pd.DataFrame),
        pd.DataFrame,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        pd.read_excel(path_str, names="abcd")  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]


def test_read_excel_io_types(tmp_path: Path) -> None:
    # GH 195
    df = pd.DataFrame([[1, 2], [8, 9]], columns=["A", "B"])
    as_str = check(assert_type(str(tmp_path / f"{uuid.uuid4()}test.xlsx"), str), str)
    df.to_excel(as_str)

    with pytest_warns_excel_pandas4():
        check(assert_type(pd.read_excel(as_str), pd.DataFrame), pd.DataFrame)

    with pytest_warns_excel_pandas4():
        as_path = Path(as_str)
        check(assert_type(pd.read_excel(as_path), pd.DataFrame), pd.DataFrame)

    with (
        pytest_warns_excel_pandas4(),
        as_path.open("rb") as as_file,
    ):
        check(assert_type(pd.read_excel(as_file), pd.DataFrame), pd.DataFrame)


def test_read_excel_basic(tmp_path: Path) -> None:
    path_str = str(tmp_path / f"{uuid.uuid4()}test.xlsx")
    check(assert_type(DF.to_excel(path_str), None), type(None))

    with pytest_warns_excel_pandas4():
        check(assert_type(read_excel(path_str), DataFrame), DataFrame)

    with pytest_warns_excel_pandas4():
        check(
            assert_type(read_excel(path_str, sheet_name="Sheet1"), DataFrame), DataFrame
        )

    with pytest_warns_excel_pandas4():
        check(assert_type(read_excel(path_str, sheet_name=0), DataFrame), DataFrame)


def test_read_excel_list(tmp_path: Path) -> None:
    path_str = str(tmp_path / f"{uuid.uuid4()}test.xlsx")
    check(assert_type(DF.to_excel(path_str), None), type(None))

    with pytest_warns_excel_pandas4():
        check(
            assert_type(
                read_excel(path_str, sheet_name=["Sheet1"]), dict[str, DataFrame]
            ),
            dict,
        )

    with pytest_warns_excel_pandas4():
        check(
            assert_type(read_excel(path_str, sheet_name=[0]), dict[int, DataFrame]),
            dict,
        )


def test_read_excel_dtypes(tmp_path: Path) -> None:
    # GH 440
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"], "c": [10.0, 20.0, 30.3]})
    path_str = str(tmp_path / f"{uuid.uuid4()}test.xlsx")
    check(assert_type(df.to_excel(path_str), None), type(None))
    dtypes = {"a": np.int64, "b": str, "c": np.float64}

    with pytest_warns_excel_pandas4():
        check(
            assert_type(read_excel(path_str, dtype=dtypes), pd.DataFrame), pd.DataFrame
        )


def test_excel_reader(tmp_path: Path) -> None:
    path_str = str(tmp_path / f"{uuid.uuid4()}test.xlsx")
    check(assert_type(DF.to_excel(path_str), None), type(None))
    with pd.ExcelFile(path_str, engine="calamine") as ef:
        check(assert_type(ef, pd.ExcelFile), pd.ExcelFile)
        check(assert_type(pd.read_excel(ef), pd.DataFrame), pd.DataFrame)

    with pd.ExcelFile(
        path_or_buffer=path_str, engine="openpyxl", engine_kwargs={"data_only": True}
    ) as ef:
        check(assert_type(ef, pd.ExcelFile), pd.ExcelFile)
        check(assert_type(pd.read_excel(ef), pd.DataFrame), pd.DataFrame)


def test_excel_fspath(tmp_path: Path) -> None:
    """Test ExcelFile.__fspath__ type."""
    path_str = str(tmp_path / f"{uuid.uuid4()}test.xlsx")
    check(assert_type(DF.to_excel(path_str), None), type(None))
    with pd.ExcelFile(
        path_or_buffer=path_str, engine="openpyxl", engine_kwargs={"data_only": True}
    ) as ef:
        check(assert_type(os.fspath(ef), str), str)


def test_excel_writer(tmp_path: Path) -> None:
    path_str = str(tmp_path / f"{uuid.uuid4()}test.xlsx")
    with pd.ExcelWriter(path_str) as ew:
        check(assert_type(ew, pd.ExcelWriter), pd.ExcelWriter)
        DF.to_excel(ew, sheet_name="A")

    with pytest_warns_excel_pandas4():
        check(assert_type(read_excel(path_str, sheet_name="A"), DataFrame), DataFrame)

    with pytest_warns_excel_pandas4():
        ef = pd.ExcelFile(path_str)
        check(assert_type(ef, pd.ExcelFile), pd.ExcelFile)
        check(assert_type(ef.sheet_names, list[str]), list, str)

    check(assert_type(read_excel(ef, sheet_name="A"), DataFrame), DataFrame)
    check(assert_type(read_excel(ef), DataFrame), DataFrame)
    check(
        assert_type(read_excel(ef, sheet_name=ef.sheet_names), dict[str, DataFrame]),
        dict,
    )

    with pytest_warns_bounded(
        Pandas4Warning, "ExcelFile.parse is deprecated", lower="3.1.0", upper="4.0.0"
    ):
        check(assert_type(ef.parse(sheet_name=0), DataFrame), DataFrame)

    with pytest_warns_bounded(
        Pandas4Warning, "ExcelFile.parse is deprecated", lower="3.1.0", upper="4.0.0"
    ):
        check(
            assert_type(ef.parse(sheet_name=[0]), dict[str | int, DataFrame]),
            dict,
        )

    with pytest_warns_bounded(
        Pandas4Warning, "ExcelFile.parse is deprecated", lower="3.1.0", upper="4.0.0"
    ):
        check(
            assert_type(
                ef.parse(sheet_name=ef.sheet_names), dict[str | int, DataFrame]
            ),
            dict,
        )
    check(assert_type(ef.close(), None), type(None))

    if TYPE_CHECKING_INVALID_USAGE:
        DF.to_excel(path_str, "Sheet1")  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[bad-argument-count] # ty: ignore[too-many-positional-arguments]


def test_excel_writer_io() -> None:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer) as writer:
        DF.to_excel(writer, sheet_name="A")

    with pytest_warns_excel_pandas4():
        ef = pd.ExcelFile(buffer)
    check(assert_type(ef, pd.ExcelFile), pd.ExcelFile)
    check(assert_type(read_excel(ef, sheet_name="A"), DataFrame), DataFrame)


def test_excel_writer_engine(tmp_path: Path) -> None:
    path_str = str(tmp_path / f"{uuid.uuid4()}test0.xlsx")
    with pd.ExcelWriter(path_str, engine="auto") as ew:
        check(assert_type(ew, pd.ExcelWriter), pd.ExcelWriter)
        DF.to_excel(ew, sheet_name="A")

    path_str = str(tmp_path / f"{uuid.uuid4()}test1.xlsx")
    with pd.ExcelWriter(path_str, engine="openpyxl") as ew:
        check(
            assert_type(ew, pd.ExcelWriter[OpenXlWorkbook]),
            pd.ExcelWriter[OpenXlWorkbook],
        )
        DF.to_excel(ew, sheet_name="A")
        check(
            assert_type(ew.engine, Literal["openpyxl", "odf", "xlsxwriter"]),
            str,
        )

    path_str = str(tmp_path / f"{uuid.uuid4()}test2.ods")
    with pd.ExcelWriter(path_str, engine="odf") as ew:
        check(
            assert_type(ew, pd.ExcelWriter[OpenDocument]), pd.ExcelWriter[OpenDocument]
        )
        DF.to_excel(ew, sheet_name="A")
        check(
            assert_type(ew.engine, Literal["openpyxl", "odf", "xlsxwriter"]),
            str,
        )

    path_str = str(tmp_path / f"{uuid.uuid4()}test3.xlsx")
    with pd.ExcelWriter(path_str, engine="xlsxwriter") as ew:
        check(
            assert_type(ew, pd.ExcelWriter[XlsxWorkbook]),
            pd.ExcelWriter[XlsxWorkbook],
        )
        DF.to_excel(ew, sheet_name="A")
        check(
            assert_type(ew.engine, Literal["openpyxl", "odf", "xlsxwriter"]),
            str,
        )


def test_excel_writer_append_mode(tmp_path: Path) -> None:
    path_str = str(tmp_path / f"{uuid.uuid4()}test.xlsx")
    with pd.ExcelWriter(path_str, mode="w") as ew:
        DF.to_excel(ew, sheet_name="A")
    with pd.ExcelWriter(path_str, mode="a", engine="openpyxl") as ew:
        DF.to_excel(ew, sheet_name="B")


def test_to_string(tmp_path: Path) -> None:
    check(assert_type(DF.to_string(), str), str)
    path = tmp_path / str(uuid.uuid4())
    path_str = str(path)
    check(assert_type(DF.to_string(path_str), None), type(None))
    check(assert_type(DF.to_string(path), None), type(None))
    with path.open("w") as df_string:
        check(assert_type(DF.to_string(df_string), None), type(None))
    sio = io.StringIO()
    check(assert_type(DF.to_string(sio), None), type(None))
    # GH 1844
    string_formatters = {"a": str}
    check(assert_type(DF.to_string(formatters=string_formatters), str), str)


def test_read_sql(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    con = sqlite3.connect(path_str)
    check(assert_type(DF.to_sql("test", con=con), int | None), int)
    check(assert_type(read_sql("select * from test", con=con), DataFrame), DataFrame)
    con.close()


def test_read_sql_via_sqlalchemy_connection(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    db_uri = "sqlite:///" + path_str
    engine = sqlalchemy.create_engine(db_uri)

    with engine.connect() as conn:
        check(assert_type(DF.to_sql("test", con=conn), int | None), int)
        check(
            assert_type(read_sql("select * from test", con=conn), DataFrame),
            DataFrame,
        )
    engine.dispose()


def test_read_sql_via_sqlalchemy_engine(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    db_uri = "sqlite:///" + path_str
    engine = sqlalchemy.create_engine(db_uri)

    check(assert_type(DF.to_sql("test", con=engine), int | None), int)
    check(
        assert_type(read_sql("select * from test", con=engine), DataFrame),
        DataFrame,
    )
    engine.dispose()


def test_read_sql_via_sqlalchemy_engine_with_params(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    db_uri = "sqlite:///" + path_str
    engine = sqlalchemy.create_engine(db_uri)

    check(assert_type(DF.to_sql("test", con=engine), int | None), int)
    check(
        assert_type(
            read_sql(
                "select * from test where a = :a and b = :b",
                con=engine,
                params={"a": 2, "b": 0.0},
            ),
            DataFrame,
        ),
        DataFrame,
    )
    engine.dispose()


def test_to_sql_dtype_sqlalchemy_type(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    db_uri = "sqlite:///" + path_str
    engine = sqlalchemy.create_engine(db_uri)

    check(
        assert_type(
            DF.to_sql(
                "test",
                con=engine,
                dtype={
                    "a": sqlalchemy.types.VARCHAR(16),
                    "b": sqlalchemy.types.INTEGER,
                },
            ),
            int | None,
        ),
        int,
    )
    # GH 1844
    sql_dtypes = {"a": sqlalchemy.types.INTEGER, "b": sqlalchemy.types.FLOAT}
    check(
        assert_type(
            DF.to_sql("test_typed_map", con=engine, dtype=sql_dtypes), int | None
        ),
        int,
    )
    check(
        assert_type(
            DF.to_sql(
                "test_scalar_instance", con=engine, dtype=sqlalchemy.types.VARCHAR(16)
            ),
            int | None,
        ),
        int,
    )
    check(
        assert_type(
            DF.to_sql("test_scalar_class", con=engine, dtype=sqlalchemy.types.INTEGER),
            int | None,
        ),
        int,
    )
    df_int_cols = DataFrame({0: [1, 2, 3]})
    check(
        assert_type(
            df_int_cols.to_sql(
                "test_non_str_key", con=engine, dtype={0: sqlalchemy.types.INTEGER}
            ),
            int | None,
        ),
        int,
    )
    engine.dispose()


def test_read_sql_generator(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    con = sqlite3.connect(path_str)
    check(assert_type(DF.to_sql("test", con=con), int | None), int)

    check(
        assert_type(
            read_sql("select * from test", con=con, chunksize=1),
            Generator[DataFrame, None, None],
        ),
        Generator,
    )
    con.close()


def test_read_sql_table(tmp_path: Path) -> None:
    # sqlite3 doesn't support read_table, which is required for this function
    # Could only run in pytest if SQLAlchemy was installed
    path_str = str(tmp_path / str(uuid.uuid4()))
    con = sqlite3.connect(path_str)
    check(assert_type(DF.to_sql("test", con=con), int | None), int)
    if TYPE_CHECKING:
        assert_type(read_sql_table("test", con=con), DataFrame)
        assert_type(
            read_sql_table("test", con=con, chunksize=1),
            Generator[DataFrame, None, None],
        )
    con.close()


def test_read_sql_query(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    con = sqlite3.connect(path_str)
    check(assert_type(DF.to_sql("test", con=con), int | None), int)
    check(
        assert_type(
            read_sql_query("select * from test", con=con, index_col="index"),
            DataFrame,
        ),
        DataFrame,
    )
    con.close()


def test_read_sql_query_generator(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    con = sqlite3.connect(path_str)
    check(assert_type(DF.to_sql("test", con=con), int | None), int)

    check(
        assert_type(
            read_sql_query("select * from test", con=con, chunksize=1),
            Generator[DataFrame, None, None],
        ),
        Generator,
    )
    con.close()


def test_read_sql_query_via_sqlalchemy_engine_with_params(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    db_uri = "sqlite:///" + path_str
    engine = sqlalchemy.create_engine(db_uri)

    check(assert_type(DF.to_sql("test", con=engine), int | None), int)
    check(
        assert_type(
            read_sql_query(
                "select * from test where a = :a and b = :b",
                con=engine,
                params={"a": 2, "b": 0.0},
            ),
            DataFrame,
        ),
        DataFrame,
    )
    engine.dispose()


def test_read_sql_query_via_sqlalchemy_engine_with_tuple_valued_params(
    tmp_path: Path,
) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    db_uri = "sqlite:///" + path_str
    engine = sqlalchemy.create_engine(db_uri)

    check(assert_type(DF.to_sql("test", con=engine), int | None), int)
    statement = sqlalchemy.text("select * from test where a in :a").bindparams(
        sqlalchemy.bindparam("a", expanding=True)
    )
    with engine.connect() as conn:
        check(
            assert_type(
                read_sql_query(statement, con=conn, params={"a": (1, 2)}), DataFrame
            ),
            DataFrame,
        )
    if TYPE_CHECKING:
        # %s paramstyle needs psycopg2 or MySQLdb, so this is checked but not run
        assert_type(
            read_sql_query(
                "select * from test where a in %s", con=engine, params=((1, 2),)
            ),
            DataFrame,
        )
    engine.dispose()


def test_read_sql_query_with_mixed_params(tmp_path: Path) -> None:
    # GH 1890
    path_str = str(tmp_path / str(uuid.uuid4()))
    db_uri = "sqlite:///" + path_str
    engine = sqlalchemy.create_engine(db_uri)

    check(assert_type(DF.to_sql("test", con=engine), int | None), int)
    statement = sqlalchemy.text(
        "select * from test where b = :b and a in :a"
    ).bindparams(sqlalchemy.bindparam("a", expanding=True))
    with engine.connect() as conn:
        check(
            assert_type(
                read_sql_query(statement, con=conn, params={"b": 0.0, "a": (1, 2)}),
                DataFrame,
            ),
            DataFrame,
        )
    if TYPE_CHECKING:
        # %s paramstyle needs psycopg2 or MySQLdb, so this is checked but not run
        assert_type(
            read_sql_query(
                "select * from test where b = %s and a in %s",
                con=engine,
                params=[0.0, (1, 2)],
            ),
            DataFrame,
        )
    engine.dispose()


def test_read_sql_with_mixed_params(tmp_path: Path) -> None:
    # GH 1890
    path_str = str(tmp_path / str(uuid.uuid4()))
    db_uri = "sqlite:///" + path_str
    engine = sqlalchemy.create_engine(db_uri)

    check(assert_type(DF.to_sql("test", con=engine), int | None), int)
    statement = sqlalchemy.text(
        "select * from test where b = :b and a in :a"
    ).bindparams(sqlalchemy.bindparam("a", expanding=True))
    with engine.connect() as conn:
        check(
            assert_type(
                read_sql(statement, con=conn, params={"b": 0.0, "a": (1, 2)}),
                DataFrame,
            ),
            DataFrame,
        )
    engine.dispose()


def test_read_sql_query_with_list_params(tmp_path: Path) -> None:
    # GH 1890
    path_str = str(tmp_path / str(uuid.uuid4()))
    con = sqlite3.connect(path_str)
    frame = DataFrame({"a": ["x", "y"], "b": [1, 2]})
    check(assert_type(frame.to_sql("test", con=con), int | None), int)
    names = ["x"]
    check(
        assert_type(
            read_sql_query("select * from test where a = ?", con=con, params=names),
            DataFrame,
        ),
        DataFrame,
    )
    check(
        assert_type(
            read_sql_query("select * from test where a is ?", con=con, params=[None]),
            DataFrame,
        ),
        DataFrame,
    )
    con.close()


def test_read_sql_params_invalid_usage(tmp_path: Path) -> None:
    # GH 1890
    path_str = str(tmp_path / str(uuid.uuid4()))
    con = sqlite3.connect(path_str)
    check(assert_type(DF.to_sql("test", con=con), int | None), int)
    if TYPE_CHECKING_INVALID_USAGE:
        values = {1, 2}
        set_valued = {"a": {1, 2}}
        nested = {"a": [[1, 2]]}
        read_sql_query("select * from test where a in ?", con=con, params=values)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]
        read_sql_query("select * from test where a in :a", con=con, params=set_valued)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]
        read_sql_query("select * from test where a in :a", con=con, params=nested)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]
        read_sql_query("select * from test where a = ?", con=con, params=[{1, 2}])  # type: ignore[list-item] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]
    con.close()


def test_read_html(tmp_path: Path) -> None:
    check(assert_type(DF.to_html(), str), str)
    # GH 1844
    html_formatters = {"a": str}
    check(assert_type(DF.to_html(formatters=html_formatters), str), str)
    path_str = str(tmp_path / str(uuid.uuid4()))
    check(assert_type(DF.to_html(path_str), None), type(None))
    check(assert_type(read_html(path_str), list[DataFrame]), list)
    warns_flavor = partial(
        pytest_warns_bounded,
        Pandas4Warning,
        match="The 'flavor' keyword in read_html is deprecated",
        lower="3.2.0",
        upper="4.0.0",
    )
    with warns_flavor():
        check(assert_type(read_html(path_str, flavor=None), list[DataFrame]), list)
    with warns_flavor():
        check(assert_type(read_html(path_str, flavor="bs4"), list[DataFrame]), list)
    with warns_flavor():
        check(assert_type(read_html(path_str, flavor=["bs4"]), list[DataFrame]), list)
    with warns_flavor():
        check(
            assert_type(read_html(path_str, flavor=["bs4", "lxml"]), list[DataFrame]),
            list,
        )


def test_csv_quoting(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    check(assert_type(DF.to_csv(path_str, quoting=csv.QUOTE_ALL), None), type(None))
    check(assert_type(DF.to_csv(path_str, quoting=csv.QUOTE_NONE), None), type(None))
    check(
        assert_type(DF.to_csv(path_str, quoting=csv.QUOTE_NONNUMERIC), None), type(None)
    )
    check(assert_type(DF.to_csv(path_str, quoting=csv.QUOTE_MINIMAL), None), type(None))
    check(assert_type(DF.to_csv(path_str, quoting=None), None), type(None))
    check(assert_type(DF.to_csv(quoting=None), str), str)
    check(assert_type(DF["a"].to_csv(quoting=None), str), str)


def test_sqlalchemy_selectable(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    db_uri = "sqlite:///" + path_str
    engine = sqlalchemy.create_engine(db_uri)

    if TYPE_CHECKING:
        # Just type checking since underlying dB does not exist
        class Base(metaclass=sqlalchemy.orm.decl_api.DeclarativeMeta):
            __abstract__ = True

        class Temp(Base):
            __tablename__ = "part"
            quantity = sqlalchemy.Column(sqlalchemy.Integer)

        check(
            assert_type(
                pd.read_sql(sqlalchemy.select(Temp.quantity), engine), DataFrame
            ),
            DataFrame,
        )


def test_sqlalchemy_text(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    db_uri = "sqlite:///" + path_str
    engine = sqlalchemy.create_engine(db_uri)
    sql_select = sqlalchemy.text("select * from test")
    with engine.connect() as conn:
        check(assert_type(DF.to_sql("test", con=conn), int | None), int)
        check(assert_type(read_sql(sql_select, con=conn), DataFrame), DataFrame)
    engine.dispose()


def test_read_sql_dtype(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    conn = sqlite3.connect(path_str)
    df = pd.DataFrame(
        data=[[0, "10/11/12"], [1, "12/11/10"]],
        columns=["int_column", "date_column"],
    )
    check(assert_type(df.to_sql("test_data", con=conn), int | None), int)
    check(
        assert_type(
            pd.read_sql(
                "SELECT int_column, date_column FROM test_data", con=conn, dtype=None
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.read_sql(
                "SELECT int_column, date_column FROM test_data",
                con=conn,
                dtype={"int_column": int},
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(assert_type(DF.to_sql("test", con=conn), int | None), int)

    check(
        assert_type(read_sql("select * from test", con=conn, dtype=int), pd.DataFrame),
        pd.DataFrame,
    )
    conn.close()


def test_read_sql_dtype_backend(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    conn2 = sqlite3.connect(path_str)
    check(assert_type(DF.to_sql("test", con=conn2), int | None), int)
    check(
        assert_type(
            read_sql("select * from test", con=conn2, dtype_backend="pyarrow"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            read_sql("select * from test", con=conn2, dtype_backend="numpy_nullable"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    with pytest_warns_bounded(
        Pandas4Warning,
        match="all arguments of read_sql except for the arguments 'sql' and 'con'",
        lower="3.2.0",
        upper="4.0.0",
    ):
        check(
            assert_type(
                read_sql(
                    "select * from test",
                    conn2,
                    None,
                    True,
                    None,
                    None,
                    None,
                    None,
                    "numpy_nullable",
                    int,
                ),
                pd.DataFrame,
            ),
            pd.DataFrame,
        )
    conn2.close()


def test_all_read_without_lxml_dtype_backend(tmp_path: Path) -> None:
    path_str = str(tmp_path / f"{uuid.uuid4()}test0.csv")
    check(assert_type(DF.to_csv(path_str), None), type(None))
    s1 = read_csv(path_str, iterator=True, dtype_backend="pyarrow")
    check(assert_type(s1, TextFileReader), TextFileReader)
    s1.close()

    DF.to_string(path_str, index=False)
    check(
        assert_type(read_fwf(path_str, dtype_backend="pyarrow"), DataFrame), DataFrame
    )

    check(assert_type(DF.to_json(path_str), None), type(None))
    check(
        assert_type(read_json(path_str, dtype_backend="pyarrow"), DataFrame), DataFrame
    )
    check(
        assert_type(read_json(path_str, dtype={"MatchID": str}), DataFrame), DataFrame
    )
    # GH 1844
    json_dtypes = {"MatchID": str}
    check(assert_type(read_json(path_str, dtype=json_dtypes), DataFrame), DataFrame)

    path_str = str(tmp_path / str(uuid.uuid4()))
    con = sqlite3.connect(path_str)
    check(assert_type(DF.to_sql("test", con=con), int | None), int)
    check(
        assert_type(
            read_sql_query(
                "select * from test",
                con=con,
                index_col="index",
                dtype_backend="pyarrow",
            ),
            DataFrame,
        ),
        DataFrame,
    )
    con.close()

    if not WINDOWS:
        check(assert_type(DF.to_orc(path_str), None), type(None))
        check(
            assert_type(read_orc(path_str, dtype_backend="numpy_nullable"), DataFrame),
            DataFrame,
        )
    check(assert_type(DF.to_feather(path_str), None), type(None))
    check(
        assert_type(read_feather(path_str, dtype_backend="pyarrow"), DataFrame),
        DataFrame,
    )

    path_str = str(tmp_path / f"{uuid.uuid4()}test.xlsx")
    as_str: str = path_str
    DF.to_excel(path_str)

    with pytest_warns_excel_pandas4():
        check(
            assert_type(pd.read_excel(as_str, dtype_backend="pyarrow"), pd.DataFrame),
            pd.DataFrame,
        )

    try:
        DF.to_clipboard()
    except errors.PyperclipException:
        pytest.skip("clipboard not available for testing")
    check(
        assert_type(
            read_clipboard(iterator=True, dtype_backend="pyarrow"), TextFileReader
        ),
        TextFileReader,
    )
    check(assert_type(read_clipboard(r"\s+", "pyarrow"), DataFrame), DataFrame)
    check(
        assert_type(read_clipboard(r"\s+", "pyarrow", iterator=True), TextFileReader),
        TextFileReader,
    )
    check(
        assert_type(read_clipboard(r"\s+", "pyarrow", chunksize=1), TextFileReader),
        TextFileReader,
    )

    if TYPE_CHECKING:
        # sqlite3 doesn't support read_table, which is required for this function
        # Could only run in pytest if SQLAlchemy was installed
        path_str = str(tmp_path / str(uuid.uuid4()))
        co1 = sqlite3.connect(path_str)
        assert_type(DF.to_sql("test", con=co1), int | None)
        assert_type(
            read_sql_table("test", con=co1, dtype_backend="numpy_nullable"),
            DataFrame,
        )
        co1.close()


def test_read_with_lxml_dtype_backend(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    check(assert_type(DF.to_html(path_str), None), type(None))
    check(
        assert_type(
            read_html(path_str, dtype_backend="numpy_nullable"), list[DataFrame]
        ),
        list,
    )

    check(assert_type(DF.to_xml(path_str), None), type(None))
    check(
        assert_type(read_xml(path_str, dtype_backend="pyarrow"), DataFrame), DataFrame
    )


def test_read_sql_dict_str_value_dtype(tmp_path: Path) -> None:
    # GH 676
    path_str = str(tmp_path / str(uuid.uuid4()))
    con = sqlite3.connect(path_str)
    check(assert_type(DF.to_sql("test", con), int | None), int)
    check(
        assert_type(
            read_sql_query(
                "select * from test", con=con, index_col="index", dtype={"a": "int"}
            ),
            DataFrame,
        ),
        DataFrame,
    )
    con.close()


def test_added_date_format(tmp_path: Path) -> None:
    path_str = str(tmp_path / str(uuid.uuid4()))
    df_dates = pd.DataFrame(data={"col1": ["2023-03-15", "2023-04-20"]})
    df_dates.to_csv(path_str)

    check(
        assert_type(
            pd.read_table(
                path_str, sep=",", parse_dates=["col1"], date_format="%Y-%m-%d"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.read_table(
                path_str,
                sep=",",
                parse_dates=["col1"],
                date_format={"col1": "%Y-%m-%d"},
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.read_table(
                path_str, sep=",", parse_dates=["col1"], date_format={0: "%Y-%m-%d"}
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    check(
        assert_type(pd.read_fwf(path_str, date_format="%Y-%m-%d"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.read_fwf(path_str, date_format={"col1": "%Y-%m-%d"}), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(pd.read_fwf(path_str, date_format={0: "%Y-%m-%d"}), pd.DataFrame),
        pd.DataFrame,
    )
    path_str = str(tmp_path / f"{uuid.uuid4()}test.xlsx")
    check(
        assert_type(
            pd.DataFrame(data={"col1": ["2023-03-15", "2023-04-20"]}).to_excel(
                path_str
            ),
            None,
        ),
        type(None),
    )

    with pytest_warns_excel_pandas4():
        check(
            assert_type(
                pd.read_excel(
                    path_str, parse_dates=["col1"], date_format={0: "%Y-%m-%d"}
                ),
                pd.DataFrame,
            ),
            pd.DataFrame,
        )

    with pytest_warns_excel_pandas4():
        check(
            assert_type(
                pd.read_excel(
                    path_str, parse_dates=["col1"], date_format={"col1": "%Y-%m-%d"}
                ),
                pd.DataFrame,
            ),
            pd.DataFrame,
        )

    with pytest_warns_excel_pandas4():
        check(
            assert_type(
                pd.read_excel(path_str, parse_dates=["col1"], date_format="%Y-%m-%d"),
                pd.DataFrame,
            ),
            pd.DataFrame,
        )


def test_read_excel_index_col(tmp_path: Path) -> None:
    path_str = str(tmp_path / f"{uuid.uuid4()}test.xlsx")
    pd.DataFrame(data={"foo": [1, 3], "bar": [2, 4]}).to_excel(path_str)

    with pytest_warns_excel_pandas4():
        check(
            assert_type(pd.read_excel(path_str, index_col="bar"), pd.DataFrame),
            pd.DataFrame,
        )


def test_read_json_engine() -> None:
    """Test the engine argument for `pd.read_json` introduced with pandas 2.0."""
    data = """{"index": {"0": 0, "1": 1},
       "a": {"0": 1, "1": null},
       "b": {"0": 2.5, "1": 4.5},
       "c": {"0": true, "1": false},
       "d": {"0": "a", "1": "b"},
       "e": {"0": 1577.2, "1": 1577.1}}"""
    check(
        assert_type(pd.read_json(io.StringIO(data), engine="ujson"), pd.DataFrame),
        pd.DataFrame,
    )

    data_lines = b"""{"col 1":"a","col 2":"b"}
    {"col 1":"c","col 2":"d"}"""
    dd = io.BytesIO(data_lines)
    check(
        assert_type(
            pd.read_json(dd, lines=True, engine="pyarrow"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        pd.read_json(dd, lines=False, engine="pyarrow")  # type: ignore[call-overload] # pyright: ignore[reportArgumentType, reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        pd.read_json(io.StringIO(data), engine="pyarrow")  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]
        pd.read_json(io.StringIO(data), lines=True, engine="pyarrow")  # type: ignore[call-overload] # pyright: ignore[reportArgumentType, reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_converters_partial(tmp_path: Path) -> None:
    df = pd.DataFrame({"field_1": ["2020-01-01", "not a date"]})
    partial_func = partial(pd.to_datetime, errors="coerce")

    path_str = str(tmp_path / f"{uuid.uuid4()}test.xlsx")
    check(assert_type(df.to_excel(path_str, index=False), None), type(None))

    with pytest_warns_excel_pandas4():
        result = pd.read_excel(path_str, converters={"field_1": partial_func})
        check(assert_type(result, pd.DataFrame), pd.DataFrame)


@pytest.mark.filterwarnings("ignore::ResourceWarning")
# Python 3.15 resolves pyiceberg 0.10.0 (newer releases cap requires-python at <4),
# which calls deprecated pyparsing and pydantic APIs. Remove once 3.15 gets >=0.11.
@pytest.mark.filterwarnings("ignore::DeprecationWarning:pyiceberg")
@pytest.mark.filterwarnings("ignore:Delete operation:UserWarning")
def test_iceberg(tmp_path: Path) -> None:
    """Test read_iceberg and DataFrame.to_iceberg GH1654."""

    from pyiceberg.catalog.sql import SqlCatalog

    warehouse_path = tmp_path / "warehouse"
    warehouse_path.mkdir()
    warehouse = warehouse_path.as_posix()
    catalog_properties = {
        "uri": f"sqlite:///{warehouse}/catalog.db",
        "warehouse": f"file://{warehouse}",
    }
    with SqlCatalog("test_catalog", **catalog_properties) as catalog:
        catalog.create_namespace("default")

        table_identifier = "default.test_table"

        check(
            assert_type(
                DF.to_iceberg(
                    table_identifier,
                    catalog_name="test_catalog",
                    catalog_properties=catalog_properties,
                ),
                None,
            ),
            type(None),
        )
        check(
            assert_type(
                read_iceberg(
                    table_identifier,
                    catalog_name="test_catalog",
                    catalog_properties=catalog_properties,
                ),
                DataFrame,
            ),
            DataFrame,
        )

        # Test append
        check(
            assert_type(
                DF.to_iceberg(
                    table_identifier,
                    catalog_name="test_catalog",
                    catalog_properties=catalog_properties,
                    append=True,
                ),
                None,
            ),
            type(None),
        )

        # Test read_iceberg with columns
        check(
            assert_type(
                read_iceberg(
                    table_identifier,
                    catalog_name="test_catalog",
                    catalog_properties=catalog_properties,
                    columns=["a"],
                ),
                DataFrame,
            ),
            DataFrame,
        )

        # Test read_iceberg with limit
        check(
            assert_type(
                read_iceberg(
                    table_identifier,
                    catalog_name="test_catalog",
                    catalog_properties=catalog_properties,
                    limit=2,
                ),
                DataFrame,
            ),
            DataFrame,
        )

        # Test read_iceberg with row_filter
        check(
            assert_type(
                read_iceberg(
                    table_identifier,
                    catalog_name="test_catalog",
                    catalog_properties=catalog_properties,
                    row_filter="a > 1",
                ),
                DataFrame,
            ),
            DataFrame,
        )

        # Test to_iceberg with snapshot_properties and location
        check(
            assert_type(
                DF.to_iceberg(
                    "default.test_table2",
                    catalog_name="test_catalog",
                    catalog_properties=catalog_properties,
                    location=f"file://{warehouse}/custom",
                    snapshot_properties={"test_key": "test_val"},
                ),
                None,
            ),
            type(None),
        )

    # Force GC to flush unclosed sqlite3 connections from pyiceberg internals
    import gc

    gc.collect()
