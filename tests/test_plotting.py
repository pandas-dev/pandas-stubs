import io
import itertools
from typing import (
    TYPE_CHECKING,
    Any,
    TypeAlias,
    assert_type,
)

from matplotlib.axes import Axes
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from matplotlib.table import Table
import numpy as np
import pandas as pd
from pandas import Series
import pytest

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
)
from tests._typing import (
    np_1darray_object,
    np_2darray_object,
    np_ndarray_object,
)

from pandas.plotting import (
    deregister_matplotlib_converters,
    register_matplotlib_converters,
)

if TYPE_CHECKING:
    from pandas.plotting._core import BoxPlotT
else:
    BoxPlotT: TypeAlias = tuple


@pytest.fixture(autouse=True)
def autouse_mpl_cleanup(mpl_cleanup: None) -> None:
    pass


@pytest.fixture
def close_figures() -> None:
    plt.close("all")


IRIS = """SepalLength,SepalWidth,PetalLength,PetalWidth,Name
5.1,3.5,1.4,0.2,Iris-setosa
4.9,3.0,1.4,0.2,Iris-setosa
4.7,3.2,1.3,0.2,Iris-setosa
4.6,3.1,1.5,0.2,Iris-setosa
5.0,3.6,1.4,0.2,Iris-setosa
5.4,3.9,1.7,0.4,Iris-setosa
4.6,3.4,1.4,0.3,Iris-setosa
5.0,3.4,1.5,0.2,Iris-setosa
4.4,2.9,1.4,0.2,Iris-setosa
4.9,3.1,1.5,0.1,Iris-setosa
5.4,3.7,1.5,0.2,Iris-setosa
4.8,3.4,1.6,0.2,Iris-setosa
4.8,3.0,1.4,0.1,Iris-setosa
4.3,3.0,1.1,0.1,Iris-setosa
5.8,4.0,1.2,0.2,Iris-setosa
5.7,4.4,1.5,0.4,Iris-setosa
5.4,3.9,1.3,0.4,Iris-setosa
5.1,3.5,1.4,0.3,Iris-setosa
5.7,3.8,1.7,0.3,Iris-setosa
5.1,3.8,1.5,0.3,Iris-setosa
5.4,3.4,1.7,0.2,Iris-setosa
5.1,3.7,1.5,0.4,Iris-setosa
4.6,3.6,1.0,0.2,Iris-setosa
5.1,3.3,1.7,0.5,Iris-setosa
4.8,3.4,1.9,0.2,Iris-setosa
5.0,3.0,1.6,0.2,Iris-setosa
5.0,3.4,1.6,0.4,Iris-setosa
5.2,3.5,1.5,0.2,Iris-setosa
5.2,3.4,1.4,0.2,Iris-setosa
4.7,3.2,1.6,0.2,Iris-setosa
4.8,3.1,1.6,0.2,Iris-setosa
5.4,3.4,1.5,0.4,Iris-setosa
5.2,4.1,1.5,0.1,Iris-setosa
5.5,4.2,1.4,0.2,Iris-setosa
4.9,3.1,1.5,0.1,Iris-setosa
5.0,3.2,1.2,0.2,Iris-setosa
5.5,3.5,1.3,0.2,Iris-setosa
4.9,3.1,1.5,0.1,Iris-setosa
4.4,3.0,1.3,0.2,Iris-setosa
5.1,3.4,1.5,0.2,Iris-setosa
5.0,3.5,1.3,0.3,Iris-setosa
4.5,2.3,1.3,0.3,Iris-setosa
4.4,3.2,1.3,0.2,Iris-setosa
5.0,3.5,1.6,0.6,Iris-setosa
5.1,3.8,1.9,0.4,Iris-setosa
4.8,3.0,1.4,0.3,Iris-setosa
5.1,3.8,1.6,0.2,Iris-setosa
4.6,3.2,1.4,0.2,Iris-setosa
5.3,3.7,1.5,0.2,Iris-setosa
5.0,3.3,1.4,0.2,Iris-setosa
7.0,3.2,4.7,1.4,Iris-versicolor
6.4,3.2,4.5,1.5,Iris-versicolor
6.9,3.1,4.9,1.5,Iris-versicolor
5.5,2.3,4.0,1.3,Iris-versicolor
6.5,2.8,4.6,1.5,Iris-versicolor
5.7,2.8,4.5,1.3,Iris-versicolor
6.3,3.3,4.7,1.6,Iris-versicolor
4.9,2.4,3.3,1.0,Iris-versicolor
6.6,2.9,4.6,1.3,Iris-versicolor
5.2,2.7,3.9,1.4,Iris-versicolor
5.0,2.0,3.5,1.0,Iris-versicolor
5.9,3.0,4.2,1.5,Iris-versicolor
6.0,2.2,4.0,1.0,Iris-versicolor
6.1,2.9,4.7,1.4,Iris-versicolor
5.6,2.9,3.6,1.3,Iris-versicolor
6.7,3.1,4.4,1.4,Iris-versicolor
5.6,3.0,4.5,1.5,Iris-versicolor
5.8,2.7,4.1,1.0,Iris-versicolor
6.2,2.2,4.5,1.5,Iris-versicolor
5.6,2.5,3.9,1.1,Iris-versicolor
5.9,3.2,4.8,1.8,Iris-versicolor
6.1,2.8,4.0,1.3,Iris-versicolor
6.3,2.5,4.9,1.5,Iris-versicolor
6.1,2.8,4.7,1.2,Iris-versicolor
6.4,2.9,4.3,1.3,Iris-versicolor
6.6,3.0,4.4,1.4,Iris-versicolor
6.8,2.8,4.8,1.4,Iris-versicolor
6.7,3.0,5.0,1.7,Iris-versicolor
6.0,2.9,4.5,1.5,Iris-versicolor
5.7,2.6,3.5,1.0,Iris-versicolor
5.5,2.4,3.8,1.1,Iris-versicolor
5.5,2.4,3.7,1.0,Iris-versicolor
5.8,2.7,3.9,1.2,Iris-versicolor
6.0,2.7,5.1,1.6,Iris-versicolor
5.4,3.0,4.5,1.5,Iris-versicolor
6.0,3.4,4.5,1.6,Iris-versicolor
6.7,3.1,4.7,1.5,Iris-versicolor
6.3,2.3,4.4,1.3,Iris-versicolor
5.6,3.0,4.1,1.3,Iris-versicolor
5.5,2.5,4.0,1.3,Iris-versicolor
5.5,2.6,4.4,1.2,Iris-versicolor
6.1,3.0,4.6,1.4,Iris-versicolor
5.8,2.6,4.0,1.2,Iris-versicolor
5.0,2.3,3.3,1.0,Iris-versicolor
5.6,2.7,4.2,1.3,Iris-versicolor
5.7,3.0,4.2,1.2,Iris-versicolor
5.7,2.9,4.2,1.3,Iris-versicolor
6.2,2.9,4.3,1.3,Iris-versicolor
5.1,2.5,3.0,1.1,Iris-versicolor
5.7,2.8,4.1,1.3,Iris-versicolor
6.3,3.3,6.0,2.5,Iris-virginica
5.8,2.7,5.1,1.9,Iris-virginica
7.1,3.0,5.9,2.1,Iris-virginica
6.3,2.9,5.6,1.8,Iris-virginica
6.5,3.0,5.8,2.2,Iris-virginica
7.6,3.0,6.6,2.1,Iris-virginica
4.9,2.5,4.5,1.7,Iris-virginica
7.3,2.9,6.3,1.8,Iris-virginica
6.7,2.5,5.8,1.8,Iris-virginica
7.2,3.6,6.1,2.5,Iris-virginica
6.5,3.2,5.1,2.0,Iris-virginica
6.4,2.7,5.3,1.9,Iris-virginica
6.8,3.0,5.5,2.1,Iris-virginica
5.7,2.5,5.0,2.0,Iris-virginica
5.8,2.8,5.1,2.4,Iris-virginica
6.4,3.2,5.3,2.3,Iris-virginica
6.5,3.0,5.5,1.8,Iris-virginica
7.7,3.8,6.7,2.2,Iris-virginica
7.7,2.6,6.9,2.3,Iris-virginica
6.0,2.2,5.0,1.5,Iris-virginica
6.9,3.2,5.7,2.3,Iris-virginica
5.6,2.8,4.9,2.0,Iris-virginica
7.7,2.8,6.7,2.0,Iris-virginica
6.3,2.7,4.9,1.8,Iris-virginica
6.7,3.3,5.7,2.1,Iris-virginica
7.2,3.2,6.0,1.8,Iris-virginica
6.2,2.8,4.8,1.8,Iris-virginica
6.1,3.0,4.9,1.8,Iris-virginica
6.4,2.8,5.6,2.1,Iris-virginica
7.2,3.0,5.8,1.6,Iris-virginica
7.4,2.8,6.1,1.9,Iris-virginica
7.9,3.8,6.4,2.0,Iris-virginica
6.4,2.8,5.6,2.2,Iris-virginica
6.3,2.8,5.1,1.5,Iris-virginica
6.1,2.6,5.6,1.4,Iris-virginica
7.7,3.0,6.1,2.3,Iris-virginica
6.3,3.4,5.6,2.4,Iris-virginica
6.4,3.1,5.5,1.8,Iris-virginica
6.0,3.0,4.8,1.8,Iris-virginica
6.9,3.1,5.4,2.1,Iris-virginica
6.7,3.1,5.6,2.4,Iris-virginica
6.9,3.1,5.1,2.3,Iris-virginica
5.8,2.7,5.1,1.9,Iris-virginica
6.8,3.2,5.9,2.3,Iris-virginica
6.7,3.3,5.7,2.5,Iris-virginica
6.7,3.0,5.2,2.3,Iris-virginica
6.3,2.5,5.0,1.9,Iris-virginica
6.5,3.0,5.2,2.0,Iris-virginica
6.2,3.4,5.4,2.3,Iris-virginica
5.9,3.0,5.1,1.8,Iris-virginica"""

IRIS_DF = pd.read_csv(io.StringIO(IRIS))


def test_andrews_curves(close_figures: None) -> None:
    check(assert_type(pd.plotting.andrews_curves(IRIS_DF, "Name"), Axes), Axes)


def test_autocorrelation_plot(close_figures: None) -> None:
    spacing = np.linspace(-9 * np.pi, 9 * np.pi, num=1000)
    s = pd.Series(0.7 * np.random.rand(1000) + 0.3 * np.sin(spacing))
    check(assert_type(pd.plotting.autocorrelation_plot(s), Axes), Axes)


def test_bootstrap_plot(close_figures: None) -> None:
    s = pd.Series(np.random.uniform(size=100))
    check(assert_type(pd.plotting.bootstrap_plot(s), Figure), Figure)


def test_hist(close_figures: None) -> None:
    df = pd.DataFrame({"Col1": [1, 2], "Col4": [2, 1]})
    check(assert_type(df.hist(), np_2darray_object), np_2darray_object)
    check(assert_type(df.hist(by="Col4"), Axes | np_ndarray_object), np_1darray_object)
    _, ax = plt.subplots()
    check(assert_type(df[["Col1"]].hist(ax=ax), np_1darray_object), np_1darray_object)
    _, axs = plt.subplots(1, 2, squeeze=False)
    check(assert_type(df.hist(ax=axs), np_ndarray_object), np_2darray_object)
    check(
        assert_type(df.hist(ax=axs.reshape(1, 2)), np_2darray_object),
        np_2darray_object,
    )


def test_series_hist(close_figures: None) -> None:
    s = pd.Series([1, 2])
    check(assert_type(s.hist(), Axes), Axes)
    check(
        assert_type(s.hist(by=["x", "y"]), Axes | np_ndarray_object),
        np_ndarray_object,
    )


def test_boxplot(close_figures: None) -> None:
    np.random.seed(1234)
    df = pd.DataFrame(np.random.randn(10, 4), columns=["Col1", "Col2", "Col3", "Col4"])

    # Basic usage
    check(assert_type(pd.plotting.boxplot(df, column=["Col1"]), Axes), Axes)
    check(assert_type(df.boxplot(column=["Col1"]), Axes), Axes)

    # Default return_type (axes)
    check(
        assert_type(pd.plotting.boxplot(df, column=["Col1"], return_type="axes"), Axes),
        Axes,
    )
    check(
        assert_type(df.boxplot(column=["Col1"], return_type="axes"), Axes),
        Axes,
    )

    # Return type: dict
    check(
        assert_type(
            pd.plotting.boxplot(df, column=["Col1"], return_type="dict"),
            dict[str, Axes],
        ),
        dict,
    )
    check(
        assert_type(
            df.boxplot(column=["Col1"], return_type="dict"),
            dict[str, Axes],
        ),
        dict,
    )

    # Return type: both
    check(
        assert_type(
            pd.plotting.boxplot(df, column=["Col1"], return_type="both"), BoxPlotT
        ),
        tuple,
    )
    check(
        assert_type(df.boxplot(column=["Col1"], return_type="both"), BoxPlotT),
        tuple,
    )

    # Basic by= usage
    check(
        assert_type(pd.plotting.boxplot(df, column="Col1", by="Col4"), Axes),
        Axes,
    )
    check(
        assert_type(
            pd.plotting.boxplot(df, column=["Col1", "Col2"], by="Col4"),
            Axes | np_ndarray_object,
        ),
        np_ndarray_object,
    )
    check(
        assert_type(df.boxplot(column="Col1", by="Col4"), Axes),
        Axes,
    )
    check(
        assert_type(df.boxplot(by="Col4"), Axes | np_ndarray_object), np_ndarray_object
    )

    # Return type: axes with by=
    check(
        assert_type(
            pd.plotting.boxplot(df, column=["Col1"], return_type="axes", by="Col4"),
            Series,
        ),
        Series,
    )
    check(
        assert_type(
            df.boxplot(column=["Col1"], return_type="axes", by="Col4"),
            Series,
        ),
        Series,
    )

    # Return type: dict with by=
    check(
        assert_type(
            pd.plotting.boxplot(df, column=["Col1"], return_type="dict", by="Col4"),
            Series,
        ),
        Series,
    )
    check(
        assert_type(
            df.boxplot(column=["Col1"], return_type="dict", by="Col4"),
            Series,
        ),
        Series,
    )

    # Return type: both with by=
    check(
        assert_type(
            pd.plotting.boxplot(df, column=["Col1"], return_type="both", by="Col4"),
            Series,
        ),
        Series,
    )
    check(
        assert_type(df.boxplot(column=["Col1"], return_type="both", by="Col4"), Series),
        Series,
    )


def test_reg_dereg(close_figures: None) -> None:
    # TODO: zubanls/zuban#693
    check(
        assert_type(
            register_matplotlib_converters(),  # zuban: ignore[func-returns-value]
            None,
        ),
        type(None),
    )
    check(
        assert_type(
            deregister_matplotlib_converters(),  # zuban: ignore[func-returns-value]
            None,
        ),
        type(None),
    )


def test_lag_plot(close_figures: None) -> None:
    np.random.seed(5)
    x = np.cumsum(np.random.normal(loc=1, scale=5, size=50))
    s = pd.Series(x)
    check(assert_type(pd.plotting.lag_plot(s, lag=1), Axes), Axes)


def test_plot_parallel_coordinates(close_figures: None) -> None:
    check(
        assert_type(
            pd.plotting.parallel_coordinates(
                IRIS_DF, "Name", color=("#556270", "#4ECDC4", "#C7F464")
            ),
            Axes,
        ),
        Axes,
    )


def test_plot_params(close_figures: None) -> None:
    check(assert_type(pd.plotting.plot_params, dict[str, Any]), dict)


def test_radviz(close_figures: None) -> None:
    df = pd.DataFrame(
        {
            "SepalLength": [6.5, 7.7, 5.1, 5.8, 7.6, 5.0, 5.4, 4.6, 6.7, 4.6],
            "SepalWidth": [3.0, 3.8, 3.8, 2.7, 3.0, 2.3, 3.0, 3.2, 3.3, 3.6],
            "PetalLength": [5.5, 6.7, 1.9, 5.1, 6.6, 3.3, 4.5, 1.4, 5.7, 1.0],
            "PetalWidth": [1.8, 2.2, 0.4, 1.9, 2.1, 1.0, 1.5, 0.2, 2.1, 0.2],
            "Category": [
                "virginica",
                "virginica",
                "setosa",
                "virginica",
                "virginica",
                "versicolor",
                "versicolor",
                "setosa",
                "virginica",
                "setosa",
            ],
        }
    )
    check(assert_type(pd.plotting.radviz(df, "Category"), Axes), Axes)


def test_scatter_matrix(close_figures: None) -> None:
    df = pd.DataFrame(np.random.randn(1000, 4), columns=["A", "B", "C", "D"])
    check(
        assert_type(pd.plotting.scatter_matrix(df, alpha=0.2), np_2darray_object),
        np_2darray_object,
    )


def test_table(close_figures: None) -> None:
    df = pd.DataFrame(np.random.randn(1000, 4), columns=["A", "B", "C", "D"])
    _, ax = plt.subplots(1, 1)
    check(assert_type(pd.plotting.table(ax, df), Table), Table)


def test_plot_line() -> None:
    check(assert_type(IRIS_DF.plot(), Axes), Axes)
    check(assert_type(IRIS_DF.plot.line(), Axes), Axes)
    check(assert_type(IRIS_DF.plot(kind="line"), Axes), Axes)
    check(
        assert_type(IRIS_DF.plot.line(subplots=True), np_1darray_object),
        np_1darray_object,
    )
    check(
        assert_type(IRIS_DF.plot(kind="line", subplots=True), np_1darray_object),
        np_1darray_object,
    )


def test_plot_area(close_figures: None) -> None:
    check(assert_type(IRIS_DF.plot.area(), Axes), Axes)
    check(assert_type(IRIS_DF.plot(kind="area"), Axes), Axes)
    check(
        assert_type(IRIS_DF.plot.area(subplots=True), np_1darray_object),
        np_1darray_object,
    )
    check(
        assert_type(IRIS_DF.plot(kind="area", subplots=True), np_1darray_object),
        np_1darray_object,
    )


def test_plot_bar(close_figures: None) -> None:
    check(assert_type(IRIS_DF.plot.bar(), Axes), Axes)
    check(assert_type(IRIS_DF.plot(kind="bar"), Axes), Axes)
    check(
        assert_type(IRIS_DF.plot.bar(subplots=True), np_1darray_object),
        np_1darray_object,
    )
    check(
        assert_type(IRIS_DF.plot(kind="bar", subplots=True), np_1darray_object),
        np_1darray_object,
    )


def test_plot_barh(close_figures: None) -> None:
    check(assert_type(IRIS_DF.plot.barh(), Axes), Axes)
    check(assert_type(IRIS_DF.plot(kind="barh"), Axes), Axes)
    check(
        assert_type(IRIS_DF.plot.barh(subplots=True), np_1darray_object),
        np_1darray_object,
    )
    check(
        assert_type(IRIS_DF.plot(kind="barh", subplots=True), np_1darray_object),
        np_1darray_object,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        IRIS_DF.plot.barh(None, None, None, False)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_plot_box(close_figures: None) -> None:
    check(assert_type(IRIS_DF.plot.box(), Axes), Axes)
    check(assert_type(IRIS_DF.plot(kind="box"), Axes), Axes)
    check(assert_type(IRIS_DF.plot.box(subplots=True), pd.Series), pd.Series)
    check(assert_type(IRIS_DF.plot(kind="box", subplots=True), pd.Series), pd.Series)


def test_plot_density(close_figures: None) -> None:
    check(assert_type(IRIS_DF.plot.density(), Axes), Axes)
    check(assert_type(IRIS_DF.plot(kind="density"), Axes), Axes)
    check(
        assert_type(IRIS_DF.plot.density(subplots=True), np_1darray_object),
        np_1darray_object,
    )
    check(
        assert_type(IRIS_DF.plot(kind="density", subplots=True), np_1darray_object),
        np_1darray_object,
    )


def test_plot_hexbin(close_figures: None) -> None:
    check(
        assert_type(IRIS_DF.plot.hexbin(x="SepalLength", y="SepalWidth"), Axes),
        Axes,
    )
    check(
        assert_type(IRIS_DF.plot(x="SepalLength", y="SepalWidth", kind="hexbin"), Axes),
        Axes,
    )
    check(
        assert_type(
            IRIS_DF.plot.hexbin(x="SepalLength", y="SepalWidth", subplots=True),
            np_1darray_object,
        ),
        np_1darray_object,
    )
    check(
        assert_type(
            IRIS_DF.plot(kind="hexbin", x="SepalLength", y="SepalWidth", subplots=True),
            np_1darray_object,
        ),
        np_1darray_object,
    )


def test_plot_hist(close_figures: None) -> None:
    check(assert_type(IRIS_DF.plot.hist(), Axes), Axes)
    check(assert_type(IRIS_DF.plot(kind="hist"), Axes), Axes)
    check(
        assert_type(IRIS_DF.plot.hist(subplots=True), np_1darray_object),
        np_1darray_object,
    )
    check(
        assert_type(IRIS_DF.plot(subplots=True, kind="hist"), np_1darray_object),
        np_1darray_object,
    )


def test_plot_kde(close_figures: None) -> None:
    check(assert_type(IRIS_DF.plot.kde(), Axes), Axes)
    check(assert_type(IRIS_DF.plot(kind="kde"), Axes), Axes)
    check(
        assert_type(IRIS_DF.plot.kde(subplots=True), np_1darray_object),
        np_1darray_object,
    )
    check(
        assert_type(IRIS_DF.plot(subplots=True, kind="kde"), np_1darray_object),
        np_1darray_object,
    )

    # test plotting a series with kde and weights
    s = pd.Series([1, 2, 2.5, 3, 3.5, 4, 5])

    # with numpy array
    np_wgts = np.array([0.1, 0.0, 0.0, 0.2, 0.3, 0.4, 0.9])
    check(assert_type(s.plot.kde(weights=np_wgts), Axes), Axes)
    # with series
    sr_wgts = pd.Series([0.1, 0.0, 0.0, 0.2, 0.3, 0.4, 0.9])
    check(assert_type(s.plot.kde(weights=sr_wgts), Axes), Axes)

    # pandas takes ``ind`` before ``weights``, so a second positional argument is ``ind``
    check(assert_type(s.plot.kde(None, 500), Axes), Axes)
    check(assert_type(s.plot.kde(None, None, np_wgts), Axes), Axes)


def test_plot_pie(close_figures: None) -> None:
    check(assert_type(IRIS_DF.plot.pie(y="SepalLength"), Axes), Axes)
    check(assert_type(IRIS_DF.plot(kind="pie", y="SepalLength"), Axes), Axes)
    check(
        assert_type(
            IRIS_DF.plot.pie(y="SepalLength", subplots=True), np_1darray_object
        ),
        np_1darray_object,
    )

    check(
        assert_type(
            IRIS_DF.plot(kind="pie", y="SepalLength", subplots=True), np_1darray_object
        ),
        np_1darray_object,
    )

    # test passing no ylabel to the pie chart (new in 3.0)
    sr = pd.Series([1, 2, 4], index=["a", "b", "c"], name="my_series")
    check(assert_type(sr.plot.pie(), Axes), Axes)
    sr.plot(kind="pie", xlabel=None)
    sr.plot(kind="pie", ylabel=None)

    df = sr.to_frame()
    check(assert_type(df.plot.pie(subplots=True), np_1darray_object), np_1darray_object)
    check(
        assert_type(df.plot.pie(subplots=True, layout=(1, 1)), np_2darray_object),
        np_2darray_object,
    )
    df.plot(kind="pie", xlabel=None, y="my_series")
    df.plot(kind="pie", ylabel=None, y="my_series")


def test_plot_scatter(close_figures: None) -> None:
    check(
        assert_type(IRIS_DF.plot.scatter(x="SepalLength", y="SepalWidth"), Axes),
        Axes,
    )
    check(
        assert_type(
            IRIS_DF.plot(x="SepalLength", y="SepalWidth", kind="scatter"), Axes
        ),
        Axes,
    )
    check(
        assert_type(
            IRIS_DF.plot.scatter(x="SepalLength", y="SepalWidth", subplots=True),
            np_1darray_object,
        ),
        np_1darray_object,
    )
    check(
        assert_type(
            IRIS_DF.plot(
                x="SepalLength", y="SepalWidth", subplots=True, kind="scatter"
            ),
            np_1darray_object,
        ),
        np_1darray_object,
    )

    # test passing columns of strings colors parameter c for scatter plot (new in 3.0)
    colors = ["NY", "MD", "MA", "CA"]
    df = pd.DataFrame(
        {
            "dataX": range(100),
            "dataY": range(100),
            "color": (colors[i % len(colors)] for i in range(100)),
        }
    )
    df.plot.scatter("dataX", "dataY", c="color")


def test_plot_keywords(close_figures: None) -> None:
    _, ax = plt.subplots(1, 1)
    df = IRIS_DF.iloc[:, :3].abs()
    check(
        assert_type(
            df.plot(
                x="SepalLength",
                y="SepalWidth",
                kind="line",
                ax=ax,
                subplots=False,
                sharex=False,
                sharey=False,
                layout=(8, 8),
                figsize=(16, 16),
                use_index=False,
                title="Some title",
                grid=True,
                legend="reverse",
                style="r:",
                logx=True,
                logy=True,
                loglog=True,
                xticks=[0, 3, 5, 10],
                yticks=[0, 0.2, 0.8],
                xlim=(1e-5, 10.0),
                ylim=(0.001, 1.0),
                xlabel="XX",
                ylabel="YY",
                rot=0.0,
                fontsize=12,
                colormap="jet",
                table=True,
                stacked=True,
                secondary_y=True,
                mark_right=True,
                include_bool=True,
                backend="matplotlib",
            ),
            Axes,
        ),
        Axes,
    )

    df = pd.DataFrame(np.random.rand(50, 4), columns=["a", "b", "c", "d"])
    df["species"] = pd.Categorical(
        ["setosa"] * 20 + ["versicolor"] * 20 + ["virginica"] * 10
    )
    check(
        assert_type(
            df.plot(
                kind="scatter",
                x="a",
                y="b",
                c="species",
                cmap="viridis",
                s=50,
                colorbar=False,
            ),
            Axes,
        ),
        Axes,
    )

    df = pd.DataFrame(np.random.rand(10, 5), columns=["A", "B", "C", "D", "E"])
    check(
        assert_type(
            df.plot(kind="box", orientation="vertical", positions=[1, 4, 5, 6, 8]),
            Axes,
        ),
        Axes,
    )

    s = pd.Series([1, 2, 3, 4, 5])
    limits = [0.0, 4.0]
    lim = [0, None]
    check(
        assert_type(
            df.plot(kind="bar", xlim=lim, ylim=lim),
            Axes,
        ),
        Axes,
    )
    check(
        assert_type(
            df.plot(kind="pie", y="A", xlim=lim, ylim=lim),
            Axes,
        ),
        Axes,
    )
    check(
        assert_type(
            df.plot(kind="hist", xlim=lim, ylim=lim),
            Axes,
        ),
        Axes,
    )
    check(
        assert_type(
            df.plot(subplots=True, xlim=lim, ylim=lim),
            np_1darray_object,
        ),
        np_1darray_object,
    )
    check(
        assert_type(
            df.plot(subplots=True, layout=(1, 5), xlim=lim, ylim=lim),
            np_2darray_object,
        ),
        np_2darray_object,
    )
    check(
        assert_type(
            df.plot(kind="box", subplots=True, xlim=lim, ylim=lim),
            pd.Series,
        ),
        pd.Series,
    )
    check(
        assert_type(
            s.plot(xlim=(0.0, None), ylim=(None, 30.0)),
            Axes,
        ),
        Axes,
    )
    check(
        assert_type(
            s.plot(xlim=limits),
            Axes,
        ),
        Axes,
    )


def test_plot_subplot_changes_150() -> None:
    df = pd.DataFrame(np.random.standard_normal((25, 4)), columns=["a", "b", "c", "d"])
    check(
        assert_type(df.plot(subplots=[("a", "b"), ("c", "d")]), np_1darray_object),
        np_1darray_object,
    )


def test_plot_subplots_layout(close_figures: None) -> None:
    df, xy = IRIS_DF, ("SepalLength", "SepalWidth")
    check(
        assert_type(df.plot(subplots=True, layout=(-1, 2)), np_2darray_object),
        np_2darray_object,
    )
    check(
        assert_type(df.plot.line(subplots=True, layout=(-1, 2)), np_2darray_object),
        np_2darray_object,
    )
    check(
        assert_type(df.plot.bar(subplots=True, layout=(-1, 2)), np_2darray_object),
        np_2darray_object,
    )
    check(
        assert_type(df.plot.barh(subplots=True, layout=(-1, 2)), np_2darray_object),
        np_2darray_object,
    )
    check(
        assert_type(df.plot.hist(subplots=True, layout=(-1, 2)), np_2darray_object),
        np_2darray_object,
    )
    check(
        assert_type(df.plot.kde(subplots=True, layout=(-1, 2)), np_2darray_object),
        np_2darray_object,
    )
    check(
        assert_type(df.plot.area(subplots=True, layout=(-1, 2)), np_2darray_object),
        np_2darray_object,
    )
    check(
        assert_type(
            df.plot.pie(y=xy[0], subplots=True, layout=(1, 1)), np_2darray_object
        ),
        np_2darray_object,
    )
    check(
        assert_type(
            df.plot.scatter(*xy, subplots=True, layout=(1, 1)), np_2darray_object
        ),
        np_2darray_object,
    )
    check(
        assert_type(
            df.plot.hexbin(*xy, subplots=True, layout=(1, 1)), np_2darray_object
        ),
        np_2darray_object,
    )


def test_grouped_dataframe_boxplot(close_figures: None) -> None:
    tuples = list(itertools.product(range(10), range(2)))
    index = pd.MultiIndex.from_tuples(tuples, names=["lvl0", "lvl1"])
    df = pd.DataFrame(
        data=np.random.randn(len(index), 2), columns=["A", "B"], index=index
    )
    grouped = df.groupby(level="lvl1")

    # subplots (default is subplots=True)
    check(assert_type(grouped.boxplot(), Series), Series)
    check(assert_type(grouped.boxplot(subplots=True), Series), Series)

    # a single plot
    check(
        assert_type(
            grouped.boxplot(
                subplots=False,
                rot=45,
                fontsize=12,
                figsize=(8, 10),
                orientation="horizontal",
            ),
            Axes,
        ),
        Axes,
    )


def test_grouped_dataframe_boxplot_single(close_figures: None) -> None:
    """
    Test with pandas 2.2.3 separated to make it pass.

    With pandas 2.2.3 the passing of certain keywords is broken so this test
    is put separately to  make sure that we have no Axes already created.
    It will fail with `orientation="horizontal"`.
    """
    tuples = list(itertools.product(range(10), range(2)))
    index = pd.MultiIndex.from_tuples(tuples, names=["lvl0", "lvl1"])
    df = pd.DataFrame(
        data=np.random.randn(len(index), 2), columns=["A", "B"], index=index
    )
    grouped = df.groupby(level="lvl1")

    # a single plot
    check(
        assert_type(
            grouped.boxplot(
                subplots=False,
                rot=45,
                fontsize=12,
                figsize=(8, 10),
            ),
            Axes,
        ),
        Axes,
    )

    check(
        assert_type(
            grouped.boxplot(
                subplots=False,
                rot=45,
                fontsize=12,
                figsize=(8, 10),
                orientation="horizontal",
            ),
            Axes,
        ),
        Axes,
    )

    # not a literal bool
    check(assert_type(grouped.boxplot(subplots=bool(0.5)), Axes | Series), Series)


def test_grouped_dataframe_hist(close_figures: None) -> None:
    df = IRIS_DF.iloc[:50]
    grouped = df.groupby("Name")
    check(assert_type(grouped.hist(), Series), Series)
    check(
        assert_type(
            grouped.hist(
                column="PetalWidth",
                by="PetalLength",
                grid=False,
                xlabelsize=2.0,
                ylabelsize=1.0,
                yrot=10.0,
                sharex=True,
                sharey=False,
                figsize=(1.5, 1.5),
                bins=4,
            ),
            Series,
        ),
        Series,
    )


def test_grouped_dataframe_hist_str(close_figures: None) -> None:
    df = IRIS_DF.iloc[:50]
    grouped = df.groupby("Name")
    check(assert_type(grouped.hist(), Series), Series)
    check(
        assert_type(
            grouped.hist(
                column="PetalWidth",
                by="PetalLength",
                grid=False,
                xlabelsize="large",
                ylabelsize="small",
                yrot=10.0,
                sharex=True,
                sharey=False,
                figsize=(1.5, 1.5),
                bins=4,
            ),
            Series,
        ),
        Series,
    )


def test_grouped_series_hist(close_figures: None) -> None:
    multi_index = pd.MultiIndex.from_tuples([(0, 0), (0, 1), (1, 0)], names=["a", "b"])
    s = pd.Series([0, 1, 2], index=multi_index, dtype=int)
    grouped = s.groupby(level=0)
    check(assert_type(grouped.hist(), Series), Series)
    check(assert_type(grouped.hist(by="a", grid=False), Series), Series)
    check(
        assert_type(
            grouped.hist(
                by=["a", "b"],
                grid=False,
                xlabelsize=2,
                ylabelsize=1,
                yrot=10.0,
                figsize=(1.5, 1.5),
                bins=4,
                legend=True,
            ),
            Series,
        ),
        Series,
    )
