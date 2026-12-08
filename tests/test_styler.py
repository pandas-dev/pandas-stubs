from __future__ import annotations

from pathlib import Path
from typing import (
    TYPE_CHECKING,
    assert_type,
)
import uuid

from jinja2.environment import (
    Environment,
    Template,
)
from jinja2.loaders import FileSystemLoader
import numpy as np
import pandas as pd
from pandas import (
    DataFrame,
    Index,
    Series,
)
from pandas.api.typing.aliases import Scalar
import pytest

from tests import check
from tests._typing import np_ndarray_str

from pandas.io.formats.style import Styler
from pandas.io.formats.style_render import StylerRenderer

if TYPE_CHECKING:
    from pandas.io.formats.style_render import StyleExportDict
else:
    StyleExportDict = object


DF = DataFrame({"a": [1, 2, 3], "b": [3.14, 2.72, 1.61]})

PWD = Path(__file__).parent.resolve()


@pytest.fixture(autouse=True)
def reset_style() -> None:
    DF.style.clear()


def test_apply() -> None:
    def f(s: Series) -> Series:
        return s

    check(assert_type(DF.style.apply(f), Styler), Styler)

    def h(df: DataFrame) -> DataFrame:
        return df

    check(assert_type(DF.style.apply(h, axis=None), Styler), Styler)

    # GH 919
    def highlight_max(x: Series[int], /, color: str) -> list[str]:
        return [f"color: {color}" if val == x.max() else "" for val in x]

    check(
        assert_type(DF.style.apply(highlight_max, color="red", axis=1), Styler), Styler
    )


def test_apply_index() -> None:
    def f(s: Series) -> np_ndarray_str:
        return np.asarray(s, dtype=np.str_)

    check(assert_type(DF.style.apply_index(f), Styler), Styler)

    def f1(s: Series) -> Series[str]:
        return Series(s, dtype=str)

    check(assert_type(DF.style.apply_index(f1), Styler), Styler)

    # GH 1723
    def highlight_odd(index: pd.Series, color: str) -> list[str]:
        return [f"color: {color}" if x % 2 else "" for x in index]

    check(
        assert_type(
            DF.style.apply_index(highlight_odd, axis=0, color="purple"), Styler
        ),
        Styler,
    )


def test_map_index() -> None:
    def f(s: Scalar) -> str | None:
        return "background-color: yellow;" if s == "B" else None

    check(assert_type(DF.style.map_index(f), Styler), Styler)

    def f1(s: Scalar, color: str) -> str | None:
        return f"background-color: {color};" if s == "b" else None

    check(assert_type(DF.style.map_index(f1, color="pink", axis=0), Styler), Styler)


def test_background_gradient() -> None:
    check(assert_type(DF.style.background_gradient(), Styler), Styler)


def test_bar() -> None:
    check(assert_type(DF.style.bar(), Styler), Styler)


def test_clear() -> None:
    # TODO: zubanls/zuban#693
    check(
        assert_type(DF.style.clear(), None),  # zuban: ignore[func-returns-value]
        type(None),
    )


def test_env() -> None:
    check(assert_type(DF.style.env, Environment), Environment)


def test_format() -> None:
    check(assert_type(DF.style.format(), Styler), Styler)


def test_format_index() -> None:
    check(assert_type(DF.style.format_index(), Styler), Styler)


def test_from_custom_template() -> None:
    check(
        assert_type(
            Styler.from_custom_template(str(PWD / "data" / "myhtml_table.tpl")),
            type[Styler],
        ),
        type(Styler),
    )


def test_hide() -> None:
    check(assert_type(DF.style.hide(), Styler), Styler)


def test_highlight_between() -> None:
    check(assert_type(DF.style.highlight_between(), Styler), Styler)


def test_highlight_max() -> None:
    check(assert_type(DF.style.highlight_max(), Styler), Styler)


def test_highlight_min() -> None:
    check(assert_type(DF.style.highlight_min(), Styler), Styler)


def test_highlight_null() -> None:
    check(assert_type(DF.style.highlight_null(), Styler), Styler)


def test_highlight_quantile() -> None:
    check(assert_type(DF.style.highlight_quantile(), Styler), Styler)


def test_loader() -> None:
    check(assert_type(DF.style.loader, FileSystemLoader), FileSystemLoader)


def test_pipe() -> None:
    def f(s: Styler) -> Styler:
        return s

    check(assert_type(DF.style.pipe(f).pipe(f), Styler), Styler)


def test_set() -> None:
    check(assert_type(DF.style.set_caption("caption"), Styler), Styler)
    check(
        assert_type(DF.style.set_properties(color="white", align="right"), Styler),
        Styler,
    )
    check(assert_type(DF.style.set_sticky("columns", pixel_size=50), Styler), Styler)
    check(
        assert_type(DF.style.set_table_attributes('class="pure-table"'), Styler), Styler
    )
    check(
        assert_type(
            DF.style.set_table_styles(
                [{"selector": "tr:hover", "props": [("background-color", "yellow")]}]
            ),
            Styler,
        ),
        Styler,
    )
    classes = DataFrame(
        [["min-val red", "blue"], ["red", None], ["nothing", "huh"]],
        index=DF.index,
        columns=DF.columns,
    )
    check(assert_type(DF.style.set_td_classes(classes), Styler), Styler)
    ttips = DataFrame(
        data=[["Min", ""], [np.nan, "Max"], [np.nan, "Other"]],
        columns=DF.columns,
        index=DF.index,
    )
    check(assert_type(DF.style.set_tooltips(ttips), Styler), Styler)
    check(
        assert_type(DF.style.set_tooltips(ttips, as_title_attribute=True), Styler),
        Styler,
    )
    check(
        assert_type(DF.style.set_tooltips(ttips, as_title_attribute=False), Styler),
        Styler,
    )
    check(assert_type(DF.style.set_uuid("r4nd0mc44r4c73r5"), Styler), Styler)


def test_styler_templates() -> None:
    check(assert_type(DF.style.template_html, Template), Template)
    check(assert_type(DF.style.template_html_style, Template), Template)
    check(assert_type(DF.style.template_html_table, Template), Template)
    check(assert_type(DF.style.template_latex, Template), Template)


def test_text_gradient() -> None:
    check(assert_type(DF.style.text_gradient(), Styler), Styler)


def test_to_excel(tmp_path: Path) -> None:
    path_str = str(tmp_path / f"{uuid.uuid4()}test.xlsx")
    # TODO: zubanls/zuban#693
    check(
        assert_type(
            DF.style.to_excel(path_str),  # zuban: ignore[func-returns-value]
            None,
        ),
        type(None),
    )
    check(
        assert_type(
            DF.style.to_excel(
                path_str, autofilter=True
            ),  # zuban: ignore[func-returns-value]
            None,
        ),
        type(None),
    )


def test_to_html(tmp_path: Path) -> None:
    check(assert_type(DF.style.to_html(), str), str)
    path_str = str(tmp_path / f"{uuid.uuid4()}test.html")
    # TODO: zubanls/zuban#693
    check(
        assert_type(
            DF.style.to_html(path_str),  # zuban: ignore[func-returns-value]
            None,
        ),
        type(None),
    )


def test_to_latex(tmp_path: Path) -> None:
    check(assert_type(DF.style.to_latex(), str), str)
    path_str = str(tmp_path / f"{uuid.uuid4()}test.tex")
    # TODO: zubanls/zuban#693
    check(
        assert_type(
            DF.style.to_latex(path_str),  # zuban: ignore[func-returns-value]
            None,
        ),
        type(None),
    )


def test_export_use() -> None:
    exported = DF.style.export()
    check(assert_type(exported, StyleExportDict), dict)
    check(assert_type(DF.style.use(exported), Styler), Styler)


def test_subset() -> None:
    from pandas import IndexSlice

    check(assert_type(DF.style.highlight_min(subset=slice(1, 2)), Styler), Styler)
    check(assert_type(DF.style.highlight_min(subset=IndexSlice[1:2]), Styler), Styler)
    check(assert_type(DF.style.highlight_min(subset=[1]), Styler), Styler)
    check(assert_type(DF.style.highlight_min(subset=DF.columns[1:]), Styler), Styler)
    # GH 1893: 2D subset selectors (rows, columns)
    df_2d = DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}, index=["r1", "r2"])
    check(
        assert_type(
            df_2d.style.format("{:.1f}", subset=IndexSlice[["r1"], :]),
            Styler,
        ),
        Styler,
    )
    check(
        assert_type(
            df_2d.style.highlight_max(subset=(df_2d["b"] > 0, "b")),
            Styler,
        ),
        Styler,
    )


def test_styler_columns_and_index() -> None:
    styler = DF.style
    check(assert_type(styler.columns, Index), Index)
    check(assert_type(styler.index, Index), Index)


def test_styler_map() -> None:
    """Test type returned with Styler.map GH1226."""
    df = DataFrame(data={"col1": [1, -2], "col2": [-3, 4]})
    check(
        assert_type(
            df.style.map(
                lambda v: "color: red;" if isinstance(v, float) and v < 0 else None
            ),
            Styler,
        ),
        Styler,
    )

    def color_negative(v: Scalar, /, color: str) -> str | None:
        return f"color: {color};" if isinstance(v, float) and v < 0 else None

    df = DataFrame(np.random.randn(5, 2), columns=["A", "B"])

    check(assert_type(df.style.map(color_negative, color="red"), Styler), Styler)


def test_to_typst(tmp_path: Path) -> None:
    """Test Styler.to_typst."""
    path = tmp_path / f"{uuid.uuid4()}test.typ"
    path_str = str(path)
    # TODO: zubanls/zuban#693
    check(
        assert_type(DF.style.to_typst(path), None),  # zuban: ignore[func-returns-value]
        type(None),
    )
    check(
        assert_type(
            DF.style.to_typst(path_str),  # zuban: ignore[func-returns-value]
            None,
        ),
        type(None),
    )
    check(assert_type(DF.style.to_typst(), str), str)


def test_format_index_names() -> None:
    """Test StyleRender.format_index_names."""
    midx = pd.MultiIndex.from_arrays([["_", "_"], ["_", "_"]], names=["zero", "one"])
    df = pd.DataFrame([[1, 2], [3, 4]])
    df.index = midx

    check(
        assert_type(
            df.style.format_index_names(lambda _: "X", level=0, axis=1), StylerRenderer
        ),
        StylerRenderer,
    )

    df.columns = midx

    check(
        assert_type(
            df.style.format_index_names(lambda _: "X", level=1, axis=0), StylerRenderer
        ),
        StylerRenderer,
    )
