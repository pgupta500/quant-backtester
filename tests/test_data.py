from pathlib import Path

import pandas as pd
import pytest

from backtester.data import DataError, load_csv, validate_ohlcv

FIXTURES = Path(__file__).parent / "fixtures"

HEADER = "date,open,high,low,close,volume"
GOOD_ROW_1 = "2024-01-02,100,101,99,100.5,1000"
GOOD_ROW_2 = "2024-01-03,100.5,102,100,101.5,1200"


def write_csv(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / "prices.csv"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_loads_sample_file():
    prices = load_csv(FIXTURES / "sample_prices.csv")

    assert list(prices.columns) == ["open", "high", "low", "close", "volume"]
    assert len(prices) == 10
    assert prices.index.name == "date"
    assert prices.index[0] == pd.Timestamp("2024-01-02")
    assert prices.loc["2024-01-16", "close"] == pytest.approx(103.10)
    assert all(pd.api.types.is_float_dtype(dtype) for dtype in prices.dtypes)


def test_normalizes_column_names_and_drops_extra_columns(tmp_path):
    path = write_csv(
        tmp_path,
        " Date , OPEN,High,low,Close,Adj Close,Volume",
        "2024-01-02,100,101,99,100.5,100.4,1000",
    )

    prices = load_csv(path)

    assert list(prices.columns) == ["open", "high", "low", "close", "volume"]


def test_sorts_rows_by_date(tmp_path):
    path = write_csv(tmp_path, HEADER, GOOD_ROW_2, GOOD_ROW_1)

    prices = load_csv(path)

    assert prices.index.is_monotonic_increasing
    assert prices.iloc[0]["close"] == pytest.approx(100.5)


def test_custom_date_column(tmp_path):
    path = write_csv(
        tmp_path,
        "timestamp,open,high,low,close,volume",
        "2024-01-02,100,101,99,100.5,1000",
    )

    prices = load_csv(path, date_column="Timestamp")

    assert prices.index[0] == pd.Timestamp("2024-01-02")


def test_missing_file_raises(tmp_path):
    with pytest.raises(DataError, match="not found"):
        load_csv(tmp_path / "does_not_exist.csv")


def test_empty_file_raises(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("")

    with pytest.raises(DataError, match="empty"):
        load_csv(path)


def test_header_only_raises(tmp_path):
    path = write_csv(tmp_path, HEADER)

    with pytest.raises(DataError, match="no rows"):
        load_csv(path)


def test_missing_date_column_raises(tmp_path):
    path = write_csv(tmp_path, "open,high,low,close,volume", "100,101,99,100.5,1000")

    with pytest.raises(DataError, match="date column"):
        load_csv(path)


def test_unparseable_date_raises(tmp_path):
    path = write_csv(tmp_path, HEADER, "not-a-date,100,101,99,100.5,1000")

    with pytest.raises(DataError, match="parse dates"):
        load_csv(path)


def test_missing_required_column_raises(tmp_path):
    path = write_csv(
        tmp_path, "date,open,high,low,close", "2024-01-02,100,101,99,100.5"
    )

    with pytest.raises(DataError, match="volume"):
        load_csv(path)


def test_duplicate_dates_raise(tmp_path):
    path = write_csv(tmp_path, HEADER, GOOD_ROW_1, GOOD_ROW_1)

    with pytest.raises(DataError, match="Duplicate dates: 2024-01-02"):
        load_csv(path)


@pytest.mark.parametrize(
    "bad_row, message",
    [
        ("2024-01-03,100.5,,100,101.5,1200", "Missing or non-numeric"),
        ("2024-01-03,100.5,102,100,n/a,1200", "Missing or non-numeric"),
        ("2024-01-03,0,102,100,101.5,1200", "Non-positive prices"),
        ("2024-01-03,100.5,102,-1,101.5,1200", "Non-positive prices"),
        ("2024-01-03,100.5,102,100,101.5,-5", "Negative volume"),
        ("2024-01-03,100.5,101,100,101.5,1200", "High below open or close"),
        ("2024-01-03,100.5,102,101,101.5,1200", "Low above open or close"),
    ],
)
def test_bad_values_raise_with_the_offending_date(tmp_path, bad_row, message):
    path = write_csv(tmp_path, HEADER, GOOD_ROW_1, bad_row)

    with pytest.raises(DataError, match=f"{message}.*2024-01-03"):
        load_csv(path)


def test_error_message_lists_at_most_three_dates(tmp_path):
    rows = [f"2024-01-0{day},100,101,99,100.5,-1" for day in range(1, 6)]
    path = write_csv(tmp_path, HEADER, *rows)

    with pytest.raises(DataError, match=r"2024-01-03 \(and 2 more\)"):
        load_csv(path)


def test_validate_requires_datetime_index():
    df = pd.DataFrame(
        {"open": [100], "high": [101], "low": [99], "close": [100.5], "volume": [1000]}
    )

    with pytest.raises(DataError, match="DatetimeIndex"):
        validate_ohlcv(df)


def test_validate_does_not_modify_its_input():
    index = pd.DatetimeIndex(["2024-01-03", "2024-01-02"], name="date")
    df = pd.DataFrame(
        {
            "open": [100.5, 100],
            "high": [102, 101],
            "low": [100, 99],
            "close": [101.5, 100.5],
            "volume": [1200, 1000],
            "note": ["b", "a"],
        },
        index=index,
    )
    original = df.copy()

    result = validate_ohlcv(df)

    pd.testing.assert_frame_equal(df, original)
    assert "note" not in result.columns
    assert result.index.is_monotonic_increasing
