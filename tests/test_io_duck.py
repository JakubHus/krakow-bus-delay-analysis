"""Testy modułu dostępu do danych (io_duck).

Nie potrzebują sieci ani prawdziwego backupu. Budują sztuczną, małą partycję
w katalogu tymczasowym i sprawdzają, czy DuckDB
czyta ją poprawnie razem z kolumnami partycjonowania Hive.
"""

import pandas as pd
import pytest

from delays.io_duck import DATASETS, connect, dataset_glob, open_dataset


def _make_partition(base, dataset, date, hour, feed, rows):
    """Tworzy jedną sztuczną partycję Hive z 'rows' wierszami."""
    part = base / dataset / f"date={date}" / f"hour={hour}" / f"feed={feed}"
    part.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "trip_id": ["t1"] * rows,
            "latitude": [50.06] * rows,
            "longitude": [19.94] * rows,
            "feed": [feed] * rows,
        }
    )
    df.to_parquet(part / "part-test.parquet", index=False)


def test_dataset_glob_odrzuca_nieznany_zbior():
    with pytest.raises(ValueError):
        dataset_glob("/tmp", "nie_istnieje")


def test_dataset_glob_sklada_sciezke():
    wzorzec = dataset_glob("/dane", "vehicle_positions")
    assert wzorzec.endswith("vehicle_positions/**/*.parquet")


def test_open_dataset_czyta_wszystkie_partycje(tmp_path):
    base = tmp_path / "raw"
    _make_partition(base, "vehicle_positions", "2026-09-01", "07", "A", rows=3)
    _make_partition(base, "vehicle_positions", "2026-09-01", "08", "T", rows=2)

    con = connect(threads=2)
    open_dataset(con, base, "vehicle_positions")

    n = con.execute("SELECT count(*) FROM vehicle_positions").fetchone()[0]
    assert n == 5

    cols = {r[0] for r in con.execute("DESCRIBE vehicle_positions").fetchall()}
    assert {"date", "hour", "feed", "filename"} <= cols

    a = con.execute("SELECT count(*) FROM vehicle_positions WHERE feed = 'A'").fetchone()[0]
    assert a == 3


def test_dostepne_zbiory():
    assert set(DATASETS) == {"vehicle_positions", "trip_updates", "service_alerts"}
