"""
Dostęp do danych kolektora przez DuckDB. Dane są w formacie Parquet i partycjonowane (Hive).

Kolektor zapisuje dane w układzie:
data/raw/<zbiór>/date=YYYY-MM-DD/hour=HH/feed=<A | M | T>/part-*.parquet

DuckDB czyta je bez wczytywania całości do RAMu. Dzieli dane na porcje, działa kolumnowo
i potrafi pomijać całe partycje na podstawie filtra. Kolumny date, hour i feed stają się zwykłymi
kolumnami dzięki partycjonowaniu Hive.
"""

from pathlib import Path

import duckdb

DATASETS = ("vehicle_positions", "trip_updates", "service_alerts")


def connect(
    threads: int | None = None,
    memory_limit: str | None = None,
    temp_directory: str | None = None,
    preserve_insertion_order: bool = True,
) -> duckdb.DuckDBPyConnection:
    """
    Otwiera połączenie DuckDB w pamięci procesu
    i ustawia zabezpieczenia pod duże dane.

    :param threads: liczba wątków (None = tyle, ile rdzeni CPU)
    :param memory_limit: miękki limit RAM, np. "4GB" (None = domyślny DuckDB)
    :param temp_directory: katalog na zrzuty na dysk (None = domyślny DuckDB)
    :param preserve_insertion_order: czy zachować kolejność wierszy (domyślnie True)
    :return: połączenie DuckDB gotowe do zapytań
    """
    con = duckdb.connect()
    if threads is not None:
        con.execute(f"PRAGMA threads={threads}")
    if memory_limit is not None:
        con.execute(f"SET memory_limit = '{memory_limit}'")
    if temp_directory is not None:
        con.execute(f"SET temp_directory = '{temp_directory}'")
    if not preserve_insertion_order:
        con.execute("SET preserve_insertion_order = false")
    return con


def dataset_glob(base_dir: str | Path, dataset: str) -> str:
    """
    Buduje wzorzec ścieżki do wszystkich plików Parquet danego zbioru.

    :param base_dir: katalog z surowymi danymi
    :param dataset: nazwa zbioru z DATASETS
    :return: wzorzec, np. ".../vehicle_positions/**/*.parquet"
    :raises ValueError: gdy podano nieznaną nazwę zbioru
    """
    if dataset not in DATASETS:
        raise ValueError(f"Nieznany zbiór '{dataset}'. Dozwolone: {DATASETS}")
    base = Path(base_dir).as_posix()
    return f"{base}/{dataset}/**/*.parquet"


def open_dataset(
    con: duckdb.DuckDBPyConnection,
    base_dir: str | Path,
    dataset: str,
    view: str | None = None,
    union_by_name: bool = False,
) -> str:
    """
    Tworzy w połączeniu widok obejmujący cały wskazany zbiór danych.

    :param con: połączenie zwrócone przez connect()
    :param base_dir: katalog z raw data
    :param dataset: nazwa zbioru z DATASETS
    :param view: nazwa widoku (domyślnie taka sama jak nazwa zbioru)
    :return: nazwa utworzonego widoku
    """
    view = view or dataset
    pattern = dataset_glob(base_dir, dataset)
    pattern_sql = pattern.replace("'", "''")
    unia = ",\n            union_by_name = true" if union_by_name else ""
    con.execute(f"""
        CREATE OR REPLACE VIEW {view} AS
        SELECT *
        FROM read_parquet(
            '{pattern_sql}',
            hive_partitioning = true,
            filename = true{unia},
        )
    """)
    return view
