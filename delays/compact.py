"""
Scalanie drobnych plików w większe (compaction).

Poprzez kolektor powstają miliony małych plików Parquet,
które są świetne do zapisu, ale fatalne do analityki.
Odczytujemy je raz i zapisujemy jako większe pliki.
"""

from pathlib import Path

import duckdb

from delays.io_duck import open_dataset

ALLOWED_FEEDS = ("A", "M", "T")

VP_COLUMNS = [
    "vehicle_id",
    "trip_id",
    "route_id",
    "latitude",
    "longitude",
    "bearing",
    "speed",
    "current_stop_sequence",
    "current_status",
    "stop_id",
    "vehicle_timestamp",
    "observed_at",
    "date",
]


def compact_vehicle_positions(
    con: duckdb.DuckDBPyConnection, base_dir: str | Path, out_dir: str | Path, feed: str = "A"
) -> int:
    """
    Scala pliki vehicle_positions dla jednego feedu i zapisuje wynik.

    :param con: połączenie DuckDB
    :param base_dir: katalog z raw data
    :param out_dir: katalog docelowy
    :param feed: kod feedu do zostawienia (domyślnie 'A')
    :return: liczba zapisanych (zdeduplikowanych) wierszy
    :raises ValueError: gdy feed spoza ALLOWED_FEEDS
    """
    if feed not in ALLOWED_FEEDS:
        raise ValueError(f"Nieznany feed '{feed}'. Dozwolone: {ALLOWED_FEEDS}")

    open_dataset(con, base_dir, "vehicle_positions")

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_sql = (out_root / "vehicle_positions").as_posix().replace("'", "''")
    cols = ", ".join(VP_COLUMNS)

    con.execute(f"""
        COPY (
            SELECT {cols}
            FROM vehicle_positions
            WHERE feed = '{feed}'
            QUALIFY row_number() OVER (
                PARTITION BY vehicle_id, vehicle_timestamp, latitude, longitude
                ORDER BY observed_at
            ) = 1
        )
        TO '{out_sql}'
        (FORMAT parquet, PARTITION_BY (date), OVERWRITE_OR_IGNORE true, COMPRESSION zstd)
    """)

    glob_sql = (out_root / "vehicle_positions" / "**" / "*.parquet").as_posix().replace("'", "''")
    return con.execute(
        f"SELECT count(*) FROM read_parquet('{glob_sql}', hive_partitioning = true)"
    ).fetchone()[0]


if __name__ == "__main__":
    import argparse

    from delays.io_duck import connect

    ap = argparse.ArgumentParser(description="Scalanie vehicle_positions dla jednego feedu")
    ap.add_argument("--base", required=True, help="katalog surowych danych (data/raw)")
    ap.add_argument("--out", required=True, help="katalog docelowy na dane scalone")
    ap.add_argument("--feed", default="A")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--memory-limit", default="16GB")
    ap.add_argument("--temp-dir", default=None, help="katalog na zrzuty na dysk (duże dane)")
    args = ap.parse_args()

    con = connect(
        threads=args.threads,
        memory_limit=args.memory_limit,
        temp_directory=args.temp_dir,
        preserve_insertion_order=False,
    )
    n = compact_vehicle_positions(con, args.base, args.out, args.feed)
    print(f"Zapisano {n:,} wierszy (feed {args.feed}) do {args.out}")
