"""
Budowanie rozkładu z GTFS.

Dla każdego dnia dobrano właściwą wersję rozkładu na podstawie prefiksu trip_id
z datą tygodnia rozkładowego. Z niej brane są przystanki danego kursu
wraz z rozkładowymi godzinami przyjazdu. Zamieniono je na pełne
znaczniki czasu w UTC, żeby można je było porównać z czasem pozycji autobusu.

Godziny w GTFS liczone są od dnia usługi i mogą przekraczać 24:00.
Kurs nocny może więc trafić do dwóch dat partycji pozycji GPS.
Dlatego dla każdej pary data i kurs wybierany jest dzień usługi
spośród dnia poprzedniego, tego samego i następnego. Wybrany jest ten,
dla którego rozkładowy środek kursu leży najbliżej mediany czasu pozycji GPS.
Mediana, a nie minimum, bo pojedyncze zawieszone odczyty mają czas sprzed doby.
"""

import zipfile
from collections import defaultdict
from pathlib import Path

import duckdb
import pandas as pd

from delays.io_duck import open_dataset

TZ = "Europe/Warsaw"


def _version_for_dates(static_dir: str | Path, feed: str, dates: list) -> dict:
    """Zwraca mapę: dzień i nazwa pliku GTFS obowiązującego w tym dniu."""
    ver = pd.read_csv(Path(static_dir) / "versions.csv")
    ver = ver[ver["feed"] == feed].copy()
    ver["eff_date"] = pd.to_datetime(ver["first_seen_utc"]).dt.date
    ver = ver.sort_values("eff_date")
    mapa = {}
    for d in dates:
        starsze = ver[ver["eff_date"] <= d]
        if starsze.empty:
            raise ValueError(f"Brak wersji GTFS feedu {feed} dla dnia {d}")
        mapa[d] = starsze.iloc[-1]["filename"]
    return mapa


def _gtfs_secs_sql(col: str) -> str:
    """Wyrażenie SQL: czas GTFS (HH:MM:SS, także powyżej 24:00) jako liczba sekund."""
    return (
        f"CAST(split_part({col}, ':', 1) AS BIGINT) * 3600 + "
        f"CAST(split_part({col}, ':', 2) AS BIGINT) * 60 + "
        f"CAST(split_part({col}, ':', 3) AS BIGINT)"
    )


def _day_start_utc_sql(date_expr: str, tz: str) -> str:
    """
    Wyrażenie SQL: początek dnia usługi jako epoch UTC.

    Zgodnie z GTFS jest to południe czasu lokalnego minus 12 godzin,
    co daje poprawny wynik także w dni zmiany czasu.
    """
    return f"epoch(({date_expr} + INTERVAL 12 HOUR) AT TIME ZONE '{tz}' - INTERVAL 12 HOUR)::BIGINT"


def _create_schedule_table(con: duckdb.DuckDBPyConnection) -> None:
    """Tworzy pustą tymczasową tabelę rozkładu."""
    con.execute("""
        CREATE OR REPLACE TEMP TABLE schedule (
            date DATE, trip_id VARCHAR, stop_id BIGINT, stop_sequence BIGINT,
            stop_lat DOUBLE, stop_lon DOUBLE, sched_arrival_utc BIGINT
        )
    """)


def _insert_schedule_sql(date_list: str, tz: str) -> str:
    """
    Zapytanie dopisujące rozkład dla podanych dat z jednej wersji GTFS.

    Wymaga tabel observed (date, trip_id, t_mid), gtfs_stop_times i gtfs_stops.
    Kolumna t_mid to mediana czasu pozycji GPS kursu w danej dacie partycji.
    """
    secs = _gtfs_secs_sql("arrival_time")
    candidate = "o.date + c.offset_days"
    return f"""
        INSERT INTO schedule
        WITH st AS (
            SELECT trip_id, stop_id, stop_sequence, {secs} AS secs
            FROM gtfs_stop_times
            WHERE arrival_time IS NOT NULL
        ),
        trip_mid AS (
            SELECT trip_id, (min(secs) + max(secs)) / 2 AS mid_secs
            FROM st
            GROUP BY trip_id
        ),
        service AS (
            SELECT
                o.date,
                o.trip_id,
                arg_min(
                    {candidate},
                    abs(o.t_mid - ({_day_start_utc_sql(candidate, tz)} + tm.mid_secs))
                ) AS service_date
            FROM observed o
            JOIN trip_mid tm USING (trip_id)
            CROSS JOIN (VALUES (-1), (0), (1)) AS c(offset_days)
            WHERE o.date IN ({date_list})
            GROUP BY o.date, o.trip_id
        )
        SELECT
            sv.date, sv.trip_id, st.stop_id, st.stop_sequence,
            s.stop_lat, s.stop_lon,
            {_day_start_utc_sql("sv.service_date", tz)} + st.secs AS sched_arrival_utc
        FROM service sv
        JOIN st USING (trip_id)
        JOIN gtfs_stops s USING (stop_id)
    """


def build_schedule(
    con: duckdb.DuckDBPyConnection,
    clean_dir: str | Path,
    static_dir: str | Path,
    out_dir: str | Path,
    feed: str = "A",
    tz: str = TZ,
) -> int:
    """
    Buduje rozkład (dzień, kurs, przystanek, współrzędne, czas przyjazdu w UTC)
    dla kursów obecnych w danych i zapisuje go partycjonując po dacie.

    :return: liczba zapisanych wierszy rozkładu
    """
    con.execute("LOAD icu;")
    open_dataset(con, clean_dir, "vehicle_positions")

    con.execute("""
        CREATE OR REPLACE TEMP TABLE observed AS
        SELECT date, trip_id, median(vehicle_timestamp) AS t_mid
        FROM vehicle_positions
        GROUP BY date, trip_id
    """)
    date_rows = con.execute("SELECT DISTINCT date FROM observed ORDER BY date").fetchall()
    dates = [r[0] for r in date_rows]
    vmap = _version_for_dates(static_dir, feed, dates)

    _create_schedule_table(con)

    by_version = defaultdict(list)
    for d, filename in vmap.items():
        by_version[filename].append(d)

    for filename, ds in by_version.items():
        with zipfile.ZipFile(Path(static_dir) / filename) as z:
            stops = pd.read_csv(z.open("stops.txt"), usecols=["stop_id", "stop_lat", "stop_lon"])
            stop_times = pd.read_csv(
                z.open("stop_times.txt"),
                usecols=["trip_id", "stop_id", "stop_sequence", "arrival_time"],
            )
        con.register("gtfs_stops", stops)
        con.register("gtfs_stop_times", stop_times)
        date_list = ", ".join(f"DATE '{d}'" for d in ds)
        con.execute(_insert_schedule_sql(date_list, tz))
        con.unregister("gtfs_stops")
        con.unregister("gtfs_stop_times")

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_sql = (out_root / "schedule").as_posix().replace("'", "''")
    con.execute(f"""
        COPY (SELECT * FROM schedule)
        TO '{out_sql}'
        (FORMAT parquet, PARTITION_BY (date), OVERWRITE_OR_IGNORE true, COMPRESSION zstd)
    """)
    glob_sql = (out_root / "schedule" / "**" / "*.parquet").as_posix().replace("'", "''")
    return con.execute(
        f"SELECT count(*) FROM read_parquet('{glob_sql}', hive_partitioning = true)"
    ).fetchone()[0]


if __name__ == "__main__":
    import argparse

    from delays.io_duck import connect

    ap = argparse.ArgumentParser(description="Budowanie rozkładu z GTFS (czasy przyjazdów w UTC)")
    ap.add_argument("--clean", required=True, help="katalog danych oczyszczonych")
    ap.add_argument("--static", required=True, help="katalog z paczkami GTFS i versions.csv")
    ap.add_argument("--out", required=True, help="katalog docelowy na rozkład")
    ap.add_argument("--feed", default="A")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--memory-limit", default="16GB")
    ap.add_argument("--temp-dir", default=None)
    args = ap.parse_args()

    con = connect(
        threads=args.threads,
        memory_limit=args.memory_limit,
        temp_directory=args.temp_dir,
        preserve_insertion_order=False,
    )
    n = build_schedule(con, args.clean, args.static, args.out, args.feed)
    print(f"Zapisano {n:,} wierszy rozkładu do {args.out}")
