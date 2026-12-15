"""
Tabela odcinków między sąsiednimi przystankami.

Odcinek to para przystanek poprzedni i przystanek następny w kolejności rozkładu.
Dla każdego odcinka liczona jest mediana przyrostu opóźnienia, czyli o ile
opóźnienie na przystanku końcowym jest większe niż na początkowym.
Wynik jest osobno dla pór dnia w dni robocze, dla weekendów i świąt
oraz łącznie dla wszystkich przejazdów (pora all).

Pora dnia wynika z czasu lokalnego przyjazdu na przystanek końcowy odcinka.
W dni robocze szczyt poranny to godziny 6 do 10, południe 10 do 14,
szczyt popołudniowy 14 do 18, wieczór 18 do 22, a noc 22 do 6.
Granice wyznaczono z profilu godzinowego całej sieci w dni robocze.

Brane są tylko przystanki sąsiednie w rozkładzie, bez dwóch pierwszych
i ostatniego przystanku kursu, bo na pętlach autobus stoi.
Oba końce odcinka muszą spełniać filtr wiarygodności odległości i opóźnienia.

Przedział ufności mediany liczony jest z kolejnych wartości posortowanych
przyrostów, więc nie zakłada żadnego rozkładu. Kolumna ci_low_bonf to dolna
granica z poprawką Bonferroniego na wielokrotne testowanie.

Kolumny days, dist_m, route_dist_m, actual_s, planned_s, actual_kmh i planned_kmh
są opisowe. Pomagają ocenić nietypowe odcinki, ale nie służą do filtrowania.
dist_m to długość w linii prostej, a route_dist_m długość po trasie z modułu
delays.shapes. Prędkości liczone są z długości po trasie, a gdy jej brak,
z długości w linii prostej (wtedy są zaniżone).

Funkcja build_hourly daje profil godzinowy z tymi samymi filtrami:
medianę i kwartyle przyrostu w każdej godzinie doby, osobno dla dni roboczych
i weekendów, dla każdego odcinka i dla całej sieci.
"""

import zipfile
from datetime import date
from pathlib import Path
from statistics import NormalDist

import duckdb
import pandas as pd

TZ = "Europe/Warsaw"
HOLIDAYS = (date(2026, 11, 1), date(2026, 11, 11))


def load_stop_names(static_dir: str | Path, feed: str = "A") -> pd.DataFrame:
    """Zbiera nazwy przystanków ze wszystkich wersji GTFS danego feedu."""
    parts = []
    for z in sorted(Path(static_dir).glob(f"GTFS_KRK_{feed}_*.zip")):
        with zipfile.ZipFile(z) as zf:
            parts.append(
                pd.read_csv(zf.open("stops.txt"), dtype=str, usecols=["stop_id", "stop_name"])
            )
    if not parts:
        raise FileNotFoundError(f"Brak paczek GTFS feedu {feed} w {static_dir}")
    names = pd.concat(parts, ignore_index=True).drop_duplicates()
    if names["stop_id"].duplicated().any():
        raise ValueError("Ten sam stop_id ma różne nazwy w różnych wersjach GTFS")
    return names.reset_index(drop=True)


def _base_ctes_sql(
    delays_glob: str,
    tz: str,
    max_dist_m: float,
    delay_min: int,
    delay_max: int,
    holidays: tuple,
) -> str:
    """
    Wspólne części zapytań: przyrosty na odcinkach po filtrach, z czasem lokalnym,
    typem dnia (weekday albo weekend) i porą dnia.
    """
    holiday_list = ", ".join(f"DATE '{d}'" for d in holidays) or "NULL"
    return f"""
        d AS (
            SELECT
                *,
                lag(stop_id) OVER w AS prev_stop_id,
                lag(stop_sequence) OVER w AS prev_seq,
                lag(stop_lat) OVER w AS prev_lat,
                lag(stop_lon) OVER w AS prev_lon,
                lag(delay_s) OVER w AS prev_delay_s,
                lag(actual_utc) OVER w AS prev_actual
            FROM read_parquet('{delays_glob}', hive_partitioning = true)
            WINDOW w AS (PARTITION BY date, trip_id ORDER BY stop_sequence)
        ),
        f AS (
            SELECT
                *,
                timezone('{tz}', to_timestamp(actual_utc)) AS local_ts
            FROM d
            WHERE prev_seq = stop_sequence - 1
              AND stop_order > 2
              AND stop_order < trip_n_stops
              AND min_dist_m <= {max_dist_m}
              AND prev_min_dist_m <= {max_dist_m}
              AND delay_s BETWEEN {delay_min} AND {delay_max}
              AND prev_delay_s BETWEEN {delay_min} AND {delay_max}
        ),
        p AS (
            SELECT
                *,
                CASE
                    WHEN isodow(local_ts) >= 6
                      OR local_ts::DATE IN ({holiday_list}) THEN 'weekend'
                    ELSE 'weekday'
                END AS day_type,
                CASE
                    WHEN isodow(local_ts) >= 6
                      OR local_ts::DATE IN ({holiday_list}) THEN 'weekend'
                    WHEN hour(local_ts) BETWEEN 6 AND 9 THEN 'am_peak'
                    WHEN hour(local_ts) BETWEEN 10 AND 13 THEN 'midday'
                    WHEN hour(local_ts) BETWEEN 14 AND 17 THEN 'pm_peak'
                    WHEN hour(local_ts) BETWEEN 18 AND 21 THEN 'evening'
                    ELSE 'night'
                END AS period
            FROM f
        )
    """


def _segments_sql(
    delays_glob: str,
    tz: str,
    max_dist_m: float,
    delay_min: int,
    delay_max: int,
    holidays: tuple,
    z_bonf: float,
    shapes_path: str | None = None,
) -> str:
    """Zapytanie tworzące tabelę odcinków. Wymaga zarejestrowanej tabeli stop_names."""
    base = _base_ctes_sql(delays_glob, tz, max_dist_m, delay_min, delay_max, holidays)
    if shapes_path:
        route_dist = "sh.route_dist_m"
        shapes_join = (
            f"LEFT JOIN read_parquet('{shapes_path}') sh "
            "ON sh.prev_stop_id = h.prev_stop_id AND sh.stop_id = h.stop_id"
        )
    else:
        route_dist = "CAST(NULL AS DOUBLE)"
        shapes_join = ""
    speed_dist = f"coalesce({route_dist}, h.dist_m)"
    return f"""
        WITH {base},
        g AS (
            SELECT
                prev_stop_id,
                stop_id,
                coalesce(period, 'all') AS period,
                count(*) AS n,
                count(DISTINCT local_ts::DATE) AS days,
                median(delay_increment_s) AS median_s,
                list_sort(list(delay_increment_s)) AS v,
                median(actual_utc - prev_actual) AS actual_s,
                median(actual_utc - prev_actual - delay_increment_s) AS planned_s,
                avg(prev_lat) AS prev_lat,
                avg(prev_lon) AS prev_lon,
                avg(stop_lat) AS stop_lat,
                avg(stop_lon) AS stop_lon
            FROM p
            GROUP BY GROUPING SETS ((prev_stop_id, stop_id, period), (prev_stop_id, stop_id))
        ),
        h AS (
            SELECT
                *,
                2 * 6371000 * asin(sqrt(
                    pow(sin(radians(stop_lat - prev_lat) / 2), 2)
                    + cos(radians(prev_lat)) * cos(radians(stop_lat))
                      * pow(sin(radians(stop_lon - prev_lon) / 2), 2)
                )) AS dist_m
            FROM g
        )
        SELECT
            h.prev_stop_id,
            np.stop_name AS prev_stop_name,
            h.stop_id,
            ns.stop_name AS stop_name,
            h.period,
            h.n,
            h.days,
            h.median_s,
            h.v[greatest(1, round(h.n / 2 - 0.98 * sqrt(h.n))::INT)] AS ci_low,
            h.v[least(h.n, round(1 + h.n / 2 + 0.98 * sqrt(h.n))::INT)] AS ci_high,
            h.v[greatest(1, round(h.n / 2 - {z_bonf / 2} * sqrt(h.n))::INT)] AS ci_low_bonf,
            round(h.dist_m) AS dist_m,
            round({route_dist}) AS route_dist_m,
            h.actual_s,
            h.planned_s,
            round(3.6 * {speed_dist} / nullif(h.actual_s, 0), 1) AS actual_kmh,
            round(3.6 * {speed_dist} / nullif(h.planned_s, 0), 1) AS planned_kmh,
            h.prev_lat, h.prev_lon, h.stop_lat, h.stop_lon
        FROM h
        LEFT JOIN stop_names np ON CAST(h.prev_stop_id AS VARCHAR) = np.stop_id
        LEFT JOIN stop_names ns ON CAST(h.stop_id AS VARCHAR) = ns.stop_id
        {shapes_join}
    """


def build_segments(
    con: duckdb.DuckDBPyConnection,
    delays_dir: str | Path,
    static_dir: str | Path,
    out_path: str | Path,
    feed: str = "A",
    tz: str = TZ,
    max_dist_m: float = 150,
    delay_min: int = -1800,
    delay_max: int = 7200,
    holidays: tuple = HOLIDAYS,
    n_tests: int = 3000,
    alpha: float = 0.05,
    shapes_path: str | Path | None = None,
) -> int:
    """
    Buduje tabelę odcinków i zapisuje ją do jednego pliku Parquet.

    n_tests to liczba testów przyjęta w poprawce Bonferroniego.
    shapes_path to plik z modułu delays.shapes. Bez niego route_dist_m jest pusta.

    :return: liczba wierszy (odcinek i pora dnia)
    """
    con.execute("LOAD icu;")
    con.register("stop_names", load_stop_names(static_dir, feed))
    z_bonf = NormalDist().inv_cdf(1 - alpha / (2 * n_tests))
    delays_glob = (Path(delays_dir) / "**" / "*.parquet").as_posix().replace("'", "''")
    shapes_sql = Path(shapes_path).as_posix().replace("'", "''") if shapes_path else None
    sql = _segments_sql(
        delays_glob, tz, max_dist_m, delay_min, delay_max, holidays, z_bonf, shapes_sql
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out_sql = out.as_posix().replace("'", "''")
    con.execute(f"COPY ({sql}) TO '{out_sql}' (FORMAT parquet, COMPRESSION zstd)")
    con.unregister("stop_names")
    return con.execute(f"SELECT count(*) FROM read_parquet('{out_sql}')").fetchone()[0]


def _hourly_sql(base: str) -> str:
    """
    Zapytanie z profilem godzinowym. Wiersze dla odcinków (odcinek, typ dnia, godzina)
    oraz dla całej sieci (typ dnia, godzina), w których prev_stop_id i stop_id są puste.
    """
    return f"""
        WITH {base}
        SELECT
            prev_stop_id,
            stop_id,
            day_type,
            hour(local_ts) AS hour,
            count(*) AS n,
            count(DISTINCT local_ts::DATE) AS days,
            median(delay_increment_s) AS median_s,
            quantile_cont(delay_increment_s, 0.25) AS q25_s,
            quantile_cont(delay_increment_s, 0.75) AS q75_s
        FROM p
        GROUP BY GROUPING SETS (
            (prev_stop_id, stop_id, day_type, hour(local_ts)),
            (day_type, hour(local_ts))
        )
    """


def build_hourly(
    con: duckdb.DuckDBPyConnection,
    delays_dir: str | Path,
    out_path: str | Path,
    tz: str = TZ,
    max_dist_m: float = 150,
    delay_min: int = -1800,
    delay_max: int = 7200,
    holidays: tuple = HOLIDAYS,
) -> int:
    """
    Buduje profil godzinowy przyrostu opóźnienia i zapisuje go do jednego pliku Parquet.

    Filtry są te same co w tabeli odcinków. Godzina to godzina czasu lokalnego
    przyjazdu na przystanek końcowy odcinka. Typ dnia to weekday albo weekend
    (weekend obejmuje też święta).

    :return: liczba wierszy
    """
    con.execute("LOAD icu;")
    delays_glob = (Path(delays_dir) / "**" / "*.parquet").as_posix().replace("'", "''")
    base = _base_ctes_sql(delays_glob, tz, max_dist_m, delay_min, delay_max, holidays)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out_sql = out.as_posix().replace("'", "''")
    con.execute(f"COPY ({_hourly_sql(base)}) TO '{out_sql}' (FORMAT parquet, COMPRESSION zstd)")
    return con.execute(f"SELECT count(*) FROM read_parquet('{out_sql}')").fetchone()[0]


if __name__ == "__main__":
    import argparse

    from delays.io_duck import connect

    ap = argparse.ArgumentParser(description="Tabela odcinków z medianą przyrostu opóźnienia")
    ap.add_argument("--delays", required=True, help="katalog z opóźnieniami")
    ap.add_argument("--static", required=True, help="katalog z paczkami GTFS")
    ap.add_argument("--out", required=True, help="plik wynikowy Parquet")
    ap.add_argument("--shapes", default=None, help="plik z kształtami odcinków (opcjonalnie)")
    ap.add_argument("--hourly-out", default=None, help="plik z profilem godzinowym (opcjonalnie)")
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
    n = build_segments(con, args.delays, args.static, args.out, args.feed, shapes_path=args.shapes)
    print(f"Zapisano {n:,} wierszy odcinków do {args.out}")
    if args.hourly_out:
        h = build_hourly(con, args.delays, args.hourly_out)
        print(f"Zapisano {h:,} wierszy profilu godzinowego do {args.hourly_out}")
