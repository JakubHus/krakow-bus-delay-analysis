"""
Czyszczenie danych - usunięcie błędnych odczytów GPS.

Dane po scaleniu są bardzo czyste, a czyszczenie dotyczy jedynie:

1. Pojedyncze błędne odczyty GPS.
Zdarzają się punkty ze współrzędnymi wskazującymi miejsca daleko poza akceptowalnym
regionem Krakowa i okolic. Zostawiamy tylko te, które mieszczą się w tym zakresie
współrzędnych.

2. Skoki lokalizacji GPS.
Pojedyncze punkty, do których i od których pojazd przemieszcza się z nierealną
prędkością. Prędkość liczymy z odległości między kolejnymi pozycjami w wypadku,
gdy wartość podana w danych jest niewiarygodna.
"""

from pathlib import Path

import duckdb

from delays.io_duck import open_dataset

KRK_LAT_MIN, KRK_LAT_MAX = 49.7, 50.4
KRK_LON_MIN, KRK_LON_MAX = 19.4, 20.6

MAX_SPEED_MPS = 33.3


def _haversine_m(a_lat: str, a_lon: str, b_lat: str, b_lon: str) -> str:
    """Wyrażenie SQL: odległość w metrach między dwoma punktami."""
    return (
        "2 * 6371000 * asin(sqrt("
        f"pow(sin(radians({b_lat} - {a_lat}) / 2), 2) + "
        f"cos(radians({a_lat})) * cos(radians({b_lat})) * "
        f"pow(sin(radians({b_lon} - {a_lon}) / 2), 2)))"
    )


def clean_vehicle_positions(
    con: duckdb.DuckDBPyConnection,
    base_dir: str | Path,
    out_dir: str | Path,
    lat_min: float = KRK_LAT_MIN,
    lat_max: float = KRK_LAT_MAX,
    lon_min: float = KRK_LON_MIN,
    lon_max: float = KRK_LON_MAX,
    max_speed_mps: float = MAX_SPEED_MPS,
) -> int:
    """
    Czyści scalone vehicle_positions i zapisuje warstwę oczyszczoną.

    :param con: połączenie DuckDB
    :param base_dir: katalog ze scalonymi danymi
    :param out_dir: katalog docelowy na dane oczyszczone
    :param lat_min, lat_max, lon_min, lon_max: kształt regionu
    :param max_speed_mps: próg prędkości dla wykrywania nierealnych przemieszczeń
    :return: liczba wierszy po czyszczeniu
    """
    open_dataset(con, base_dir, "vehicle_positions")

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_sql = (out_root / "vehicle_positions").as_posix().replace("'", "''")

    dist_prev = _haversine_m("plat", "plon", "latitude", "longitude")
    dist_next = _haversine_m("latitude", "longitude", "nlat", "nlon")
    v_prev = f"{dist_prev} / nullif(vehicle_timestamp - pts, 0)"
    v_next = f"{dist_next} / nullif(nts - vehicle_timestamp, 0)"

    con.execute(f"""
        COPY (
            WITH w AS (
                SELECT *,
                    lag(latitude)          OVER win AS plat,
                    lag(longitude)         OVER win AS plon,
                    lag(vehicle_timestamp) OVER win AS pts,
                    lead(latitude)          OVER win AS nlat,
                    lead(longitude)         OVER win AS nlon,
                    lead(vehicle_timestamp) OVER win AS nts
                FROM vehicle_positions
                WHERE latitude  BETWEEN {lat_min} AND {lat_max}
                  AND longitude BETWEEN {lon_min} AND {lon_max}
                WINDOW win AS (PARTITION BY vehicle_id ORDER BY vehicle_timestamp)
            ),
            f AS (
                SELECT *, {v_prev} AS v_prev, {v_next} AS v_next FROM w
            )
            SELECT * EXCLUDE (plat, plon, pts, nlat, nlon, nts, v_prev, v_next, filename)
            FROM f
            WHERE NOT (coalesce(v_prev, 0) > {max_speed_mps}
                   AND coalesce(v_next, 0) > {max_speed_mps})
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

    ap = argparse.ArgumentParser(description="Czyszczenie vehicle_positions")
    ap.add_argument("--base", required=True, help="katalog scalonych danych")
    ap.add_argument("--out", required=True, help="katalog docelowy na dane oczyszczone")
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
    n = clean_vehicle_positions(con, args.base, args.out)
    print(f"Po czyszczeniu zostało {n:,} wierszy w {args.out}")
