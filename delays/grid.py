"""
Agregacja opóźnień do siatki H3.

Opóźnienia są przypisane do przystanków, których jest tylko kilka tysięcy, więc
komórkę H3 wyznaczono dla każdego przystanku, a potem pogrupowano po komórkach tylko
wiarygodne opóźnienia. Dla każdej komórki policzono medianę opóźnienia i liczbę
obserwacji, a także współrzędne środka do narysowania mapy.

Wiarygodne opóźnienia tzn.: najbliższa pozycja nie dalej niż max_dist_m od
przystanku, a samo opóźnienie w rozsądnym zakresie (domyślnie od -30 min do +2h),
żeby odciąć błędne dopasowania.

Pierwszy i ostatni przystanek kursu leżą zwykle na pętlach. Autobus stoi tam z wieloma
pozycjami GPS w jednym miejscu, więc moment przyjazdu jest nieokreślony. Dlatego domyślnie
oba są pomijane, a dla przyrostu także drugi przystanek, bo jego przyrost to głównie czas
postoju na pętli.
"""

from pathlib import Path

import duckdb
import h3
import pandas as pd

ALLOWED_VALUE_COLS = ("delay_s", "delay_increment_s")


def aggregate_to_grid(
    con: duckdb.DuckDBPyConnection,
    delays_dir: str | Path,
    value_col: str = "delay_s",
    resolution: int = 9,
    max_dist_m: float = 150,
    delay_min: int = -1800,
    delay_max: int = 7200,
    skip_terminals: bool = True,
) -> pd.DataFrame:
    """
    Grupuje wybraną miarę po komórkach H3.

    :param value_col: 'delay_s' (opóźnienie całkowite) lub 'delay_increment_s' (przyrost)
    :param skip_terminals: pomija pierwszy i ostatni przystanek kursu
    :return: DataFrame z kolumnami h3_cell, median_<value_col>, mean_<value_col>,
             n_obs, n_stops, center_lat, center_lon
    """
    if value_col not in ALLOWED_VALUE_COLS:
        raise ValueError(f"Nieznana miara '{value_col}'. Dozwolone: {ALLOWED_VALUE_COLS}")

    glob = (Path(delays_dir) / "delays" / "**" / "*.parquet").as_posix().replace("'", "''")
    con.execute(f"""
        CREATE OR REPLACE VIEW d AS
        SELECT * FROM read_parquet('{glob}', hive_partitioning = true)
    """)

    stops = con.execute("SELECT DISTINCT stop_id, stop_lat, stop_lon FROM d").df()
    stops["h3_cell"] = [
        h3.latlng_to_cell(la, lo, resolution)
        for la, lo in zip(stops["stop_lat"], stops["stop_lon"], strict=False)
    ]
    con.register("stop_cell", stops[["stop_id", "h3_cell"]])

    extra = ""
    if value_col == "delay_increment_s":
        extra = f"AND d.prev_min_dist_m <= {max_dist_m} AND d.delay_increment_s IS NOT NULL"
    if skip_terminals:
        min_order = 3 if value_col == "delay_increment_s" else 2
        extra += f" AND d.stop_order >= {min_order} AND d.stop_order < d.trip_n_stops"
    med, mean = f"median_{value_col}", f"mean_{value_col}"
    agg = con.execute(f"""
        SELECT sc.h3_cell,
               median(d.{value_col})     AS {med},
               avg(d.{value_col})        AS {mean},
               count(*)                  AS n_obs,
               count(DISTINCT d.stop_id) AS n_stops
        FROM d
        JOIN stop_cell sc USING (stop_id)
        WHERE d.min_dist_m <= {max_dist_m}
          AND d.delay_s BETWEEN {delay_min} AND {delay_max}
          {extra}
        GROUP BY sc.h3_cell
    """).df()
    con.unregister("stop_cell")

    centers = agg["h3_cell"].map(h3.cell_to_latlng)
    agg["center_lat"] = [c[0] for c in centers]
    agg["center_lon"] = [c[1] for c in centers]
    return agg


if __name__ == "__main__":
    import argparse

    from delays.io_duck import connect

    ap = argparse.ArgumentParser(description="Agregacja miary opóźnienia do siatki H3")
    ap.add_argument("--delays", required=True)
    ap.add_argument("--out", required=True, help="wynikowy plik parquet")
    ap.add_argument("--value-col", default="delay_s", choices=ALLOWED_VALUE_COLS)
    ap.add_argument("--resolution", type=int, default=9)
    ap.add_argument("--max-dist", type=float, default=150)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--memory-limit", default="16GB")
    ap.add_argument(
        "--keep-terminals", action="store_true", help="nie pomijaj przystanków krańcowych"
    )
    args = ap.parse_args()

    con = connect(threads=args.threads, memory_limit=args.memory_limit)
    grid = aggregate_to_grid(
        con,
        args.delays,
        value_col=args.value_col,
        resolution=args.resolution,
        max_dist_m=args.max_dist,
        skip_terminals=not args.keep_terminals,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.to_parquet(out, index=False)
    print(f"Siatka H3 ({args.value_col}): {len(grid):,} komórek, zapisano do {out}")
