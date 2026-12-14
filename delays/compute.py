"""
Liczenie opóźnień na przystankach.

Dla każdego rozkładowego przystanku kursu szukamy wśród pozycji tego kursu tej
najbliższej przystankowi. Bierzemy pod uwagę tylko pozycje, w których autobus
jedzie do tego przystanku lub właśnie go minął (numer przystanku z GPS równy
numerowi przystanku albo o jeden większy). Dzięki temu przy pętlach i zawracaniu
nie pomylimy dwóch przejazdów przez to samo miejsce. Czas wybranej pozycji to
faktyczny moment przejazdu obok przystanku, a opóźnienie to różnica między nim
a czasem rozkładowym. Dodatnie oznacza spóźnienie, ujemne przyjazd przed czasem.

Rozkład jest dobowy, więc błędnie wybrany dzień usługi przesuwa opóźnienie
o całą dobę. Dlatego różnicę sprowadzamy do przedziału od minus 12 do plus 12 godzin,
a czas rozkładowy przesuwamy o tyle samo dób. Kolumna day_shift mówi, o ile dób
poprawiono rozkład (zwykle 0). Dopasowanie pozycji nie zależy od czasu rozkładowego,
więc ta poprawka nie zmienia wyboru pozycji.

Zapisano też odległość najbliższej pozycji od przystanku. Dzięki temu
później odrzucono przystanki, których autobus realnie nie minął blisko.

Odległość policzono przybliżeniem równoprostokątnym, bo do wyboru najbliższej pozycji
wystarczy porównanie względne, a dokładność na poziomie metrów jest tu bez znaczenia.

Kolumny stop_order i trip_n_stops mówią, którym z kolei przystankiem kursu jest wiersz
i ile przystanków ma kurs. Pierwszy i ostatni przystanek leżą zwykle na pętlach, gdzie
autobus stoi, więc moment przyjazdu na nich jest nieokreślony.
"""

from pathlib import Path

import duckdb

from delays.io_duck import open_dataset

DAY_S = 86400


def _dist2_sql() -> str:
    """Kwadrat odległości pozycji od przystanku, przybliżenie równoprostokątne."""
    return (
        "pow((p.latitude - s.stop_lat) * 111320, 2) + "
        "pow((p.longitude - s.stop_lon) * 111320 * cos(radians(s.stop_lat)), 2)"
    )


def compute_delays(
    con: duckdb.DuckDBPyConnection,
    clean_dir: str | Path,
    schedule_dir: str | Path,
    out_dir: str | Path,
) -> int:
    """
    Liczy opóźnienie dla każdego rozkładowego przystanku i zapisuje wynik
    partycjonowany po dacie.

    :return: liczba wierszy (przystanków) z policzonym opóźnieniem
    """
    open_dataset(con, clean_dir, "vehicle_positions")
    sched_path = Path(schedule_dir) / "schedule" / "**" / "*.parquet"
    sched_glob = sched_path.as_posix().replace("'", "''")
    con.execute(f"""
        CREATE OR REPLACE VIEW schedule AS
        SELECT * FROM read_parquet('{sched_glob}', hive_partitioning = true)
    """)

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_sql = (out_root / "delays").as_posix().replace("'", "''")
    dist2 = _dist2_sql()
    con.execute(f"""
        COPY (
            SELECT *,
                   delay_s - lag(delay_s) OVER w AS delay_increment_s,
                   actual_utc - lag(actual_utc) OVER w AS actual_gap_s,
                   lag(min_dist_m) OVER w        AS prev_min_dist_m,
                   row_number() OVER w           AS stop_order,
                   count(*) OVER (PARTITION BY date, trip_id) AS trip_n_stops
            FROM (
                SELECT * REPLACE (sched_arrival_utc + day_shift * {DAY_S} AS sched_arrival_utc),
                       actual_utc - sched_arrival_utc - day_shift * {DAY_S} AS delay_s
                FROM (
                    SELECT *,
                           CAST(round((actual_utc - sched_arrival_utc) / {DAY_S}.0) AS BIGINT)
                               AS day_shift
                    FROM (
                        SELECT s.date, s.trip_id, s.stop_id, s.stop_sequence,
                               s.stop_lat, s.stop_lon, s.sched_arrival_utc,
                               arg_min(p.vehicle_timestamp, {dist2}) AS actual_utc,
                               sqrt(min({dist2})) AS min_dist_m
                        FROM schedule s
                        JOIN vehicle_positions p ON p.date = s.date
                        AND p.trip_id = s.trip_id
                        AND p.current_stop_sequence BETWEEN s.stop_sequence
                            AND s.stop_sequence + 1
                        GROUP BY s.date, s.trip_id, s.stop_id, s.stop_sequence,
                                 s.stop_lat, s.stop_lon, s.sched_arrival_utc
                    )
                )
            )
            WINDOW w AS (PARTITION BY date, trip_id ORDER BY stop_sequence)
        )
        TO '{out_sql}'
        (FORMAT parquet, PARTITION_BY (date), OVERWRITE_OR_IGNORE true, COMPRESSION zstd)
    """)
    glob_sql = (out_root / "delays" / "**" / "*.parquet").as_posix().replace("'", "''")
    return con.execute(
        f"SELECT count(*) FROM read_parquet('{glob_sql}', hive_partitioning = true)"
    ).fetchone()[0]


if __name__ == "__main__":
    import argparse

    from delays.io_duck import connect

    ap = argparse.ArgumentParser(description="Liczenie opóźnień na przystankach")
    ap.add_argument("--clean", required=True, help="katalog danych oczyszczonych")
    ap.add_argument("--schedule", required=True, help="katalog z rozkładem")
    ap.add_argument("--out", required=True, help="katalog docelowy na opóźnienia")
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
    n = compute_delays(con, args.clean, args.schedule, args.out)
    print(f"Policzono opóźnienia dla {n:,} przystanków w {args.out}")
