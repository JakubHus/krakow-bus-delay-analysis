"""
Kształt odcinków między sąsiednimi przystankami na podstawie shapes.txt z GTFS.

Pomiar opóźnień zostaje bez zmian. Ten moduł daje tylko przebieg odcinka po ulicy,
do rysowania na mapie, oraz długość odcinka po trasie zamiast w linii prostej.

Dla każdego wzorca kursu (kształt trasy i kolejność przystanków) przystanki
rzutowane są na trasę po kolei. Każdy przystanek szukany jest tylko na części trasy
za poprzednim przystankiem i w ograniczonym oknie. Dzięki temu na trasach z pętlami
i zawracaniem przystanek nie trafi na drugi przejazd przez to samo miejsce.
Fragment trasy między rzutami dwóch sąsiednich przystanków to kształt odcinka.

Obliczenia prowadzone są w metrach, w lokalnym przybliżeniu równoprostokątnym.
Paczki GTFS przetwarzane są od najnowszej według versions.csv, więc odcinek dostaje
kształt z najnowszej wersji, w której występuje.

Kolumna snap_dist_m to większa z odległości obu przystanków od trasy.
Odcinek dostaje kształt tylko wtedy, gdy oba przystanki leżą blisko trasy (max_snap_m).
W przeciwnym razie szukany jest w innych wzorcach i wersjach. Odcinek bez kształtu
rysuje się na mapie jako prostą linię.
"""

import math
import zipfile
from pathlib import Path

import pandas as pd
from shapely import LineString, Point
from shapely.ops import substring

LAT0 = 50.06
M_PER_DEG_LAT = 110540.0
M_PER_DEG_LON = 111320.0 * math.cos(math.radians(LAT0))


def _to_xy(lat: float, lon: float) -> tuple[float, float]:
    return lon * M_PER_DEG_LON, lat * M_PER_DEG_LAT


def _to_latlon(x: float, y: float) -> tuple[float, float]:
    return y / M_PER_DEG_LAT, x / M_PER_DEG_LON


def _project_stops(line: LineString, points: list[Point]) -> list[tuple[float, float]]:
    """
    Rzutuje przystanki na trasę po kolei.

    Zwraca dla każdego przystanku położenie na trasie (metry od początku)
    i odległość przystanku od trasy.
    """
    out = []
    pos = 0.0
    for i, p in enumerate(points):
        nxt = points[i + 1] if i + 1 < len(points) else p
        window = max(2000.0, 4 * p.distance(nxt))
        part = substring(line, pos, min(line.length, pos + window))
        if part.length == 0:
            out.append((pos, p.distance(line.interpolate(pos))))
            continue
        local = part.project(p)
        pos = pos + local
        out.append((pos, p.distance(part.interpolate(local))))
    return out


def _version_segments(
    zf: zipfile.ZipFile, done: set, simplify_m: float, max_snap_m: float
) -> list[dict]:
    """Kształty odcinków z jednej paczki GTFS, z pominięciem odcinków już znanych."""
    stops = pd.read_csv(zf.open("stops.txt"), usecols=["stop_id", "stop_lat", "stop_lon"])
    trips = pd.read_csv(zf.open("trips.txt"), usecols=["trip_id", "shape_id"])
    stop_times = pd.read_csv(
        zf.open("stop_times.txt"), usecols=["trip_id", "stop_id", "stop_sequence"]
    )
    shapes = pd.read_csv(
        zf.open("shapes.txt"),
        usecols=["shape_id", "shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"],
    )

    stop_xy = {int(r.stop_id): Point(_to_xy(r.stop_lat, r.stop_lon)) for r in stops.itertuples()}
    patterns = (
        stop_times.sort_values(["trip_id", "stop_sequence"])
        .groupby("trip_id")["stop_id"]
        .agg(tuple)
        .rename("pattern")
        .reset_index()
        .merge(trips, on="trip_id")
        .drop_duplicates(["shape_id", "pattern"])
    )
    lines = {
        sid: LineString([_to_xy(r.shape_pt_lat, r.shape_pt_lon) for r in g.itertuples()])
        for sid, g in shapes.sort_values(["shape_id", "shape_pt_sequence"]).groupby("shape_id")
    }

    rows = []
    for pat in patterns.itertuples():
        pairs = list(zip(pat.pattern[:-1], pat.pattern[1:], strict=False))
        if all((int(a), int(b)) in done for a, b in pairs):
            continue
        line = lines.get(pat.shape_id)
        if line is None or line.length == 0:
            continue
        pts = [stop_xy[int(s)] for s in pat.pattern]
        proj = _project_stops(line, pts)
        for i, (a, b) in enumerate(pairs):
            key = (int(a), int(b))
            (pa, da), (pb, db) = proj[i], proj[i + 1]
            if key in done or pb <= pa or max(da, db) > max_snap_m:
                continue
            geom = substring(line, pa, pb).simplify(simplify_m)
            latlon = [_to_latlon(x, y) for x, y in geom.coords]
            rows.append(
                dict(
                    prev_stop_id=key[0],
                    stop_id=key[1],
                    route_dist_m=round(pb - pa, 1),
                    snap_dist_m=round(max(da, db), 1),
                    path_lat=[p[0] for p in latlon],
                    path_lon=[p[1] for p in latlon],
                    shape_id=str(pat.shape_id),
                )
            )
            done.add(key)
    return rows


def segment_shapes(
    static_dir: str | Path, feed: str = "A", simplify_m: float = 2.0, max_snap_m: float = 30.0
) -> pd.DataFrame:
    """Kształty i długości po trasie dla wszystkich odcinków ze wszystkich wersji GTFS."""
    ver = pd.read_csv(Path(static_dir) / "versions.csv")
    ver = ver[ver["feed"] == feed].sort_values("first_seen_utc", ascending=False)
    zips = [Path(static_dir) / f for f in ver["filename"] if (Path(static_dir) / f).exists()]
    if not zips:
        raise FileNotFoundError(f"Brak paczek GTFS feedu {feed} w {static_dir}")
    done: set = set()
    rows = []
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            new = _version_segments(zf, done, simplify_m, max_snap_m)
        for r in new:
            r["gtfs_file"] = z.name
        rows += new
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Kształty odcinków między przystankami z GTFS")
    ap.add_argument("--static", required=True, help="katalog z paczkami GTFS")
    ap.add_argument("--out", required=True, help="plik wynikowy Parquet")
    ap.add_argument("--feed", default="A")
    args = ap.parse_args()

    df = segment_shapes(args.static, args.feed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"Zapisano kształty {len(df):,} odcinków do {args.out}")
