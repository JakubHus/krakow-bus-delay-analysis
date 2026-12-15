"""
Statystyka Getisa-Orda Gi* dla odcinków między przystankami.

Gi* sprawdza, czy odcinki z dużą medianą przyrostu opóźnienia skupiają się
w przestrzeni, czyli czy tworzą obszary problemowe, a nie pojedyncze odcinki.
Uzupełnia ranking odcinków, który ocenia każdy odcinek osobno.

Punktem odcinka jest środek jego kształtu po trasie z modułu delays.shapes,
a gdy kształtu brak, środek prostej między przystankami.
Sąsiedzi to wszystkie odcinki, których środki leżą w zadanym promieniu.
Gi* liczy też sam odcinek (wariant z gwiazdką). Odcinki bez sąsiadów
są pomijane, a ich liczba trafia do kolumny islands w podsumowaniu.

Istotność oceniana jest wartością p z rozkładu normalnego (dwustronnie)
z poprawką Benjaminiego i Hochberga na wielokrotne testowanie (FDR).
Wartość p z testu permutacyjnego (p_sim) służy jako sprawdzenie odporności.
Permutacyjna wartość p nie może być mniejsza niż 1 / (permutacje + 1),
więc przy kilku tysiącach testów sama nie wystarcza do poprawki FDR.

Wartość z jest poprawna także dla ujemnych median, o ile średnia
mediana w porze dnia jest dodatnia.
"""

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from esda.getisord import G_Local
from libpysal.weights import DistanceBand
from shapely import LineString

warnings.filterwarnings("ignore", message="The weights matrix is not fully connected")

LAT0 = 50.06
M_PER_DEG_LAT = 110540.0
M_PER_DEG_LON = 111320.0 * math.cos(math.radians(LAT0))


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Wartości p skorygowane metodą Benjaminiego i Hochberga."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    return out


def segment_midpoints(segments: pd.DataFrame, shapes: pd.DataFrame | None) -> pd.DataFrame:
    """Dodaje kolumny x_m i y_m, czyli środek odcinka w metrach."""
    out = segments.copy()
    x = (out["prev_lon"] + out["stop_lon"]) / 2 * M_PER_DEG_LON
    y = (out["prev_lat"] + out["stop_lat"]) / 2 * M_PER_DEG_LAT
    out["x_m"], out["y_m"] = x.to_numpy(), y.to_numpy()
    if shapes is None or shapes.empty:
        return out
    mids = {}
    for r in shapes.itertuples():
        line = LineString(
            [
                (lon * M_PER_DEG_LON, lat * M_PER_DEG_LAT)
                for lat, lon in zip(r.path_lat, r.path_lon, strict=False)
            ]
        )
        if line.length > 0:
            p = line.interpolate(0.5, normalized=True)
            mids[(r.prev_stop_id, r.stop_id)] = (p.x, p.y)
    keys = list(zip(out["prev_stop_id"], out["stop_id"], strict=False))
    has = [k in mids for k in keys]
    out.loc[has, "x_m"] = [mids[k][0] for k, h in zip(keys, has, strict=False) if h]
    out.loc[has, "y_m"] = [mids[k][1] for k, h in zip(keys, has, strict=False) if h]
    return out


def local_gi_stat(
    points: pd.DataFrame,
    value_col: str = "median_s",
    threshold_m: float = 1000,
    permutations: int = 999,
    alpha: float = 0.05,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Gi* dla punktów z kolumnami x_m, y_m i value_col.

    Zwraca punkty bez wysp z kolumnami n_neighbors, gi_z, p_norm, p_fdr, p_sim i cluster.
    cluster to hot (skupisko dużych wartości), cold (skupisko małych) albo ns.
    """
    coords = points[["x_m", "y_m"]].to_numpy()
    w = DistanceBand(coords, threshold=threshold_m, binary=True, silence_warnings=True)
    keep = np.array([len(w.neighbors[i]) > 0 for i in range(len(points))])
    pts = points[keep].reset_index(drop=True)
    if len(pts) < 3:
        raise ValueError("Za mało odcinków z sąsiadami do policzenia Gi*")
    y = pts[value_col].to_numpy(dtype=float)
    if y.mean() <= 0:
        raise ValueError("Średnia wartość musi być dodatnia, inaczej znak z jest odwrócony")

    w = DistanceBand(
        pts[["x_m", "y_m"]].to_numpy(), threshold=threshold_m, binary=True, silence_warnings=True
    )
    g = G_Local(
        y,
        w,
        transform="B",
        permutations=permutations,
        star=True,
        seed=seed,
        n_jobs=1,
        alternative="two-sided",
    )

    out = pts.copy()
    out["n_neighbors"] = [len(w.neighbors[i]) for i in range(len(pts))]
    out["gi_z"] = g.Zs
    out["p_norm"] = np.minimum(2 * g.p_norm, 1.0)
    out["p_fdr"] = bh_adjust(out["p_norm"].to_numpy())
    out["p_sim"] = g.p_sim if permutations else np.nan
    significant = out["p_fdr"] <= alpha
    out["cluster"] = np.where(
        significant & (out["gi_z"] > 0), "hot", np.where(significant, "cold", "ns")
    )
    return out


def gi_stat_by_period(
    segments: pd.DataFrame,
    shapes: pd.DataFrame | None,
    thresholds: tuple = (500, 1000, 1500),
    variants: tuple = ("seconds", "ranks"),
    min_n: int = 100,
    permutations: int = 999,
    alpha: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Gi* dla każdej pory dnia, każdego promienia i każdego wariantu wartości.

    Wariant seconds to mediana przyrostu w sekundach (wynik główny).
    Wariant ranks to ranga mediany w danej porze (analiza wrażliwości).
    Ranga usuwa wpływ pojedynczych wartości skrajnych, na które Gi* jest wrażliwe.

    Zwraca wyniki dla odcinków oraz podsumowanie z liczbą odcinków, wysp
    i skupisk hot i cold.
    """
    pts = segment_midpoints(segments[segments["n"] >= min_n], shapes)
    results, summary = [], []
    for period, part in pts.groupby("period"):
        part = part.reset_index(drop=True)
        for variant in variants:
            if variant == "seconds":
                value = part["median_s"]
            elif variant == "ranks":
                value = part["median_s"].rank()
            else:
                raise ValueError(f"Nieznany wariant {variant}")
            part_v = part.assign(gi_value=value.to_numpy())
            for t in thresholds:
                r = local_gi_stat(
                    part_v,
                    value_col="gi_value",
                    threshold_m=t,
                    permutations=permutations,
                    alpha=alpha,
                )
                r["threshold_m"] = t
                r["variant"] = variant
                results.append(r)
                summary.append(
                    dict(
                        period=period,
                        variant=variant,
                        threshold_m=t,
                        segments=len(part),
                        islands=len(part) - len(r),
                        hot=(r["cluster"] == "hot").sum(),
                        cold=(r["cluster"] == "cold").sum(),
                        median_neighbors=r["n_neighbors"].median(),
                    )
                )
    return pd.concat(results, ignore_index=True), pd.DataFrame(summary)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Gi* dla odcinków między przystankami")
    ap.add_argument("--segments", required=True, help="plik z modułu delays.segments")
    ap.add_argument("--shapes", default=None, help="plik z modułu delays.shapes")
    ap.add_argument("--out", required=True, help="plik wynikowy Parquet")
    args = ap.parse_args()

    seg = pd.read_parquet(args.segments)
    shp = pd.read_parquet(args.shapes) if args.shapes else None
    res, summ = gi_stat_by_period(seg, shp)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    keep_cols = [
        "prev_stop_id",
        "stop_id",
        "period",
        "variant",
        "threshold_m",
        "median_s",
        "n",
        "x_m",
        "y_m",
        "n_neighbors",
        "gi_z",
        "p_norm",
        "p_fdr",
        "p_sim",
        "cluster",
    ]
    res[keep_cols].to_parquet(args.out, index=False)
    print(summ.to_string(index=False))
    print(f"Zapisano wyniki Gi* dla {len(res):,} wierszy do {args.out}")
