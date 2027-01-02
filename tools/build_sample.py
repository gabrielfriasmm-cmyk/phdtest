"""Rebuilds sample/amazon_2024-09-05.npz from public archives (about 1.7 GB of downloads).

  IASI     NOAA-NASA Joint Archive, s3://noaa-reanalyses-pds  (CC BY 4.0)
  Weather  NOAA GDAS analysis, 1 degree, s3://noaa-gfs-bdp-pds
  CO       TROPOMI level 2 (Copernicus Sentinel-5P), s3://meeo-s5p

Needs: pip install eccodes eccodeslib h5py. Usage: python tools/build_sample.py WORKDIR
"""
import os
import pathlib
import re
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from iasi_bufr import decode, sections                                    # noqa: E402
from co_retrieval import atmosphere as atm                                # noqa: E402
from co_retrieval.forward import brightness_temperature                   # noqa: E402

IASI = ("https://noaa-reanalyses-pds.s3.amazonaws.com/observations/reanalysis/iasi/mtiasi/"
        "2024/09/bufr/gdas.20240905.t00z.mtiasi.tm00.bufr_d")
GDAS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gdas.20240905/00/atmos/gdas.t00z.pgrb2.1p00."
S5P = "https://meeo-s5p.s3.amazonaws.com/"
BOX = (-35, 5, -80, -30)                 # south, north, west, east
SUN = (95, 180)                          # solar zenith angle: night only
COLUMNS = ["lat", "lon", "vza", "sza", "said", "day", "hour", "minute", "qflag"]


def fetch(url, path):
    if not path.exists():
        print("downloading", url.rsplit("/", 1)[1])
        urllib.request.urlretrieve(url, str(path) + ".part")
        os.rename(str(path) + ".part", path)
    return path


def wanted(h):
    s, n, w, e = BOX
    return ((h["lat"] > s) & (h["lat"] < n) & (h["lon"] > w) & (h["lon"] < e)
            & (h["sza"] > SUN[0]) & (h["sza"] < SUN[1]))


def read_part(job):
    path, start, stop = job
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read(stop - start + 70000)
    out, i = [], 0
    while (i := data.find(b"BUFR", i)) >= 0 and i < stop - start:
        n = int.from_bytes(data[i + 4:i + 7], "big")
        m = data[i:i + n]
        if m[-4:] != b"7777":
            i += 4
            continue
        i += n
        if n > 1000 and sections(m)[0][8] == 21 and (h := decode(m, wanted)) is not None:
            k = wanted(h)
            out.append((np.column_stack([h[c][k] for c in COLUMNS]), 100 * h["rad"][k],
                        h["avhrr"][k], h["ch"]))
    return out


def read_gdas(work):
    import eccodes as ec
    fields = {}
    for name in ("anl", "f000"):
        with open(fetch(GDAS + name, work / f"gdas.{name}"), "rb") as f:
            while (g := ec.codes_grib_new_from_file(f)) is not None:
                key = tuple(ec.codes_get(g, q) for q in ("shortName", "typeOfLevel", "level"))
                if (key[1] == "isobaricInhPa" and key[0] in "tq" and key[2] >= 50) \
                        or key in (("sp", "surface", 0), ("t", "surface", 0), ("lsm", "surface", 0)):
                    fields.setdefault(key, ec.codes_get_values(g).reshape(181, 360))
                ec.codes_release(g)
    return fields


def weather_at(fields, lat, lon):
    """Interpolate the weather analysis to points and to our pressure layers."""
    def at(field):
        wrapped = np.hstack([field, field[:, :1]])[::-1]
        return RegularGridInterpolator((np.arange(-90, 91), np.arange(361)), wrapped)(
            np.c_[lat, lon % 360])
    levels = sorted({k[2] for k in fields if k[1] == "isobaricInhPa"})
    prof = {v: np.array([at(fields[(v, "isobaricInhPa", p)]) for p in levels]).T for v in "tq"}
    on_layers = {v: np.array([np.interp(np.log(atm.P), np.log(levels), row) for row in prof[v]])
                 for v in "tq"}
    return {"T": on_layers["t"], "ln_h2o": np.log(np.maximum(on_layers["q"], 1e-7) * 28.964 / 18.015),
            "ps": at(fields[("sp", "surface", 0)]) / 100, "Ts": at(fields[("t", "surface", 0)]),
            "land": at(fields[("lsm", "surface", 0)])}


def unit(lat, lon):
    a, b = np.radians(lat), np.radians(lon)
    return np.c_[np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)]


def tropomi_near(work, lat, lon, radius_km=25.0):
    """Mean TROPOMI CO column within radius_km, from the afternoon before."""
    import h5py
    listing = urllib.request.urlopen(
        S5P + "?list-type=2&prefix=OFFL/L2__CO____/2024/09/04/").read().decode()
    points = []
    for key in re.findall(r"<Key>([^<]*CO_____20240904T(?:140741|154910|173039)_[^<]*\.nc)", listing):
        with h5py.File(fetch(S5P + key, work / key.rsplit("/", 1)[1])) as f:
            p = f["PRODUCT"]
            la, lo, c = (p[v][0] for v in (
                "latitude", "longitude", "carbonmonoxide_total_column_corrected"))
            qa = p["qa_value"][0] * 0.01
            k = (la > -36) & (la < 6) & (lo > -81) & (lo < -29) & (qa >= 0.5) & (c < 1e3)
            points.append(np.c_[la[k], lo[k], c[k] * 6.02214e19])         # mol/m2 -> 1/cm2
    points = np.vstack(points)
    tree = cKDTree(unit(points[:, 0], points[:, 1]))
    near = tree.query_ball_point(unit(lat, lon), radius_km / 6371)
    return np.array([points[b, 2].mean() if len(b) >= 10 else np.nan for b in near])


def main(work):
    path = fetch(IASI, work / "iasi.bufr")
    edges = np.linspace(0, path.stat().st_size, 33).astype(int)
    with ProcessPoolExecutor() as pool:
        parts = [x for p in pool.map(read_part, [(path, a, b) for a, b in zip(edges, edges[1:])])
                 for x in p]
    geo, rad, avhrr = (np.concatenate([p[i] for p in parts]) for i in range(3))
    nu = 645 + 0.25 * (parts[0][3] - 1)
    fields = read_gdas(work)
    met = weather_at(fields, geo[:, 0], geo[:, 1])

    # --- cloud screen: window temperature close to the forecast, and an even scene ---
    window, co_band = (nu > 895) & (nu < 965), (nu >= 2143) & (nu <= 2181)
    good = (rad[:, window] > 1e-6).all(1) & (rad[:, co_band] > 1e-5).all(1) & (geo[:, 8] == 0)
    bt = np.zeros(len(rad))
    bt[good] = brightness_temperature(rad[good][:, window], nu[window]).max(1)
    weight = avhrr[:, :, 0] / avhrr[:, :, 0].sum(1, keepdims=True)
    mean, spread = np.nan_to_num(avhrr[:, :, 9]), np.nan_to_num(avhrr[:, :, 10])   # 11 um
    average = (weight * mean).sum(1)
    uneven = np.sqrt((weight * (spread ** 2 + (mean - average[:, None]) ** 2)).sum(1)) / average
    clear = (good & (uneven < 0.006) & (np.abs(bt - met["Ts"]) < 5) & (geo[:, 2] < 35)
             & (met["ps"] > 700))
    rng = np.random.default_rng(0)
    idx = np.where(clear)[0]
    tropomi = tropomi_near(work, geo[idx, 0], geo[idx, 1])
    print(f"{len(rad)} night spectra, {len(idx)} pass the cloud screen, "
          f"{np.isfinite(tropomi).sum()} have TROPOMI nearby")
    pick = np.sort(rng.choice(np.where(np.isfinite(tropomi))[0], 2000, replace=False))
    idx, tropomi = idx[pick], tropomi[pick]

    # --- weather profiles from OUTSIDE the test region, to train the network on ---
    lat, lon = rng.uniform(-45, 30, 9000), rng.uniform(-180, 180, 9000)
    s, n, w, e = BOX
    outside = ~((lat > s - 3) & (lat < n + 3) & (lon > w - 3) & (lon < e + 3))
    train = weather_at(fields, lat[outside], lon[outside])

    small = lambda d, k=slice(None): {q: v[k].astype("f4") for q, v in d.items()}
    np.savez_compressed(
        HERE.parent / "sample" / "amazon_2024-09-05.npz",
        channels=nu[co_band], radiance=rad[idx][:, co_band].astype("f4"),
        lat=geo[idx, 0].astype("f4"), lon=geo[idx, 1].astype("f4"), vza=geo[idx, 2].astype("f4"),
        tropomi=tropomi.astype("f8"), **small(met, idx),
        **{"train_" + q: v for q, v in small(train).items()})


if __name__ == "__main__":
    folder = pathlib.Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    main(folder)
