"""The same Amazon smoke seen twice by IASI: in the morning sun and the night after.

For each date D this writes amazon_day_D.npz (about 13 UTC on D, ground warming up) and
amazon_night_D.npz (about 01 UTC on D+1, ground cooled). Both are compared with the same
TROPOMI afternoon in between. Sources as in build_sample.py.

Usage: python tools/build_amazon_pair.py WORKDIR YYYYMMDD [YYYYMMDD ...]   (about 4 GB per date)
"""
import datetime as dt
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import build_sample as bs
import build_days as bd
from co_retrieval.forward import brightness_temperature

BOX = (-35, 5, -80, -30)
MAX_SPECTRA = 2000


def weather(work, when, lat, lon):
    bs.GDAS = (f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gdas.{when:%Y%m%d}/{when:%H}/atmos/"
               f"gdas.t{when:%H}z.pgrb2.1p00.")
    for old in work.glob("gdas.*"):
        old.unlink()
    return bs.weather_at(bs.read_gdas(work), lat, lon)


def spectra(work, cycle, by_day):
    """Cloud-screened IASI spectra, with weather interpolated in time to the overpass."""
    bs.BOX = BOX
    bs.SUN = (0, 75) if by_day else (95, 180)
    url = (f"https://noaa-reanalyses-pds.s3.amazonaws.com/observations/reanalysis/iasi/mtiasi/"
           f"{cycle:%Y/%m}/bufr/gdas.{cycle:%Y%m%d}.t{cycle:%H}z.mtiasi.tm00.bufr_d")
    path = bs.fetch(url, work / "iasi.bufr")
    edges = np.linspace(0, path.stat().st_size, 33).astype(int)
    with ProcessPoolExecutor() as pool:
        parts = [x for p in pool.map(bs.read_part, [(path, a, b) for a, b in zip(edges, edges[1:])])
                 for x in p]
    path.unlink()
    geo, rad, avhrr = (np.concatenate([p[i] for p in parts]) for i in range(3))
    nu = 645 + 0.25 * (parts[0][3] - 1)
    window, band = (nu > 895) & (nu < 965), (nu >= 2143) & (nu <= 2181)
    weight = avhrr[:, :, 0] / avhrr[:, :, 0].sum(1, keepdims=True)
    mean, spread = np.nan_to_num(avhrr[:, :, 9]), np.nan_to_num(avhrr[:, :, 10])
    average = (weight * mean).sum(1)
    uneven = np.sqrt((weight * (spread ** 2 + (mean - average[:, None]) ** 2)).sum(1))
    good = ((rad[:, window] > 1e-6).all(1) & (rad[:, band] > 1e-5).all(1) & (geo[:, 8] == 0)
            & (geo[:, 2] < 35) & (uneven < 0.006 * average))
    print(cycle, "spectra", len(good), "even", good.sum())
    geo, rad = geo[good], rad[good]
    time = np.array([bd.hours(dt.datetime(cycle.year, cycle.month, int(d), int(h), int(m)))
                     if d == cycle.day else
                     bd.hours(dt.datetime.combine(cycle.date() - dt.timedelta(1), dt.time(int(h), int(m))))
                     for d, h, m in geo[:, 5:8]])
    later = min(max((np.median(time) - bd.hours(cycle)) / 6, 0), 1)
    a, b = (weather(work, t, geo[:, 0], geo[:, 1]) for t in (cycle, cycle + dt.timedelta(hours=6)))
    met = {k: (1 - later) * a[k] + later * b[k] for k in a}
    bt = brightness_temperature(rad[:, window], nu[window]).max(1)
    # By day the real ground can be much warmer than a 1-degree forecast says
    k = (bt - met["Ts"] > -5) & (bt - met["Ts"] < (15 if by_day else 5)) & (met["ps"] > 700)
    out = {"lat": geo[:, 0], "lon": geo[:, 1], "vza": geo[:, 2], "sza": geo[:, 3], "said": geo[:, 4],
           "hours": time, "radiance": rad[:, band], "window_bt": bt, **met}
    print("weather weight of later analysis %.2f, clear %d" % (later, k.sum()), flush=True)
    return nu[band], {q: v[k] for q, v in out.items()}


def one_date(work, day):
    keys = [(work, k) for k in bd.listing(bs.S5P, f"OFFL/L2__CO____/{day:%Y/%m/%d}/")
            if (m := bd.re.search(r"CO_____\d{8}T(\d\d)", k)) and k.endswith(".nc")
            and 14 <= int(m.group(1)) <= 18]
    with ProcessPoolExecutor(3) as pool:
        points = np.vstack(list(pool.map(bd.tropomi_orbit, keys)))
    noon = dt.datetime.combine(day, dt.time(12))
    for name, cycle, by_day in (("day", noon, True), ("night", noon + dt.timedelta(hours=12), False)):
        channels, d = spectra(work, cycle, by_day)
        for c, q in ((3, "tropomi"), (4, "layer_height"), (5, "layer_tau")):
            d[q] = bd.nearby(points, d, 25, 12, 10, c)
        k = np.where(np.isfinite(d["tropomi"]))[0]
        k = np.sort(np.random.default_rng(0).choice(k, min(MAX_SPECTRA, len(k)), replace=False))
        small = {q: v[k].astype("f8" if q in ("hours", "tropomi") else "f4") for q, v in d.items()}
        np.savez_compressed(work / f"amazon_{name}_{day:%Y%m%d}.npz", channels=channels, **small)
        print(day, name, len(k), "above 4e18:", (d["tropomi"][k] > 4e18).sum(), flush=True)


if __name__ == "__main__":
    folder = pathlib.Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    for text in sys.argv[2:]:
        one_date(folder, dt.datetime.strptime(text, "%Y%m%d").date())
