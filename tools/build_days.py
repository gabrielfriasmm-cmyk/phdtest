"""Collects clear night IASI spectra for whole days, worldwide between 40 S and 40 N.

Same sources and cloud screen as build_sample.py, plus NUCAPS: NOAA's own operational
retrieval from CrIS, an infrared sounder like IASI (s3://noaa-nesdis-n20-pds).

Usage: python tools/build_days.py WORKDIR [--smoke | --allsky] YYYYMMDD [YYYYMMDD ...]
--allsky keeps cloudy scenes too, and writes how uneven each one is.
--smoke keeps only scenes where TROPOMI sees more than 3.5e18 molecules per cm2.
About 9 GB is downloaded per day and deleted again.
"""
import datetime as dt
import pathlib
import re
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
from scipy.spatial import cKDTree

import build_sample as bs
from co_retrieval.forward import brightness_temperature

LAT = 40.0
bs.BOX = (-LAT, LAT, -180, 180)
NUCAPS = "https://noaa-nesdis-n20-pds.s3.amazonaws.com/"
MAX_PER_DAY = 2500


def listing(base, prefix):
    keys, start = [], ""
    while True:
        text = urllib.request.urlopen(
            f"{base}?list-type=2&prefix={prefix}&start-after={start}").read().decode()
        new = re.findall(r"<Key>([^<]*)", text)
        keys += new
        if "<IsTruncated>true" not in text:
            return keys
        start = new[-1]


def hours(t):
    return (t - dt.datetime(2020, 1, 1)).total_seconds() / 3600


def iasi_cycle(work, day, cycle, all_sky=False):
    url = (f"https://noaa-reanalyses-pds.s3.amazonaws.com/observations/reanalysis/iasi/mtiasi/"
           f"{day:%Y/%m}/bufr/gdas.{day:%Y%m%d}.t{cycle:02d}z.mtiasi.tm00.bufr_d")
    path = bs.fetch(url, work / f"iasi.{cycle:02d}")
    bs.GDAS = (f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gdas.{day:%Y%m%d}/{cycle:02d}/atmos/"
               f"gdas.t{cycle:02d}z.pgrb2.1p00.")
    for old in work.glob("gdas.*"):
        old.unlink()
    fields = bs.read_gdas(work)
    edges = np.linspace(0, path.stat().st_size, 33).astype(int)
    with ProcessPoolExecutor() as pool:
        parts = [x for p in pool.map(bs.read_part, [(path, a, b) for a, b in zip(edges, edges[1:])])
                 for x in p]
    path.unlink()
    geo, rad, avhrr = (np.concatenate([p[i] for p in parts]) for i in range(3))
    nu = 645 + 0.25 * (parts[0][3] - 1)
    window, band = (nu > 895) & (nu < 965), (nu >= 2143) & (nu <= 2181)
    good = ((rad[:, window] > 1e-6).all(1) & (rad[:, band] > 1e-5).all(1) & (geo[:, 8] == 0)
            & (geo[:, 2] < 35))
    weight = avhrr[:, :, 0] / avhrr[:, :, 0].sum(1, keepdims=True)
    mean, spread = np.nan_to_num(avhrr[:, :, 9]), np.nan_to_num(avhrr[:, :, 10])
    average = (weight * mean).sum(1)
    uneven = np.sqrt((weight * (spread ** 2 + (mean - average[:, None]) ** 2)).sum(1)) / average
    good &= np.isfinite(uneven) if all_sky else uneven < 0.006
    geo, rad = geo[good], rad[good]
    met = bs.weather_at(fields, geo[:, 0], geo[:, 1])
    bt = brightness_temperature(rad[:, window], nu[window]).max(1)
    k = (all_sky | (np.abs(bt - met["Ts"]) < 5)) & (met["ps"] > 700)
    time = np.array([hours(dt.datetime(day.year, day.month, int(d), int(h), int(m)))
                     if d == day.day else
                     hours(dt.datetime.combine(day - dt.timedelta(1), dt.time(int(h), int(m))))
                     for d, h, m in geo[:, 5:8]])
    out = {"lat": geo[:, 0], "lon": geo[:, 1], "vza": geo[:, 2], "said": geo[:, 4], "hours": time,
           "radiance": rad[:, band], "window_bt": bt, **met}
    if all_sky:
        out["uneven"] = uneven[good]
    print(day, cycle, "clear:", k.sum(), flush=True)
    return nu[band], {q: v[k] for q, v in out.items()}


def tropomi_orbit(job):
    import h5py
    work, key = job
    path = bs.fetch(bs.S5P + key, work / key.rsplit("/", 1)[1])
    with h5py.File(path) as f:
        p = f["PRODUCT"]
        la, lo, c = (p[v][0] for v in ("latitude", "longitude",
                                       "carbonmonoxide_total_column_corrected"))
        qa = p["qa_value"][0] * 0.01
        extra = p["SUPPORT_DATA/DETAILED_RESULTS"]
        height, tau = (extra[v][0] for v in ("height_scattering_layer",
                                             "scattering_optical_thickness_SWIR"))
    path.unlink()
    k = (np.abs(la) < LAT + 1) & (qa >= 0.5) & (c < 1e3)
    t0, t1 = (hours(dt.datetime.strptime(s, "%Y%m%dT%H%M%S"))
              for s in re.search(r"CO_____(\w{15})_(\w{15})", key).groups())
    return np.c_[la[k], lo[k], np.full(k.sum(), (t0 + t1) / 2), c[k] * 6.02214e19,
                 height[k], tau[k]].astype("f8")


def nucaps_file(job):
    import h5py
    work, key = job
    path = work / key.rsplit("/", 1)[1]
    urllib.request.urlretrieve(NUCAPS + key, path)
    with h5py.File(path) as f:
        la, lo = f["Latitude"][:], f["Longitude"][:]
        t = f["Time"][:] / 3.6e6 - (dt.datetime(2020, 1, 1) - dt.datetime(1970, 1, 1)).days * 24
        co, p, ps = f["CO"][:], f["Pressure"][:], f["Surface_Pressure"][:]
        ok = f["Quality_Flag"][:] == 0
        dofs = np.trace(np.where(np.abs(f["CO_AK"][:]) < 5, f["CO_AK"][:], 0), axis1=1, axis2=2)
    path.unlink()
    # Sum the layers above the ground; the lowest one counts only for its part above ground.
    top = np.c_[np.zeros(len(p)), p[:, :-1]]
    part = np.clip((ps[:, None] - top) / (p - top), 0, 1)
    col = np.where(co > 0, co * part, 0).sum(1)
    local = (t + lo / 15) % 24
    k = ok & (np.abs(la) < LAT + 1) & ((local < 4) | (local > 22)) & (ps > 0)
    return np.c_[la, lo, t, col, dofs][k]


def nearby(points, d, radius_km, max_hours, need, column=3):
    """Average of `points` (lat, lon, hours, value...) near each sounding in space and time."""
    tree = cKDTree(bs.unit(points[:, 0], points[:, 1]))
    out = np.full(len(d["lat"]), np.nan)
    for i, b in enumerate(tree.query_ball_point(bs.unit(d["lat"], d["lon"]), radius_km / 6371)):
        b = np.array(b, int)
        b = b[np.abs(points[b, 2] - d["hours"][i]) < max_hours] if len(b) else b
        if len(b) >= need:
            out[i] = points[b, column].mean()
    return out


def one_day(work, day, kind="day"):
    rng = np.random.default_rng(int(f"{day:%Y%m%d}"))
    cycles = [iasi_cycle(work, day, c, kind == "allsky") for c in (0, 6, 12, 18)]
    channels = cycles[0][0]
    d = {q: np.concatenate([c[1][q] for c in cycles]) for q in cycles[0][1]}
    orbits = []
    for date in (day - dt.timedelta(1), day, day + dt.timedelta(1)):
        for key in listing(bs.S5P, f"OFFL/L2__CO____/{date:%Y/%m/%d}/"):
            m = re.search(r"CO_____(\w{15})_.*\.nc$", key)
            if m:
                t = hours(dt.datetime.strptime(m.group(1), "%Y%m%dT%H%M%S")) + 0.8
                if d["hours"].min() - 12 < t < d["hours"].max() + 12:
                    orbits.append((work, key))
    with ProcessPoolExecutor(4) as pool:
        points = np.vstack(list(pool.map(tropomi_orbit, orbits)))
    # column, height of the scattering layer (m) and its optical thickness
    for c, q in ((3, "tropomi"), (4, "layer_height"), (5, "layer_tau")):
        d[q] = nearby(points, d, 25, 12, 10, c)
    d["nucaps"], d["nucaps_dofs"] = np.full((2, len(d["lat"])), np.nan)
    files = listing(NUCAPS, f"NUCAPS-EDR/{day:%Y/%m/%d}/")
    if files:
        with ThreadPoolExecutor(16) as pool:
            data = []
            for block in pool.map(lambda k: _try(nucaps_file, (work, k)), files):
                data.append(block)
        pts = np.vstack([b for b in data if b is not None])
        d["nucaps"], d["nucaps_dofs"] = (nearby(pts, d, 50, 8, 1, c) for c in (3, 4))
    k = np.where(np.isfinite(d["tropomi"]) & (d["tropomi"] > (3.5e18 if kind == "smoke" else 0)))[0]
    print(day, "with TROPOMI:", len(k), "with NUCAPS too:", np.isfinite(d["nucaps"][k]).sum())
    k = np.sort(rng.choice(k, min(MAX_PER_DAY, len(k)), replace=False))
    small = {q: v[k].astype("f8" if q in ("hours", "tropomi", "nucaps") else "f4") for q, v in d.items()}
    np.savez_compressed(work / f"{kind}_{day:%Y%m%d}.npz", channels=channels, **small)


def _try(function, job):
    try:
        return function(job)
    except OSError as error:
        print("skipped", job[1].rsplit("/", 1)[1], error)


if __name__ == "__main__":
    folder = pathlib.Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    kind = "smoke" if "--smoke" in sys.argv else "allsky" if "--allsky" in sys.argv else "day"
    for text in (a for a in sys.argv[2:] if not a.startswith("--")):
        one_day(folder, dt.datetime.strptime(text, "%Y%m%d").date(), kind)
