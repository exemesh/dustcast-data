"""Dustcast data job.

Fetches the Copernicus CAMS global forecast for West Africa and writes two
small files the Dustcast backend reads: out/latest.json and out/latest.bin.

Rules this job keeps, from the Atmosphere Data Store notice of 6 Oct 2026:
requests are sent one after the other, never in parallel, and each one uses
only names and values that the dataset's own download form offers.
"""
import datetime as dt
import json
import os
import struct
import sys
import urllib.request

import numpy as np

DATASET = "cams-global-atmospheric-composition-forecasts"
ADS_URL = "https://ads.atmosphere.copernicus.eu/api"
META_URL = "https://raw.githubusercontent.com/exemesh/dustcast-data/data/latest.json"
BIN_URL = "https://raw.githubusercontent.com/exemesh/dustcast-data/data/latest.bin"
HISTORY_HOURS = 24  # hours kept from the file before, so a 24 hour average is always possible

AREA = [28, -20, 0, 20]  # north, west, south, east
STEP_HOURS = 1  # a reading for every hour
LEADS = [str(h) for h in range(0, 121, STEP_HOURS)]
MIN_AGE_HOURS = 11  # a run is asked for only this long after its start time

SURFACE_VARS = ["particulate_matter_2.5um", "particulate_matter_10um", "surface_pressure", "2m_temperature"]
LEVEL_VARS = [
    "dust_aerosol_0.03-0.55um_mixing_ratio",
    "dust_aerosol_0.55-0.9um_mixing_ratio",
    "dust_aerosol_0.9-20um_mixing_ratio",
]
# GRIB parameter numbers, which do not change, mapped to short names used here.
PARAMS = {210073: "pm25", 210074: "pm10", 134: "sp", 167: "t2", 210004: "d1", 210005: "d2", 210006: "d3"}
R_DRY = 287.05  # J per kg per K
FORMAT = 2  # latest.bin starts with a 32 byte header that says which forecast it holds


def pick_run(now):
    """Newest 00 or 12 UTC run that is at least MIN_AGE_HOURS old."""
    base = now.replace(minute=0, second=0, microsecond=0)
    for back in range(0, 4):
        day = (base - dt.timedelta(days=back)).date()
        for hour in (12, 0):
            run = dt.datetime(day.year, day.month, day.day, hour, tzinfo=dt.timezone.utc)
            if now - run >= dt.timedelta(hours=MIN_AGE_HOURS):
                return run
    raise RuntimeError("no run found")


def published_run():
    """The run already on the data branch, or None if it is missing or in an older file layout."""
    try:
        with urllib.request.urlopen(META_URL, timeout=20) as r:
            meta = json.load(r)
        return meta.get("run") if meta.get("format") == FORMAT else None
    except Exception:
        return None


def request_for(run, variables, level=None):
    day = run.strftime("%Y-%m-%d")
    req = {
        "variable": variables,
        "date": [day + "/" + day],
        "time": [run.strftime("%H:00")],
        "leadtime_hour": LEADS,
        "type": ["forecast"],
        "data_format": "grib",
        "area": AREA,
    }
    if level:
        req["model_level"] = [level]
    return req


def read_grib(path):
    """Returns ({name: {lead hour: 2D array, north to south}}, grid)."""
    import eccodes as ec

    fields, grid = {}, None
    with open(path, "rb") as f:
        while True:
            gid = ec.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                name = PARAMS.get(ec.codes_get(gid, "paramId"))
                if not name:
                    continue
                ec.codes_set(gid, "stepUnits", "h")
                lead = int(ec.codes_get(gid, "endStep"))
                ni, nj = ec.codes_get(gid, "Ni"), ec.codes_get(gid, "Nj")
                vals = ec.codes_get_values(gid).reshape(nj, ni)
                lat0 = ec.codes_get(gid, "latitudeOfFirstGridPointInDegrees")
                lon0 = ec.codes_get(gid, "longitudeOfFirstGridPointInDegrees")
                dlat = ec.codes_get(gid, "jDirectionIncrementInDegrees")
                dlon = ec.codes_get(gid, "iDirectionIncrementInDegrees")
                if ec.codes_get(gid, "jScansPositively"):
                    vals = vals[::-1]
                    lat0 = ec.codes_get(gid, "latitudeOfLastGridPointInDegrees")
                if ec.codes_get(gid, "iScansNegatively"):
                    raise RuntimeError("unexpected west to east order")
                if lon0 > 180:
                    lon0 -= 360
                g = (round(lat0, 4), round(lon0, 4), round(dlat, 4), round(dlon, 4), nj, ni)
                if grid is None:
                    grid = g
                elif g != grid:
                    raise RuntimeError("grids differ: %s and %s" % (grid, g))
                fields.setdefault(name, {})[lead] = vals
            finally:
                ec.codes_release(gid)
    return fields, grid


def build(surface, levels, grid_a, grid_b):
    if grid_a != grid_b:
        raise RuntimeError("surface and level grids differ: %s and %s" % (grid_a, grid_b))
    leads = [int(h) for h in LEADS]
    need = {"pm25": surface, "pm10": surface, "sp": surface, "t2": surface, "d1": levels, "d2": levels, "d3": levels}
    for name, src in need.items():
        missing = [h for h in leads if h not in src.get(name, {})]
        if missing:
            raise RuntimeError("%s is missing lead hours %s" % (name, missing[:6]))
    out = {"dust": [], "pm10": [], "pm25": []}
    for h in leads:
        rho = surface["sp"][h] / (R_DRY * surface["t2"][h])  # kg of air per cubic metre
        dust = (levels["d1"][h] + levels["d2"][h] + levels["d3"][h]) * rho * 1e9
        out["dust"].append(dust)
        out["pm10"].append(surface["pm10"][h] * 1e9)
        out["pm25"].append(surface["pm25"][h] * 1e9)
    cube = np.stack([np.stack(out[v]) for v in ("dust", "pm10", "pm25")])  # var, step, lat, lon
    if not np.isfinite(cube).all():
        raise RuntimeError("some values are not numbers")
    if cube.min() < -1 or cube.max() > 60000:
        raise RuntimeError("values out of range: %.1f to %.1f" % (cube.min(), cube.max()))
    if float(np.median(cube[1])) <= 0:
        raise RuntimeError("PM10 is zero almost everywhere, which cannot be right")
    return np.clip(np.rint(cube), 0, 65535).astype("<u2")


def with_history(cube, grid, run):
    """Puts up to HISTORY_HOURS of readings from the file already published in front of the new ones.

    Returns (cube, hours added). Any problem with the old file means no history, never a failed run.
    """
    try:
        with urllib.request.urlopen(BIN_URL, timeout=60) as r:
            old = r.read()
        magic, start, step_h, steps, nlat, nlon, lat0, lon0, dlat, dlon = struct.unpack("<4sIHHHHffff", old[:32])
        if magic != b"DC02" or step_h != STEP_HOURS:
            return cube, 0
        if (nlat, nlon) != (grid[4], grid[5]) or abs(lat0 - grid[0]) > 0.01 or abs(lon0 - grid[1]) > 0.01:
            return cube, 0
        if len(old) != 32 + 3 * steps * nlat * nlon * 2:
            return cube, 0
        prev = np.frombuffer(old, dtype="<u2", offset=32).reshape(3, steps, nlat, nlon)
        new_start = int(run.timestamp())
        first = (new_start - HISTORY_HOURS * 3600 - start) // (STEP_HOURS * 3600)
        last = (new_start - start) // (STEP_HOURS * 3600)  # one past the newest hour wanted
        if (new_start - start) % (STEP_HOURS * 3600) or last <= 0 or last > steps:
            return cube, 0
        first = max(first, 0)
        hist = prev[:, first:last]
        return np.concatenate([hist, cube], axis=1), hist.shape[1]
    except Exception as e:
        print("No history added:", e)
        return cube, 0


def write(cube, grid, run, outdir, history=0):
    lat0, lon0, dlat, dlon, nlat, nlon = grid
    start = run - dt.timedelta(hours=history * STEP_HOURS)
    os.makedirs(outdir, exist_ok=True)
    # Header, little endian: "DC02", time of the first reading in seconds since 1970, hours per step,
    # steps, rows, columns, then first latitude, first longitude and the two grid steps.
    header = struct.pack("<4sIHHHHffff", b"DC02", int(start.timestamp()), STEP_HOURS, int(cube.shape[1]), nlat, nlon,
                         lat0, lon0, -abs(dlat), abs(dlon))
    assert len(header) == 32
    with open(os.path.join(outdir, "latest.bin"), "wb") as f:
        f.write(header)
        f.write(cube.tobytes())
    meta = {
        "format": FORMAT,
        "headerBytes": 32,
        "run": run.strftime("%Y-%m-%dT%H:00Z"),
        "start": start.strftime("%Y-%m-%dT%H:00Z"),
        "historyHours": history * STEP_HOURS,
        "made": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "stepHours": STEP_HOURS,
        "steps": int(cube.shape[1]),
        "vars": ["dust", "pm10", "pm25"],
        "unit": "micrograms per cubic metre, whole numbers, unsigned 16 bit little endian",
        "order": "var, step, lat, lon",
        "lat0": lat0, "lon0": lon0, "dlat": -abs(dlat), "dlon": abs(dlon), "nlat": nlat, "nlon": nlon,
        "bytes": int(cube.nbytes) + 32,
        "credit": "Generated using Copernicus Atmosphere Monitoring Service information.",
    }
    with open(os.path.join(outdir, "latest.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def main():
    now = dt.datetime.now(dt.timezone.utc)
    run = pick_run(now)
    label = run.strftime("%Y-%m-%dT%H:00Z")
    if published_run() == label and not os.environ.get("FORCE"):
        print("Run %s is already published. Nothing to do." % label)
        return 0
    key = os.environ.get("ADS_KEY", "").strip()
    if not key:
        print("ADS_KEY is not set. Add it as a repository secret.")
        return 2
    import cdsapi

    client = cdsapi.Client(url=ADS_URL, key=key)
    os.makedirs("work", exist_ok=True)
    print("Asking for run", label)
    client.retrieve(DATASET, request_for(run, SURFACE_VARS), "work/surface.grib")
    client.retrieve(DATASET, request_for(run, LEVEL_VARS, level="137"), "work/levels.grib")
    surface, ga = read_grib("work/surface.grib")
    levels, gb = read_grib("work/levels.grib")
    cube = build(surface, levels, ga, gb)
    cube, history = with_history(cube, ga, run)
    meta = write(cube, ga, run, "out", history)
    mid = cube[:, history]
    print("Published", json.dumps(meta))
    print("First step medians: dust %d, pm10 %d, pm25 %d" % tuple(int(np.median(m)) for m in mid))
    return 0


if __name__ == "__main__":
    sys.exit(main())
