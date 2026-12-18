"""
CARRA2 counterpart of the notebook's WRFDataLoader.

Cuts southern Alaska out of the pan-Arctic CARRA2 daily files, splits daily
precipitation into rain and snow, and takes maxima of 3-day snowfall.

    python carra2_data.py /mnt/pism-smb/terra/s4f-data/carra2 data/carra2_alaska.npz
    python carra2_data.py /mnt/pism-smb/terra/s4f-data/carra2 data/carra2_domain --domain --workers 4

--domain keeps the whole 2869 x 2869 pan-Arctic grid (about 4.3 GB of monthly
maxima for 11 years) as .npy files that every training process memory-maps.
It streams the daily files block by block, so it needs about 8 GB of memory
per worker, and reads each year twice unless --ramp is given.

Daily CARRA2 has total but not solid precipitation. Snowfall is therefore
tp * f(t2m), where f falls linearly from 1 to 0 between two temperatures. Those
are fitted to the monthly CARRA2 solid precipitation over the same years.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from notebook_utils import block_mean_tensor_vectorized

# Years with both daily precipitation and daily 2 m temperature.
YEARS = (1986, *range(2000, 2010))
# Southern Alaska, 57-64.5 N, 156-131 W, on the 2.5 km CARRA2 grid.
ROWS, COLS = slice(1913, 2580), slice(22, 570)
DX = 2500.0
# Where the Alaska window sits in the whole domain, once both are oriented by _orient.
ALASKA_ORIGIN = (2299, 289)
# 400 km boxes withheld from training: rows and columns of the 2.5 km Alaska window.
# The two overlap; each belongs to its own model.
HOLDOUTS = {
    "st_elias": (250, 410, 330, 490),  # Mt Logan, Malaspina, Hubbard, Yakutat, Bagley
    "wrangell": (180, 340, 290, 450),  # Wrangell Mountains and eastern Chugach
}


def _one(folder, pattern):
    found = sorted(folder.glob(pattern))
    if not found:
        raise FileNotFoundError(f"{folder}/{pattern}")
    return found[-1]


def _orient(a):
    """Transpose and flip so that over Alaska north is roughly up and east right (in the file, y runs west and x north)."""
    return a.swapaxes(-1, -2)[..., ::-1, ::-1].astype("float32")


def _cut(da):
    """Alaska window, oriented as by _orient."""
    return _orient(da.isel(y=ROWS, x=COLS).values)


def read_year(root, year):
    import xarray as xr

    daily, monthly = root / "daily", root / "monthly"
    with xr.open_dataset(_one(daily, f"total_precipitation*/*_{year}.nc")) as ds:
        tp, days = _cut(ds.tp), ds.valid_time.values.astype("datetime64[D]")
    with xr.open_dataset(_one(daily, f"2m_temperature/*_{year}.nc")) as ds:
        t2m, t_days = _cut(ds.t2m) - 273.15, ds.valid_time.values.astype("datetime64[D]")
    if not np.array_equal(days, t_days):
        raise ValueError(f"{year}: precipitation and temperature days differ")
    with xr.open_dataset(_one(monthly, f"time_integral_of_total_solid*/*_{year}.nc")) as ds:
        solid = _cut(ds.titspf)  # monthly mean, mm/day
    print(year, tp.shape, flush=True)
    return days, tp, t2m, solid


def snow_fraction(t2m, t_snow, t_rain):
    return np.clip((t_rain - t2m) / (t_rain - t_snow), 0, 1).astype("float32")


def monthly_mean(days, field):
    months = days.astype("datetime64[M]")
    return np.stack([field[months == m].mean(0) for m in np.unique(months)])


def extract(root, out):
    import xarray as xr

    parts = [read_year(root, year) for year in YEARS]  # netCDF4 is not thread-safe

    # Fit the rain/snow ramp on every 4th cell.
    (t_snow, t_rain), (rmse, bias, mean) = fit_ramp([(d, tp[:, ::4, ::4], t[:, ::4, ::4], s[:, ::4, ::4])
                                                     for d, tp, t, s in parts])

    days = np.concatenate([p[0] for p in parts])
    snow = np.concatenate([p[1] * snow_fraction(p[2], t_snow, t_rain) for p in parts])
    # 3-day totals, labelled by their last day; none may span a gap in the record.
    sum3 = snow[2:] + snow[1:-1] + snow[:-2]
    end = days[2:]
    ok = (days[2:] - days[:-2]) == np.timedelta64(2, "D")
    sum3, end = sum3[ok], end[ok]

    def maxima(unit):
        key = end.astype(f"datetime64[{unit}]")
        return np.unique(key), np.stack([sum3[key == k].max(0) for k in np.unique(key)])

    months, sx3_month = maxima("M")
    years, sx3_year = maxima("Y")
    with xr.open_dataset(_one(root / "static/orography", "*_2005.nc")) as ds:
        hgt, lat, lon = _cut(ds.orog), _cut(ds.latitude), _cut(ds.longitude)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, months=months.astype(str), sx3_month=sx3_month, years=years.astype(str), sx3_year=sx3_year,
             hgt=hgt, lat=lat, lon=(lon + 180) % 360 - 180, ramp=[t_snow, t_rain], ramp_fit=[rmse, bias, mean])
    print(f"{out}: {len(months)} months, {len(years)} years, {hgt.shape} cells")


def daily_years(root):
    """Years with both daily precipitation and daily 2 m temperature."""
    year = lambda pattern: {int(f.stem[-4:]) for f in (root / "daily").glob(pattern)}
    return sorted(year("total_precipitation*/*.nc") & year("2m_temperature/*.nc"))


def _blocks(root, year, days=None):
    """(days, tp, t2m in C) in blocks of the files' 37-day chunks; days selects day indices."""
    import xarray as xr

    with xr.open_dataset(_one(root / "daily", f"total_precipitation*/*_{year}.nc")) as p, \
            xr.open_dataset(_one(root / "daily", f"2m_temperature/*_{year}.nc")) as t:
        valid = p.valid_time.values.astype("datetime64[D]")
        if not np.array_equal(valid, t.valid_time.values.astype("datetime64[D]")):
            raise ValueError(f"{year}: precipitation and temperature days differ")
        index = np.arange(len(valid)) if days is None else np.asarray(days)
        for start in range(0, len(index), 37):
            i = index[start:start + 37]
            yield valid[i], p.tp.isel(time=i).values, t.t2m.isel(time=i).values - 273.15


def _ramp_sample(root, year, stride):
    """Every stride-th cell: daily tp and t2m, and the monthly solid precipitation, for fitting the ramp."""
    import xarray as xr

    parts = [(d, tp[:, ::stride, ::stride], t[:, ::stride, ::stride]) for d, tp, t in _blocks(root, year)]
    with xr.open_dataset(_one(root / "monthly", f"time_integral_of_total_solid*/*_{year}.nc")) as ds:
        solid = ds.titspf.values[:, ::stride, ::stride].astype("float32")
    print(year, "sampled", flush=True)
    return tuple(np.concatenate(x) for x in zip(*parts)) + (solid,)


def fit_ramp(parts):
    """Rain/snow ramp that best reproduces monthly solid precipitation; parts are (days, tp, t2m, solid)."""
    best = None
    for t_snow in np.arange(-3, 1.1, 0.5):
        for t_rain in np.arange(t_snow + 0.5, 5.1, 0.5):
            err = np.concatenate([(monthly_mean(d, tp * snow_fraction(t, t_snow, t_rain)) - s).ravel()
                                  for d, tp, t, s in parts])
            rmse = float(np.sqrt(np.mean(err**2)))
            if best is None or rmse < best[0]:
                best = (rmse, float(err.mean()), float(t_snow), float(t_rain))
    rmse, bias, t_snow, t_rain = best
    mean = float(np.mean([p[3].mean() for p in parts]))
    print(f"snow below {t_snow} C, rain above {t_rain} C: RMSE {rmse:.3f}, bias {bias:.3f}, mean {mean:.3f} mm/day")
    return (t_snow, t_rain), (rmse, bias, mean)


def _domain_year(root, year, previous, ramp, out, months):
    """Monthly maxima of 3-day snowfall in one year, written into out/sx3_month.npy.

    The two last days of the previous year start the record when that year is extracted too,
    so that windows ending on 1 and 2 January are counted as in the Alaska extraction.
    """
    sx3 = np.load(out / "sx3_month.npy", mmap_mode="r+")
    index = {m: i for i, m in enumerate(months)}
    tail_days, tail = np.array([], "datetime64[D]"), None
    if previous:
        import xarray as xr

        with xr.open_dataset(_one(root / "daily", f"total_precipitation*/*_{previous}.nc")) as p:
            last = len(p.valid_time)
        (tail_days, tp, t), = _blocks(root, previous, days=[last - 2, last - 1])
        tail = tp * snow_fraction(t, *ramp)
    best = {}
    for days, tp, t in _blocks(root, year):
        snow = tp * snow_fraction(t, *ramp)
        if tail is not None:
            days, snow = np.concatenate([tail_days, days]), np.concatenate([tail, snow])
        if len(days) >= 3:
            ok = (days[2:] - days[:-2]) == np.timedelta64(2, "D")
            sum3 = snow[2:] + snow[1:-1] + snow[:-2]
            key = days[2:].astype("datetime64[M]")
            for m in np.unique(key[ok]):
                block = sum3[ok & (key == m)].max(0)
                best[m] = block if m not in best else np.maximum(best[m], block)
        tail_days, tail = days[-2:], snow[-2:]
    for m, field in best.items():
        sx3[index[str(m)]] = _orient(field)
    sx3.flush()
    print(year, "done", flush=True)


def extract_domain(root, out, years=None, ramp=None, stride=16, workers=4):
    """Whole-domain monthly and annual maxima of 3-day snowfall, as .npy files in the folder out."""
    import xarray as xr

    years = sorted(years or daily_years(root))
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:  # processes: netCDF4 is not thread-safe
        if ramp is None:
            ramp, fit = fit_ramp(list(pool.map(_ramp_sample, [root] * len(years), years, [stride] * len(years))))
        else:
            fit = (np.nan, np.nan, np.nan)
        months = [str(m) for y in years for m in np.arange(f"{y}-01", f"{y + 1}-01", dtype="datetime64[M]")]
        with xr.open_dataset(_one(root / "daily", f"2m_temperature/*_{years[0]}.nc")) as ds:
            shape = ds.t2m.shape[-2:][::-1]
        sx3 = np.lib.format.open_memmap(out / "sx3_month.npy", mode="w+", dtype="float32", shape=(len(months), *shape))
        sx3[:] = np.nan
        sx3.flush()
        del sx3
        previous = [y - 1 if y - 1 in years else None for y in years]
        list(pool.map(_domain_year, [root] * len(years), years, previous, [ramp] * len(years),
                      [out] * len(years), [months] * len(years)))
    sx3 = np.load(out / "sx3_month.npy", mmap_mode="r")
    np.save(out / "sx3_year.npy", np.stack([np.nanmax(sx3[12 * i:12 * i + 12], 0) for i in range(len(years))]))
    with xr.open_dataset(_one(root / "static/orography", "*_2005.nc")) as ds:
        np.save(out / "hgt.npy", _orient(ds.orog.values))
        np.save(out / "lat.npy", _orient(ds.latitude.values))
        np.save(out / "lon.npy", (_orient(ds.longitude.values) + 180) % 360 - 180)
    json.dump({"months": months, "years": [str(y) for y in years], "ramp": list(ramp), "ramp_fit": list(fit),
               "alaska_origin": ALASKA_ORIGIN}, open(out / "meta.json", "w"), indent=1)
    print(f"{out}: {len(months)} months, {len(years)} years, {shape} cells")


class CARRA2DataLoader:
    """Same ``sample``/``pull`` interface as the notebook's WRFDataLoader.

    The split is by year, so that no test month neighbours a training month.

    kind        'month' for monthly maxima (September to May), 'year' for annual
    dx          grid spacing in m; other than 2500 resamples the fields
    """

    def __init__(self, path="data/carra2_alaska.npz", kind="month", dx=DX, swe_factor=50.0, hgt_factor=300.0,
                 test_years=(2008, 2009), train_years=None):
        data = np.load(path)
        self.swe_factor, self.hgt_factor, self.dx = swe_factor, hgt_factor, dx
        labels = data[f"{kind}s"]
        fields = torch.tensor(data[f"sx3_{kind}"], dtype=torch.float32)
        if kind == "month":
            keep = np.array([int(s[5:7]) not in (6, 7, 8) for s in labels])
            labels, fields = labels[keep], fields[torch.tensor(keep)]
        static = torch.tensor(np.stack([data["hgt"], data["lat"], data["lon"]]))
        if dx != DX:
            size = [int(n * DX / dx) for n in static.shape[-2:]]
            resample = lambda a: torch.nn.functional.interpolate(a[None], size=size, mode="bilinear", antialias=True)[0]
            fields, static = resample(fields), resample(static)
        self.hgt, self.lat, self.lon = static[0] / hgt_factor, static[1], static[2]
        test = np.array([int(s[:4]) in test_years for s in labels])
        train = ~test if train_years is None else ~test & np.array([int(s[:4]) in train_years for s in labels])
        self.labels, self.labels_test = labels[train], labels[test]
        self.rasters, self.rasters_test = (fields[torch.tensor(i)] / swe_factor for i in (train, test))
        self.h, self.w = self.hgt.shape

    def pull(self, locs, n_pix=64, test_set=False):
        """Tiles at (time index, row, column): fine snowfall, elevation, coarse snowfall."""
        rasters = self.rasters_test if test_set else self.rasters
        x = torch.stack([rasters[i, r:r + n_pix, c:c + n_pix] for i, r, c in locs])[:, None]
        h = torch.stack([self.hgt[r:r + n_pix, c:c + n_pix] for _, r, c in locs])[:, None]
        return x, h, block_mean_tensor_vectorized(x, 4)

    def depth(self, test_set=False):
        return len(self.rasters_test if test_set else self.rasters)

    def locations(self, n, n_pix=64, test_set=False, inside=None, outside=None):
        """Random tiles, optionally wholly inside one box or sharing no cell with another."""
        depth = self.depth(test_set)
        r0, r1, c0, c1 = inside or (0, self.h, 0, self.w)
        locs = []
        while len(locs) < n:
            i, r, c = np.random.randint(depth), np.random.randint(r0, r1 - n_pix + 1), np.random.randint(c0, c1 - n_pix + 1)
            if outside and r < outside[1] and r + n_pix > outside[0] and c < outside[3] and c + n_pix > outside[2]:
                continue
            locs.append((i, r, c))
        return locs

    def sample(self, n, n_pix=64, test_set=False, **where):
        return self.pull(self.locations(n, n_pix, test_set, **where), n_pix, test_set)


class CARRA2DomainLoader(CARRA2DataLoader):
    """CARRA2DataLoader for the whole domain written by extract_domain.

    The maxima stay on disk and are memory-mapped, so processes on one node share
    them through the page cache. Holdout boxes are given in Alaska-window
    coordinates, as in HOLDOUTS; ``box`` moves them into the domain.
    """

    def __init__(self, path="data/carra2_domain", kind="month", swe_factor=50.0, hgt_factor=300.0,
                 test_years=(2008, 2009), train_years=None):
        path = Path(path)
        meta = json.load(open(path / "meta.json"))
        self.swe_factor, self.hgt_factor, self.dx = swe_factor, hgt_factor, DX
        self.fields = np.load(path / f"sx3_{kind}.npy", mmap_mode="r")
        labels = np.array(meta[f"{kind}s"])
        keep = np.array([kind != "month" or int(s[5:7]) not in (6, 7, 8) for s in labels])
        year = np.array([int(s[:4]) for s in labels])
        test = keep & np.isin(year, test_years)
        train = keep & ~np.isin(year, test_years) & (True if train_years is None else np.isin(year, train_years))
        self.index, self.index_test = np.flatnonzero(train), np.flatnonzero(test)
        self.labels, self.labels_test = labels[train], labels[test]
        self.hgt = torch.from_numpy(np.load(path / "hgt.npy")) / hgt_factor
        self.lat, self.lon = (torch.from_numpy(np.load(path / f"{v}.npy")) for v in ("lat", "lon"))
        self.h, self.w = self.hgt.shape
        self.origin = tuple(meta["alaska_origin"])

    def box(self, rows_cols):
        """An Alaska-window box (r0, r1, c0, c1) in domain coordinates."""
        r0, r1, c0, c1 = rows_cols
        return r0 + self.origin[0], r1 + self.origin[0], c0 + self.origin[1], c1 + self.origin[1]

    def depth(self, test_set=False):
        return len(self.index_test if test_set else self.index)

    def pull(self, locs, n_pix=64, test_set=False):
        index = self.index_test if test_set else self.index
        x = torch.from_numpy(np.stack([self.fields[index[i], r:r + n_pix, c:c + n_pix] for i, r, c in locs]))
        x = x[:, None] / self.swe_factor
        h = torch.stack([self.hgt[r:r + n_pix, c:c + n_pix] for _, r, c in locs])[:, None]
        return x, h, block_mean_tensor_vectorized(x, 4)


class CARRA2ZarrLoader(CARRA2DomainLoader):
    """CARRA2DomainLoader for the Zarr store of carra2_prepare.py; tiles are read as needed."""

    def __init__(self, path="data/carra2.zarr", kind="month", swe_factor=50.0, hgt_factor=300.0,
                 test_years=(2008, 2009), train_years=None):
        import zarr

        root = zarr.open_group(str(path), mode="r")
        self.swe_factor, self.hgt_factor, self.dx = swe_factor, hgt_factor, 2500.0
        self.fields = root[f"sx3_{kind}"]
        labels = self._labels(path, kind)
        keep = np.array([kind != "month" or int(s[5:7]) not in (6, 7, 8) for s in labels])
        year = np.array([int(s[:4]) for s in labels])
        test = keep & np.isin(year, test_years)
        train = keep & ~np.isin(year, test_years) & (True if train_years is None else np.isin(year, train_years))
        self.index, self.index_test = np.flatnonzero(train), np.flatnonzero(test)
        self.labels, self.labels_test = labels[train], labels[test]
        self.hgt = torch.from_numpy(root["hgt"][:]) / hgt_factor
        self.lat, self.lon = torch.from_numpy(root["lat"][:]), torch.from_numpy(root["lon"][:])
        self.h, self.w = self.hgt.shape
        self.origin = tuple(root.attrs.get("alaska_origin", (0, 0)))
        self.attrs = dict(root.attrs)

    @staticmethod
    def _labels(path, kind):
        """'YYYY-MM' for months, 'YYYY' for years, decoded by xarray from the time coordinate."""
        import xarray as xr

        with xr.open_zarr(str(path), consolidated=False) as ds:
            return np.datetime_as_string(ds[kind].values, unit="M" if kind == "month" else "Y")


class CARRA2PrecipLoader(CARRA2ZarrLoader):
    """Monthly mean precipitation from carra2_prepare.py --target pr, all 12 months.

    The coarse input is the store's pr_coarse (the month as the GCM of the
    store's grid sees it), not a block mean. Fields are in mm/day divided by
    swe_factor, the name kept so checkpoints and the notebook read it as before.
    """

    def __init__(self, path, swe_factor=10.0, hgt_factor=300.0, test_years=(2008, 2009), train_years=None):
        import zarr

        root = zarr.open_group(str(path), mode="r")
        self.swe_factor, self.hgt_factor, self.dx = swe_factor, hgt_factor, DX
        self.fields, self.coarse = root["pr_month"], root["pr_coarse"]
        labels = self._labels(path, "month")
        year = np.array([int(s[:4]) for s in labels])
        test = np.isin(year, test_years)
        train = ~test & (True if train_years is None else np.isin(year, train_years))
        self.index, self.index_test = np.flatnonzero(train), np.flatnonzero(test)
        self.labels, self.labels_test = labels[train], labels[test]
        self.hgt = torch.from_numpy(root["hgt"][:]) / hgt_factor
        self.lat, self.lon = torch.from_numpy(root["lat"][:]), torch.from_numpy(root["lon"][:])
        self.h, self.w = self.hgt.shape
        self.origin = tuple(root.attrs.get("alaska_origin", (0, 0)))
        self.attrs = dict(root.attrs)

    def pull(self, locs, n_pix=64, test_set=False):
        """Tiles at (time index, row, column): fine precipitation, elevation, the GCM's view of it."""
        index = self.index_test if test_set else self.index
        cut = lambda a: torch.from_numpy(np.stack([a[index[i], r:r + n_pix, c:c + n_pix] for i, r, c in locs]))
        x, c = cut(self.fields)[:, None] / self.swe_factor, cut(self.coarse)[:, None] / self.swe_factor
        h = torch.stack([self.hgt[r:r + n_pix, c_:c_ + n_pix] for _, r, c_ in locs])[:, None]
        return x, h, c


def open_data(path, train_years=None):
    """The loader for a Zarr store, an Alaska .npz, or a folder of .npy files."""
    path = Path(path)
    if path.suffix == ".zarr":
        import zarr

        if zarr.open_group(str(path), mode="r").attrs.get("target") == "pr":
            return CARRA2PrecipLoader(path, train_years=train_years)
        return CARRA2ZarrLoader(path, train_years=train_years)
    if path.is_dir():
        return CARRA2DomainLoader(path, train_years=train_years)
    return CARRA2DataLoader(path, train_years=train_years)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="Folder with daily/, monthly/ and static/")
    parser.add_argument("out", type=Path, help="npz file, or with --domain a folder")
    parser.add_argument("--domain", action="store_true", help="whole CARRA2 domain instead of southern Alaska")
    parser.add_argument("--years", type=int, nargs="+", help="with --domain (default: every year with daily tp and t2m)")
    parser.add_argument("--ramp", type=float, nargs=2, metavar=("T_SNOW", "T_RAIN"),
                        help="with --domain: use this ramp instead of fitting one (saves a pass over the data)")
    parser.add_argument("--stride", type=int, default=16, help="with --domain: fit the ramp on every stride-th cell")
    parser.add_argument("--workers", type=int, default=4, help="with --domain: years read at once, ~8 GB each")
    args = parser.parse_args()
    if args.domain:
        extract_domain(args.root, args.out, args.years, args.ramp, args.stride, args.workers)
    else:
        extract(args.root, args.out)
