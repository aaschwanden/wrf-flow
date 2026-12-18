"""
GCM grids on the CARRA2 grid: read GCM files (local or s3://), put a GCM's
regular lat-lon cells over the 2.5 km CARRA2 cells, and find which calendar
month each of a GCM file's 12 time steps is.

A CARRA2 field is made to look like what a GCM sees in two steps: each GCM
cell gets the mean of the CARRA2 cells inside it (``Coarsener``), and that
is interpolated bilinearly back to every 2.5 km cell (``Interpolator``). A GCM
field takes only the second step, so in training and in downscaling the model
gets the same kind of coarse input.
"""

import io

import numpy as np
import xarray as xr

# With months counted from January = 0 at mid-month, the annual harmonic of the
# mean 2 m temperature over 45-75 N peaks at 6.19-6.37 in all 29 runs of
# AWI-CM-1-1-MR, CESM1-WACCM-SC, CNRM-CM6-1, CanESM5, HadGEM3-GC31-MM and
# IPSL-CM6A-LR in kitp_forcing_raw, by their time bounds; CESM2's peak at 7.3-7.4
# by its bounds is a month off, half a month past the rounding margin.
BAND_PEAK = 6.3
BAND = (45.0, 75.0)


def open_nc(path):
    """An xarray Dataset from a local path or s3://bucket/key (AWS_PROFILE picks the credentials), times undecoded."""
    path = str(path)
    if path.startswith("s3://"):
        import s3fs

        raw = s3fs.S3FileSystem().cat(path[5:])
        engine = "scipy" if raw[:3] == b"CDF" else "h5netcdf"
        return xr.open_dataset(io.BytesIO(raw), engine=engine, decode_times=False).load()
    return xr.open_dataset(path, decode_times=False).load()


def glob(pattern):
    """Paths matching a local or s3:// glob pattern, sorted."""
    pattern = str(pattern)
    if pattern.startswith("s3://"):
        import s3fs

        return sorted("s3://" + p for p in s3fs.S3FileSystem().glob(pattern[5:]))
    import glob as g

    return sorted(g.glob(pattern))


def _edges(centers, bounds=None, periodic=False):
    """Cell edges from bounds if given, else halfway between centers."""
    if bounds is not None:
        b = np.asarray(bounds, float)
        return np.append(b[:, 0], b[-1, 1])
    c = np.asarray(centers, float)
    mid = (c[1:] + c[:-1]) / 2
    if periodic:
        step = c[1] - c[0]
        return np.concatenate([[c[0] - step / 2], mid, [c[-1] + step / 2]])
    return np.concatenate([[max(c[0] - (c[1] - c[0]) / 2, -90)], mid, [min(c[-1] + (c[-1] - c[-2]) / 2, 90)]])


class Grid:
    """A GCM's regular lat-lon grid: 1-D cell centers (lat ascending, lon in [0, 360)) and their edges."""

    def __init__(self, ds):
        lat, lon = ds["lat"].values.astype(float), ds["lon"].values.astype(float) % 360
        if lat[0] > lat[-1]:
            raise ValueError("expected latitudes ascending")
        if np.any(np.diff(lon) <= 0):
            raise ValueError("expected longitudes increasing from 0 to 360")
        self.lat, self.lon = lat, lon
        self.lat_edges = _edges(lat, ds["lat_bnds"].values if "lat_bnds" in ds else None)
        # Edges as stored (they may start below 0, for a cell centered on 0 E), increasing over one turn.
        self.lon_edges = _edges(lon, ds["lon_bnds"].values if "lon_bnds" in ds else None, periodic=True)
        if np.any(np.diff(self.lon_edges) <= 0) or not np.isclose(self.lon_edges[-1] - self.lon_edges[0], 360):
            raise ValueError("expected longitude bounds increasing over 360 degrees")
        self.shape = (len(lat), len(lon))

    @classmethod
    def from_file(cls, path):
        return cls(open_nc(path))

    def describe(self):
        return f"{self.shape[0]} x {self.shape[1]} cells, {np.diff(self.lat).mean():.2f} x {np.diff(self.lon).mean():.2f} deg"


class Coarsener:
    """Means of a 2.5 km field over the GCM cells it covers; cells it does not touch are NaN."""

    def __init__(self, grid, lat, lon):
        lon = np.asarray(lon, float) % 360
        j = np.clip(np.searchsorted(grid.lat_edges, lat, side="right") - 1, 0, grid.shape[0] - 1)
        lon = (lon - grid.lon_edges[0]) % 360 + grid.lon_edges[0]  # into the edges' own turn
        i = np.clip(np.searchsorted(grid.lon_edges, lon, side="right") - 1, 0, grid.shape[1] - 1)
        self.cell = (j * grid.shape[1] + i).ravel()
        self.size = grid.shape[0] * grid.shape[1]
        self.count = np.bincount(self.cell, minlength=self.size)
        self.grid = grid

    def __call__(self, field):
        """(GCM-shaped means, covered mask); NaN cells of field are left out of the means."""
        v = np.asarray(field, float).ravel()
        ok = np.isfinite(v)
        total = np.bincount(self.cell[ok], v[ok], minlength=self.size)
        n = np.bincount(self.cell[ok], minlength=self.size)
        mean = np.where(n > 0, total / np.maximum(n, 1), np.nan)
        return mean.reshape(self.grid.shape), (n > 0).reshape(self.grid.shape)


class Interpolator:
    """Bilinear interpolation between GCM cell centers to 2.5 km cells, periodic in longitude.

    Cells without a value (NaN, e.g. outside the CARRA2 domain) are left out and
    the other weights renormalised, so a domain's edge does not drag values to zero.
    """

    def __init__(self, grid, lat, lon):
        self.shape = np.shape(lat)
        lat, lon = np.asarray(lat, float).ravel(), np.asarray(lon, float).ravel() % 360
        glat, glon = grid.lat, grid.lon
        j = np.clip(np.searchsorted(glat, lat) - 1, 0, len(glat) - 2)
        wy = np.clip((lat - glat[j]) / (glat[j + 1] - glat[j]), 0, 1)
        ext = np.append(glon, glon[0] + 360)
        lon = np.where(lon < glon[0], lon + 360, lon)
        i = np.clip(np.searchsorted(ext, lon) - 1, 0, len(glon) - 1)
        wx = np.clip((lon - ext[i]) / (ext[i + 1] - ext[i]), 0, 1)
        i1 = (i + 1) % len(glon)
        n = len(glon)
        self.index = np.stack([j * n + i, j * n + i1, (j + 1) * n + i, (j + 1) * n + i1]).astype(np.int64)
        self.weight = np.stack([(1 - wy) * (1 - wx), (1 - wy) * wx, wy * (1 - wx), wy * wx]).astype(np.float32)

    def __call__(self, values):
        v = np.asarray(values, np.float32).ravel()[self.index]
        ok = np.isfinite(v)
        w = np.where(ok, self.weight, 0)
        den = w.sum(0)
        out = np.where(den > 0, (w * np.where(ok, v, 0)).sum(0) / np.maximum(den, 1e-12), np.nan)
        return out.reshape(self.shape).astype(np.float32)


def gcm_like(field, coarsener, interpolator):
    """A 2.5 km field as a GCM on that grid would see it, back on the 2.5 km grid."""
    mean, _ = coarsener(field)
    return interpolator(mean)


# Calendar months of a GCM file's time steps

def bounds_months(ds):
    """Calendar months (1-12) of each time step from its time bounds' midpoints, or None if undecodable."""
    import cftime

    name = next((k for k in ("time_bnds", "time_bounds") if k in ds), None)
    if name is None:
        return None
    attrs, tattrs = ds[name].attrs, ds["time"].attrs
    units = attrs.get("units") or tattrs.get("units")
    calendar = attrs.get("calendar") or tattrs.get("calendar", "standard")
    if not units:
        return None
    mid = ds[name].values.astype(float).mean(1)
    return np.array([d.month for d in cftime.num2date(mid, units, calendar)])


def temperature_months(tas):
    """Calendar months (1-12) of 12 consecutive monthly means of 2 m temperature, from when 45-75 N is warmest."""
    lat = tas["lat"]
    band = tas.where((lat > BAND[0]) & (lat < BAND[1])).weighted(np.cos(np.deg2rad(lat))).mean(("lat", "lon")).values
    if len(band) != 12:
        raise ValueError(f"expected 12 monthly means, got {len(band)}")
    k = np.arange(12)
    peak = (-np.angle(np.sum(band * np.exp(-2j * np.pi * k / 12))) * 12 / (2 * np.pi)) % 12
    start = int(np.round(BAND_PEAK - peak)) % 12  # calendar index (January = 0) of the first step
    return (start + k) % 12 + 1, peak


def calendar_months(pr_ds, tas_ds=None, log=print):
    """Calendar months of the time steps of a 12-step file.

    The months come from the 2 m temperature of the same run when given, and
    from the time bounds otherwise. Time labels and bounds in these files are
    not always right (CESM2's say January and December where the data begin in
    November), so a disagreement is reported and temperature wins.
    """
    from_bounds = bounds_months(pr_ds)
    if tas_ds is None:
        if from_bounds is None:
            raise ValueError("no time bounds and no temperature to tell the months")
        log(f"    months from time bounds (no temperature to check them): {from_bounds.tolist()}")
        return from_bounds, "time bounds"
    from_tas, peak = temperature_months(tas_ds["tas"])
    tas_bounds = bounds_months(tas_ds)
    if from_bounds is not None and tas_bounds is not None and not np.array_equal(from_bounds, tas_bounds):
        raise ValueError(f"precipitation and temperature have different time bounds: {from_bounds} vs {tas_bounds}")
    if from_bounds is not None and not np.array_equal(from_bounds, from_tas):
        log(f"    WARNING: time bounds say months {from_bounds.tolist()}, but temperature (45-75 N peaking at "
            f"step {peak:.2f}) says {from_tas.tolist()}; using temperature")
    else:
        log(f"    months {from_tas.tolist()} (time bounds and temperature agree)")
    return from_tas, "2 m temperature seasonal cycle"


def to_mm_per_day(da):
    """Precipitation flux in kg m-2 s-1 or m/s as mm/day."""
    units = da.attrs.get("units", "").replace(" ", "")
    if units in ("kgm-2s-1", "kg/m2/s", "kgm**-2s**-1", "mm/s"):
        return da * 86400.0
    if units in ("m/s", "ms-1", "m s-1".replace(" ", "")):
        return da * 86400.0 * 1000.0
    raise ValueError(f"unknown precipitation units {da.attrs.get('units')!r}")
