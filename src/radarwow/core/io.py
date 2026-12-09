"""Open any supported radar file as an ``xarray.DataTree`` with canonical moment names.

Uses xradar for standard formats (NEXRAD Level II, ODIM HDF5, CfRadial 1/2, IRIS,
Rainbow, GAMIC, UF, ...) and adds adapters for IMD's IRIS-exported FSL netCDF
(one sweep per file) and ISRO's MOSDAC DWR "L2B" netCDF, which xradar does not read.
"""

from __future__ import annotations

import gzip
import os
import shutil
from pathlib import Path

import numpy as np
import xarray as xr
import xradar as xd

from .bands import Band, band_from_frequency, band_from_wavelength
from .moments import standardize
from .noise import mask_nexrad_codes

OPENERS = {
    "nexrad": xd.io.open_nexradlevel2_datatree,
    "odim": xd.io.open_odim_datatree,
    "cfradial1": xd.io.open_cfradial1_datatree,
    "cfradial2": xd.io.open_cfradial2_datatree,
    "iris": xd.io.open_iris_datatree,
    "rainbow": xd.io.open_rainbow_datatree,
    "gamic": xd.io.open_gamic_datatree,
    "uf": xd.io.open_uf_datatree,
}


def _gunzip(path: str) -> str:
    out = path[:-3]
    if not os.path.exists(out):
        with gzip.open(path) as fi, open(out, "wb") as fo:
            shutil.copyfileobj(fi, fo)
    return out


def detect_format(path: str) -> str:
    p = path.lower()
    with open(path, "rb") as f:
        head = f.read(16)
    if head[:4] == b"AR2V" or head[:8] == b"ARCHIVE2":
        return "nexrad"
    if head[:8] == b"\x89HDF\r\n\x1a\n":
        return "odim" if not p.endswith((".nc", ".cdf")) else "cfradial1"
    if head[:3] == b"CDF" or p.endswith((".nc", ".cdf")):
        with xr.open_dataset(path, decode_times=False) as ds:
            if "radialAzim" in ds and "gateSize" in ds:
                return "imd_fsl"
            if "PolType" in ds.variables and ds.attrs.get("institution") == "ISRO":
                return "isro_dwr"
            if "sweep_start_ray_index" in ds.variables:
                return "cfradial1"
        return "cfradial2"
    if p.endswith(".vol"):
        return "rainbow"
    if p.endswith(".uf"):
        return "uf"
    return "iris"


def open_imd_fsl(paths) -> xr.DataTree:
    """IMD IRIS->netCDF (FSL convention): one file per sweep with T, Z, V, W, ZDR, HCLASS."""
    paths = sorted(paths) if not isinstance(paths, (str, os.PathLike)) else [paths]
    sweeps, meta = [], None
    for path in paths:
        with xr.open_dataset(path) as raw:
            raw = raw.load()
        rng = float(raw["firstGateRange"]) + np.arange(raw.sizes["bin"]) * float(raw["gateSize"])
        moments = [v for v in ("T", "Z", "V", "W", "ZDR", "HCLASS") if v in raw]
        ds = xr.Dataset(
            {m: (("azimuth", "range"), raw[m].values.astype("float32")) for m in moments},
            coords={"azimuth": ("azimuth", raw["radialAzim"].values.astype("float64")),
                    "range": ("range", rng),
                    "elevation": ("azimuth", raw["radialElev"].values.astype("float64")),
                    "time": ("azimuth", raw["radialTime"].values)},
        ).sortby("azimuth")
        ds["sweep_fixed_angle"] = float(raw["elevationAngle"])
        ds["sweep_mode"] = "azimuth_surveillance"
        sweeps.append((float(raw["elevationAngle"]), ds))
        meta = raw
    sweeps.sort(key=lambda t: t[0])
    tree = {"/": xr.Dataset(attrs={"source": "IMD IRIS netCDF (FSL)", "instrument_name": "IMD DWR"})}
    tree["/"]["latitude"] = float(meta["siteLat"])
    tree["/"]["longitude"] = float(meta["siteLon"])
    tree["/"]["altitude"] = float(meta["siteAlt"])
    for i, (_, ds) in enumerate(sweeps):
        ds = ds.assign_coords(latitude=float(meta["siteLat"]), longitude=float(meta["siteLon"]),
                              altitude=float(meta["siteAlt"]))
        tree[f"sweep_{i}"] = ds
    dt = xr.DataTree.from_dict(tree)
    dt.attrs["wavelength_m"] = float(meta["waveLength"]) / 100.0  # file stores cm
    return dt


ISRO_WAVELENGTH_M = {"C": 0.0533, "S": 0.107}  # nominal: the files give the band in the title, not the frequency


def open_isro_dwr(path) -> xr.DataTree:
    """ISRO Doppler weather radar volume as distributed by MOSDAC (``*_L2B_STD.nc``, e.g. TERLS Thumba C band).

    The files are CfRadial-like but break three conventions, so xradar cannot open them: the time units are a
    literal placeholder ("seconds since yyyy-mm-ddThh:mm:ssZ"; the real start is in ``time_coverage_start``, written
    without zero padding, e.g. "2026-11-27T6:0:28Z"), and ``sweep_start_ray_index`` / ``sweep_end_ray_index`` are all
    zero. Sweeps are therefore taken from the ray elevations (each ray goes to the nearest ``fixed_angle``).

    ZDR: raw value 216 (6.8 dB) is a flag and is set missing. In TERLS files of October 2026 ZDR in light rain is
    near -3 dB (an offset of about -3.2 dB) and is clipped at the encoding floor of -4 dB, so it is not usable for
    quantitative work without recalibration."""
    import re

    import netCDF4
    import pandas as pd

    with netCDF4.Dataset(str(path)) as f:
        f.set_auto_maskandscale(True)
        chars = np.ma.filled(f["time_coverage_start"][:], b"")
        start = b"".join(np.atleast_1d(chars)).decode(errors="ignore").strip("\x00 ")
        y, mo, d, h, mi, s = map(int, re.findall(r"\d+", start)[:6])
        t0 = pd.Timestamp(year=y, month=mo, day=d, hour=h, minute=mi, second=s)
        secs = np.asarray(f["time"][:], dtype="float64")
        az = np.asarray(f["azimuth"][:], dtype="float64")
        el = np.asarray(f["elevation"][:], dtype="float64")
        rng = np.asarray(f["range"][:], dtype="float64")
        fixed = np.asarray(f["fixed_angle"][:], dtype="float64")
        moments = {m: np.ma.filled(f[m][:].astype("float32"), np.nan) for m in ("DBZ", "VEL", "WIDTH", "ZDR", "PHIDP", "RHOHV")
                   if m in f.variables}
        lat, lon, alt = float(f["latitude"][:]), float(f["longitude"][:]), float(f["altitude"][:])
        title = getattr(f, "title", "")
    if "ZDR" in moments:  # raw 216 (6.8 dB) is a flag, not a measurement: a third of the gates in weak and heavy echo
        moments["ZDR"][np.isclose(moments["ZDR"], 6.8, atol=1e-3)] = np.nan
    band = "S" if title.upper().startswith("S") else "C"
    sweep_of_ray = np.argmin(np.abs(el[:, None] - fixed[None, :]), axis=1)
    times = t0 + pd.to_timedelta(secs, unit="s")
    tree = {"/": xr.Dataset({"latitude": lat, "longitude": lon, "altitude": alt},
                            attrs={"source": "ISRO DWR netCDF (MOSDAC L2B)", "instrument_name": title or "ISRO DWR",
                                   "time_coverage_start": str(t0)})}
    for i, ang in enumerate(fixed):
        k = np.flatnonzero(sweep_of_ray == i)
        ds = xr.Dataset({m: (("azimuth", "range"), v[k]) for m, v in moments.items()},
                        coords={"azimuth": ("azimuth", az[k]), "range": ("range", rng),
                                "elevation": ("azimuth", el[k]), "time": ("azimuth", times.values[k])})
        ds = ds.sortby("azimuth").assign_coords(latitude=lat, longitude=lon, altitude=alt)
        ds["sweep_fixed_angle"] = float(ang)
        ds["sweep_mode"] = "azimuth_surveillance"
        tree[f"sweep_{i}"] = ds
    dt = xr.DataTree.from_dict(tree)
    dt.attrs["wavelength_m"] = ISRO_WAVELENGTH_M[band]
    return dt


def odim_wavelength_m(path) -> float | None:
    """Wavelength (m) from an ODIM HDF5 file's top-level or first dataset ``how`` group (wavelength in cm, or
    frequency in Hz), which xradar does not carry over; None if absent."""
    import h5py

    try:
        with h5py.File(str(path), "r") as f:
            groups = [f.get("how")] + [f[k].get("how") for k in f if k.startswith("dataset")][:1]
            for g in groups:
                if g is None:
                    continue
                if "wavelength" in g.attrs and float(g.attrs["wavelength"]) > 0:
                    return float(g.attrs["wavelength"]) / 100.0
                if "frequency" in g.attrs and float(g.attrs["frequency"]) > 0:
                    return 299792458.0 / float(g.attrs["frequency"])
    except OSError:
        pass
    return None


def iris_wavelength_m(path) -> float | None:
    """Wavelength (m) from an IRIS RAW ingest header (stored in 1/100 cm), or None."""
    try:
        f = xd.io.backends.iris.IrisRawFile(str(path), loaddata=False)
        wl = f.ingest_header["task_configuration"]["task_misc_info"]["wavelength"]
        return float(wl) / 1e4 if wl else None
    except Exception:  # noqa: BLE001 - header layout differs between IRIS versions
        return None


SWEEP_META = {"sweep_mode", "sweep_number", "prt_mode", "follow_mode", "sweep_fixed_angle", "nyquist_velocity"}


def open_sweep_files(paths, fmt: str = "iris") -> xr.DataTree:
    """One volume from several files holding one or more sweeps each: IRIS tasks written one sweep per file (IDEAM,
    IMD) and ODIM files split by moment and/or elevation (OPERA: Belgium one file per moment, Germany and France one
    per elevation and moment). Sweeps at the same elevation and with the same rays are merged into one (moments from
    different files side by side); sweeps are sorted by elevation and renumbered; the root comes from the first file."""
    paths = [str(p) for p in paths]
    root, sweeps = None, []
    for p in paths:
        dt = OPENERS[fmt](p)
        root = root if root is not None else dt.to_dataset()
        for name, node in dt.children.items():
            if not name.startswith("sweep"):
                continue
            ds = node.to_dataset()
            el = float(ds["sweep_fixed_angle"]) if "sweep_fixed_angle" in ds else float(np.nanmedian(ds["elevation"].values))
            for s in sweeps:
                same = abs(s[0] - el) < 0.05 and s[2].sizes == ds.sizes and np.allclose(s[2]["range"], ds["range"])
                moments = {v for v in ds.data_vars if v not in SWEEP_META}  # DWD uses mixed case (KDPCorr)
                if same and not moments & set(s[2].data_vars):
                    new = sorted(moments)
                    s[2].update(ds[new].assign_coords(azimuth=s[2]["azimuth"]))
                    break
            else:
                sweeps.append([el, p, ds])
    sweeps.sort(key=lambda s: (s[0], s[1]))
    tree = xr.DataTree.from_dict({"/": root, **{f"sweep_{i}": ds for i, (_, _, ds) in enumerate(sweeps)}})
    wl = iris_wavelength_m(paths[0]) if fmt == "iris" else odim_wavelength_m(paths[0]) if fmt == "odim" else None
    if wl:
        tree.attrs["wavelength_m"] = wl
    return tree


def mask_odim_undetect(ds: xr.Dataset) -> xr.Dataset:
    """ODIM "undetect" (measured, no echo) as NaN. xradar decodes it as the variable's offset (e.g. -32, -31.5 or
    -64 dBZ depending on the country), which looks like weak echo to speckle and texture filters and to composites."""
    for v in list(ds.data_vars):
        a, enc = ds[v].attrs, ds[v].encoding
        if "_Undetect" in a:
            scale = float(enc.get("scale_factor", 1.0))
            und = float(a["_Undetect"]) * scale + float(enc.get("add_offset", 0.0))
            ds[v] = ds[v].where(~np.isclose(ds[v], und, atol=max(abs(scale) / 2, 1e-6)))
    return ds


def open_volume(path, fmt: str = "auto", band: Band | str | None = None, sweeps=None) -> xr.DataTree:
    """Open a volume, standardize moment names on every sweep, and record the band.

    ``path`` may be a single file or (IMD) a list of per-sweep files.
    """
    if not isinstance(path, (str, os.PathLike)):
        first = str(sorted(path)[0])
        fmt = {"iris": "iris_files", "odim": "odim_files"}.get(detect_format(first), "imd_fsl")
    else:
        path = str(path)
        if path.endswith(".gz"):
            path = _gunzip(path)
        if fmt == "auto":
            fmt = detect_format(path)
    if fmt == "imd_fsl":
        dt = open_imd_fsl(path)
    elif fmt == "isro_dwr":
        dt = open_isro_dwr(path)
    elif fmt in ("iris_files", "odim_files"):
        dt = open_sweep_files(path, fmt.split("_")[0])
    else:
        kw = {"sweep": sweeps} if sweeps is not None else {}
        try:
            dt = OPENERS[fmt](path, **kw)
        except (IndexError, KeyError, ValueError) as err:
            if sweeps is not None:
                raise
            dt = _open_sweepwise(OPENERS[fmt], path, err, rescue=_pyart_nexrad_sweep if fmt == "nexrad" else None)
        if fmt in ("iris", "odim") and "wavelength_m" not in dt.attrs:
            wl = iris_wavelength_m(path) if fmt == "iris" else odim_wavelength_m(path)
            if wl:
                dt.attrs["wavelength_m"] = wl
    out = {"/": dt.to_dataset()}
    mappings = {}
    for name, node in dt.children.items():
        ds = node.to_dataset()
        if name.startswith("sweep"):
            if fmt in ("odim", "odim_files"):
                ds = mask_odim_undetect(ds)
            ds, mappings[name] = standardize(ds)
            if fmt == "nexrad":
                for m in ("DBZH", "ZDR", "PHIDP", "RHOHV", "VRADH", "WRADH"):
                    if m in ds:
                        ds[m], _ = mask_nexrad_codes(ds[m])
            if fmt in ("odim", "odim_files"):
                ds.attrs["radarwow_snr_trust_db"] = 15.0  # see noise.signal_mask (FMI SQI is low in rain)
        out[name] = ds
    tree = xr.DataTree.from_dict(out)
    tree.attrs.update(dt.attrs)
    tree.attrs["radarwow_format"] = fmt
    tree.attrs["radarwow_band"] = Band(band).value if band else _guess_band(tree, fmt)
    return tree


def _pyart_nexrad_sweep(path, i, _cache={}):
    """Sweep ``i`` of a NEXRAD Level II file read with Py-ART, in xradar's layout. Used when xradar cannot decode a
    sweep (e.g. KTLX 2022-05-05 08:05:16, whose 0.5 deg surveillance sweep has 718 azimuths for 720 rays)."""
    import pyart

    if _cache.get("path") != path:
        _cache.update(path=path, radar=pyart.io.read_nexrad_archive(path))
    r = _cache["radar"]
    if i >= r.nsweeps:
        raise IndexError(i)
    s = r.get_slice(i)
    names = {"reflectivity": "DBZH", "differential_reflectivity": "ZDR", "differential_phase": "PHIDP",
             "cross_correlation_ratio": "RHOHV", "velocity": "VRADH", "spectrum_width": "WRADH"}
    data = {}
    for f, m in names.items():
        if f in r.fields:
            a = r.fields[f]["data"][s]
            if np.ma.count(a):
                data[m] = (("azimuth", "range"), np.ma.filled(a.astype("float32"), np.nan))
    times = np.array([np.datetime64(x.isoformat()[:26]) for x in pyart.util.datetimes_from_radar(r)[s]], dtype="datetime64[ns]")
    ds = xr.Dataset(data, coords={"azimuth": ("azimuth", r.azimuth["data"][s].astype("float64")),
                                  "range": ("range", r.range["data"].astype("float64")),
                                  "elevation": ("azimuth", r.elevation["data"][s].astype("float64")),
                                  "time": ("azimuth", times)})
    ds["sweep_fixed_angle"] = float(r.fixed_angle["data"][i])
    ds["sweep_mode"] = "azimuth_surveillance"
    ds = ds.assign_coords(latitude=float(r.latitude["data"][0]), longitude=float(r.longitude["data"][0]),
                          altitude=float(r.altitude["data"][0]))
    return xr.DataTree.from_dict({"/": xr.Dataset({"latitude": float(r.latitude["data"][0]), "longitude": float(r.longitude["data"][0]),
                                                   "altitude": float(r.altitude["data"][0])}), f"sweep_{i}": ds})


def _open_sweepwise(opener, path, err, max_sweeps: int = 40, stop_after: int = 3, rescue=None):
    """Open sweep by sweep when the whole file fails (truncated or partly corrupt archives).

    A sweep the decoder cannot read is passed to ``rescue(path, i)`` if given (another reader, e.g. Py-ART for
    NEXRAD) and listed in ``radarwow_rescued_sweeps``; otherwise it is skipped and listed in ``radarwow_bad_sweeps``.
    Reading stops after ``stop_after`` consecutive failures past the last good sweep (the end of a truncated file).
    """
    good, bad, rescued, misses = {}, [], [], 0
    root = None
    for i in range(max_sweeps):
        try:
            part = opener(path, sweep=[i])
        except Exception:  # noqa: BLE001 - any decoder error marks this sweep as damaged
            part = None
            if rescue is not None:
                try:
                    part = rescue(path, i)
                    rescued.append(i)
                except Exception:  # noqa: BLE001
                    part = None
            if part is None:
                bad.append(i)
                misses += 1
                if good and misses >= stop_after:
                    break
                continue
        misses = 0
        root = root if root is not None else part.to_dataset()
        for name, node in part.children.items():
            if name.startswith("sweep"):
                good[name] = node.to_dataset()
    if not good:
        raise err
    last = max(int(n.split("_")[1]) for n in good)
    tree = xr.DataTree.from_dict({"/": root, **good})
    tree.attrs["radarwow_bad_sweeps"] = [i for i in bad if i < last]
    tree.attrs["radarwow_rescued_sweeps"] = rescued
    tree.attrs["radarwow_last_sweep"] = last
    return tree


def _guess_band(dt: xr.DataTree, fmt: str) -> str | None:
    if fmt == "nexrad":
        return Band.S.value
    if "wavelength_m" in dt.attrs:
        return band_from_wavelength(dt.attrs["wavelength_m"]).value
    for node in dt.subtree:
        ds = node.to_dataset()
        for v in ("frequency", "radar_frequency"):
            if v in ds and np.size(ds[v]):
                return band_from_frequency(float(np.ravel(ds[v].values)[0])).value
    return None


def sweep_names(dt: xr.DataTree) -> list[str]:
    return sorted((k for k in dt.children if k.startswith("sweep")), key=lambda s: int(s.split("_")[1]))
