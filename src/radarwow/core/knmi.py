"""KNMI (Netherlands) open radar data: dual-pol volumes and gauge-adjusted QPE from the KNMI Data Platform.

Open Data API (CC BY 4.0, free key): https://api.dataplatform.knmi.nl/open-data/v1/datasets/{name}/versions/{v}/files
The key is read with `radarwow.core.credentials.api_key("knmi")` (environment or keychain; store it once with
``python -m radarwow.core.credentials set knmi``) and is never written to disk by this module.

Datasets used (survey 07, §2.2):
- ``radar_volume_full_herwijnen`` v1.0: Herwijnen C-band dual-pol volumes, 5 min, HDF5, from 2016-08-26.
- ``rad_nl25_rac_mfbs_01h`` v2.0 (and ``_5min``, ``_24h``): climatological radar accumulations adjusted with both
  KNMI gauge networks, 1 km, from 2008, about one month delay.
"""

from __future__ import annotations

import os

import pandas as pd

API = "https://api.dataplatform.knmi.nl/open-data/v1"
DATASETS = {"herwijnen": ("radar_volume_full_herwijnen", "1.0"), "rac_01h": ("rad_nl25_rac_mfbs_01h", "2.0"),
            "rac_5min": ("rad_nl25_rac_mfbs_5min", "2.0"), "rac_24h": ("rad_nl25_rac_mfbs_24h", "2.0")}


def _session():
    import requests

    from .credentials import api_key

    s = requests.Session()
    s.headers["Authorization"] = api_key("knmi")
    return s


def knmi_list(dataset: str, version: str, start=None, end=None, max_keys: int = 1000) -> pd.DataFrame:
    """Files of a KNMI dataset (filename, size, lastModified), optionally only those whose name sorts between the
    timestamps ``start`` and ``end`` (KNMI file names embed the time). Paginates through the whole listing."""
    s = _session()
    rows, token = [], None
    params = {"maxKeys": max_keys}
    if start is not None:
        params["begin"] = pd.Timestamp(start).strftime("%Y-%m-%dT%H:%M:%S+00:00")
    if end is not None:
        params["end"] = pd.Timestamp(end).strftime("%Y-%m-%dT%H:%M:%S+00:00")
    while True:
        p = dict(params, **({"nextPageToken": token} if token else {}))
        r = s.get(f"{API}/datasets/{dataset}/versions/{version}/files", params=p, timeout=120)
        r.raise_for_status()
        d = r.json()
        rows += d.get("files", [])
        token = d.get("nextPageToken")
        if not token or not d.get("isTruncated", bool(token)):
            break
    return pd.DataFrame(rows)


def knmi_download(dataset: str, version: str, filenames, out_dir: str) -> list:
    """Download ``filenames`` of a dataset into ``out_dir`` (skipping files already there); returns local paths."""
    import requests

    s = _session()
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for fn in filenames:
        local = os.path.join(out_dir, fn)
        if not os.path.exists(local):
            r = s.get(f"{API}/datasets/{dataset}/versions/{version}/files/{fn}/url", timeout=60)
            r.raise_for_status()
            with requests.get(r.json()["temporaryDownloadUrl"], stream=True, timeout=300) as f:
                f.raise_for_status()
                with open(local + ".part", "wb") as fh:
                    for chunk in f.iter_content(1 << 20):
                        fh.write(chunk)
            os.replace(local + ".part", local)
        paths.append(local)
    return paths


def knmi_files(what: str, start, end, cache_dir: str | None = None) -> list:
    """Download and list KNMI files for ``what`` ("herwijnen" volumes, or "rac_01h" / "rac_5min" / "rac_24h" QPE)
    between ``start`` and ``end``. Returns sorted (time, path) pairs, the time parsed from the file name."""
    import re

    dataset, version = DATASETS[what]
    cache_dir = os.path.join(cache_dir or os.path.expanduser("~/.cache/radarwow/knmi"), what)
    files = knmi_list(dataset, version, pd.Timestamp(start) - pd.Timedelta(hours=1), pd.Timestamp(end) + pd.Timedelta(hours=1))
    if files.empty:
        return []
    out = []
    for fn in files["filename"]:
        m = re.search(r"(\d{12})", fn)
        if not m:
            continue
        t = pd.to_datetime(m.group(1), format="%Y%m%d%H%M")
        if pd.Timestamp(start) <= t < pd.Timestamp(end):
            out.append((t, fn))
    paths = knmi_download(dataset, version, [fn for _, fn in out], cache_dir)
    return sorted(zip([t for t, _ in out], paths))
