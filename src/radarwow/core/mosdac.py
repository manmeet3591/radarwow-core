"""Indian radar data from MOSDAC (ISRO's Meteorological & Oceanographic Satellite Data Archival Centre).

MOSDAC's radar catalogue (https://www.mosdac.gov.in/catalog/radar) lists three ISRO Doppler weather radars with
10-minute "L2B standard" volume products in netCDF:

=================  ==========================================  ======================
dataset id         radar                                       archive (as searched)
=================  ==========================================  ======================
RSCHR_L2B_STD      S band, Cherrapunji (Meghalaya)             2016-, gaps (2019-2020 full days)
RSSHR_L2B_STD      S band, SHAR, Sriharikota (Andhra Pradesh)  2018-2023, scattered days
RCTLS_L2B_STD      C band, TERLS, Thumba (Kerala)              2016- (about 150 files a day)
RCTLS_L2C_VOL      C band TERLS, gridded Z and velocity        2023-
=================  ==========================================  ======================

Searching is open (`mosdac_search`). Downloading needs a MOSDAC account (register at https://www.mosdac.gov.in);
`mosdac_download` follows the steps of MOSDAC's own tool ``mdapi.py`` (token, download by record id, logout) and
reads the credentials from the environment variables ``MOSDAC_USERNAME`` and ``MOSDAC_PASSWORD``, or, in an interactive
terminal, asks for them (the password is not echoed). MOSDAC's data access policy: registered general users get limited datasets with 3 days latency,
privileged users all data. Command line: ``python -m radarwow.core.mosdac search|download DATASET START END [DIR]``.
"""

from __future__ import annotations

import os
import sys

import pandas as pd

SEARCH_URL = "https://mosdac.gov.in/apios/datasets.json"
TOKEN_URL = "https://mosdac.gov.in/download_api/gettoken"
DOWNLOAD_URL = "https://mosdac.gov.in/download_api/download"
LOGOUT_URL = "https://mosdac.gov.in/download_api/logout"
RADARS = {"RSCHR_L2B_STD": ("Cherrapunji", "S"), "RSSHR_L2B_STD": ("SHAR", "S"), "RCTLS_L2B_STD": ("TERLS Thumba", "C"),
          "RCTLS_L2C_VOL": ("TERLS Thumba (gridded)", "C")}


def mosdac_search(dataset_id: str, start, end, bbox: str | None = None, page_size: int = 100) -> pd.DataFrame:
    """Files of ``dataset_id`` between ``start`` and ``end`` (dates): columns time, identifier, id. No login needed."""
    import requests

    params = {"datasetId": dataset_id, "startTime": f"{pd.Timestamp(start):%Y-%m-%d}", "endTime": f"{pd.Timestamp(end):%Y-%m-%d}",
              "count": str(page_size)}
    if bbox:
        params["boundingBox"] = bbox
    rows, start_index = [], 1
    while True:
        r = requests.get(SEARCH_URL, params={**params, "startIndex": start_index}, timeout=120)
        r.raise_for_status()
        d = r.json()
        entries = d.get("entries") or []
        rows += [dict(time=pd.Timestamp(e["updated"]).tz_localize(None), identifier=e["identifier"], id=e["id"]) for e in entries]
        total = int(d.get("totalResults") or 0)
        start_index += len(entries)
        if not entries or start_index > total:
            break
    return pd.DataFrame(rows, columns=["time", "identifier", "id"]).sort_values("time").reset_index(drop=True)


def mosdac_download(dataset_id: str, start, end, out_dir: str, every_min: int | None = None) -> list:
    """Download the files of ``dataset_id`` in [start, end) to ``out_dir`` (skipping files already there).

    Needs MOSDAC_USERNAME and MOSDAC_PASSWORD in the environment. ``every_min`` keeps at most one file per that many
    minutes (e.g. 10). Returns the local paths, sorted by time."""
    import requests

    user, pwd = os.environ.get("MOSDAC_USERNAME"), os.environ.get("MOSDAC_PASSWORD")
    if (not user or not pwd) and sys.stdin.isatty():  # typed by the user in their own terminal; password not echoed
        import getpass

        user = user or input("MOSDAC username: ").strip()
        pwd = pwd or getpass.getpass("MOSDAC password (not shown): ")
    if not user or not pwd:
        raise RuntimeError("set MOSDAC_USERNAME and MOSDAC_PASSWORD in your shell (MOSDAC account) before downloading")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    files = mosdac_search(dataset_id, start, end)
    files = files[(files.time >= start) & (files.time < end)]
    if every_min:
        files = files.assign(slot=files.time.dt.floor(f"{every_min}min")).drop_duplicates("slot")
    os.makedirs(out_dir, exist_ok=True)
    tok = requests.post(TOKEN_URL, json={"username": user, "password": pwd}, timeout=60)
    if tok.status_code != 200:
        raise RuntimeError(f"MOSDAC login failed ({tok.status_code}): {tok.text[:200]}")
    access = tok.json().get("access_token")
    paths = []
    try:
        for _, f in files.iterrows():
            local = os.path.join(out_dir, f.identifier)
            if not os.path.exists(local):
                with requests.get(DOWNLOAD_URL, headers={"Authorization": f"Bearer {access}"}, params={"id": f.id}, stream=True, timeout=300) as r:
                    if r.status_code != 200:
                        raise RuntimeError(f"download of {f.identifier} failed ({r.status_code}): {r.text[:200]}")
                    with open(local + ".part", "wb") as fh:
                        for chunk in r.iter_content(1 << 20):
                            fh.write(chunk)
                os.replace(local + ".part", local)
            paths.append(local)
    finally:
        try:
            requests.post(LOGOUT_URL, json={"username": user}, timeout=10)
        except Exception:  # noqa: BLE001 - logout is best effort
            pass
    return paths


if __name__ == "__main__":
    import sys

    cmd, ds, s, e = sys.argv[1:5]
    if cmd == "search":
        f = mosdac_search(ds, s, e)
        print(f"{len(f)} files")
        print(f.to_string(index=False, max_rows=20))
    elif cmd == "download":
        out = sys.argv[5] if len(sys.argv) > 5 else os.path.expanduser(f"~/.cache/radarwow/mosdac/{ds}")
        print("\n".join(mosdac_download(ds, s, e, out, every_min=10)))
