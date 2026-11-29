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
looks for the credentials in the environment variables ``MOSDAC_USERNAME`` and ``MOSDAC_PASSWORD``, then in the system
keychain (macOS Keychain via ``keyring``), and otherwise asks once in an interactive terminal (the password is not
echoed) and, after a successful login, saves them to the keychain so later runs do not ask. ``mosdac_forget()`` removes
them. MOSDAC's data access policy: registered general users get limited datasets with 3 days latency,
privileged users all data. Command line: ``python -m radarwow.core.mosdac search|download DATASET START END [DIR]`` or ``... forget``.
"""

from __future__ import annotations

import os
import sys
import time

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


KEYCHAIN_SERVICE = "mosdac.gov.in"


def _keyring():
    try:
        import keyring

        return keyring
    except ImportError:
        return None


def _credentials():
    """(username, password, typed_now): environment, then keychain, then one prompt in an interactive terminal."""
    user, pwd = os.environ.get("MOSDAC_USERNAME"), os.environ.get("MOSDAC_PASSWORD")
    kr = _keyring()
    if kr is not None:
        try:
            user = user or kr.get_password(KEYCHAIN_SERVICE, "username")
            pwd = pwd or (kr.get_password(KEYCHAIN_SERVICE, user) if user else None)
        except Exception:  # noqa: BLE001 - no usable keychain
            pass
    if user and pwd:
        return user, pwd, False
    if not sys.stdin.isatty():
        raise RuntimeError("no MOSDAC credentials: run once in a terminal (they are then kept in the keychain) or set "
                           "MOSDAC_USERNAME and MOSDAC_PASSWORD")
    import getpass

    user = user or input("MOSDAC username: ").strip()
    pwd = pwd or getpass.getpass("MOSDAC password (not shown; saved to the keychain after a successful login): ")
    return user, pwd, True


def _remember(user: str, pwd: str) -> None:
    kr = _keyring()
    if kr is None:
        return
    try:
        kr.set_password(KEYCHAIN_SERVICE, "username", user)
        kr.set_password(KEYCHAIN_SERVICE, user, pwd)
        print("MOSDAC login saved to the keychain; later downloads will not ask.", file=sys.stderr)
    except Exception:  # noqa: BLE001 - saving is a convenience
        pass


def mosdac_forget() -> None:
    """Remove the MOSDAC login from the keychain (e.g. after changing the password)."""
    kr = _keyring()
    if kr is None:
        return
    user = kr.get_password(KEYCHAIN_SERVICE, "username")
    for name in [user, "username"]:
        try:
            if name:
                kr.delete_password(KEYCHAIN_SERVICE, name)
        except Exception:  # noqa: BLE001
            pass


def mosdac_download(dataset_id: str, start, end, out_dir: str, every_min: int | None = None) -> list:
    """Download the files of ``dataset_id`` in [start, end) to ``out_dir`` (skipping files already there).

    Needs a MOSDAC login (environment, keychain, or asked once; see the module notes). ``every_min`` keeps at most one file per that many
    minutes (e.g. 10). Returns the local paths, sorted by time."""
    import requests

    user, pwd, prompted = _credentials()
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    files = mosdac_search(dataset_id, start, end)
    files = files[(files.time >= start) & (files.time < end)]
    if every_min:
        files = files.assign(slot=files.time.dt.floor(f"{every_min}min")).drop_duplicates("slot")
    os.makedirs(out_dir, exist_ok=True)
    def login():
        tok = requests.post(TOKEN_URL, json={"username": user, "password": pwd}, timeout=60)
        if tok.status_code != 200:
            raise RuntimeError(f"MOSDAC login failed ({tok.status_code}): {tok.text[:200]}")
        return tok.json().get("access_token")

    access = login()
    if prompted:
        _remember(user, pwd)
    paths = []
    try:
        for _, f in files.iterrows():
            local = os.path.join(out_dir, f.identifier)
            for attempt in range(5):  # the token expires after some minutes and the server drops connections: retry
                if os.path.exists(local):
                    break
                try:
                    with requests.get(DOWNLOAD_URL, headers={"Authorization": f"Bearer {access}"}, params={"id": f.id}, stream=True, timeout=300) as r:
                        if r.status_code == 401:
                            access = login()
                            continue
                        if r.status_code != 200:
                            raise RuntimeError(f"download of {f.identifier} failed ({r.status_code}): {r.text[:200]}")
                        with open(local + ".part", "wb") as fh:
                            for chunk in r.iter_content(1 << 20):
                                fh.write(chunk)
                except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
                    if attempt == 4:
                        raise
                    time.sleep(10 * (attempt + 1))
                    continue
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

    if sys.argv[1:2] == ["forget"]:
        mosdac_forget()
        print("MOSDAC login removed from the keychain")
        sys.exit()
    cmd, ds, s, e = sys.argv[1:5]
    if cmd == "search":
        f = mosdac_search(ds, s, e)
        print(f"{len(f)} files")
        print(f.to_string(index=False, max_rows=20))
    elif cmd == "download":
        out = sys.argv[5] if len(sys.argv) > 5 else os.path.expanduser(f"~/.cache/radarwow/mosdac/{ds}")
        print("\n".join(mosdac_download(ds, s, e, out, every_min=10)))
