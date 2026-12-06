"""API keys for data services (KNMI, KMA, ...), kept out of code, notebooks and chat.

A key is looked up in the environment variable ``RADARWOW_<SERVICE>_KEY`` and then in the system keychain (macOS
Keychain via ``keyring``, service "radarwow-<service>"). Store one once, in your own terminal (input is hidden):

    python -m radarwow.core.credentials set knmi
    python -m radarwow.core.credentials set kma
    python -m radarwow.core.credentials forget knmi

``api_key("knmi")`` then returns it; it raises with these instructions when no key is stored.
"""

from __future__ import annotations

import os
import sys

SERVICES = {"knmi": "KNMI Data Platform (https://developer.dataplatform.knmi.nl, free key)",
            "kma": "KMA API Hub (https://apihub.kma.go.kr, free key)"}


def _keyring():
    try:
        import keyring

        return keyring
    except ImportError:
        return None


def api_key(service: str) -> str:
    """The stored key for ``service`` (environment first, then the keychain)."""
    service = service.lower()
    env = os.environ.get(f"RADARWOW_{service.upper()}_KEY")
    if env:
        return env
    kr = _keyring()
    key = kr.get_password(f"radarwow-{service}", "api_key") if kr else None
    if key:
        return key
    raise RuntimeError(f"no API key for {service} ({SERVICES.get(service, service)}). Store it once in your terminal: "
                       f"python -m radarwow.core.credentials set {service}")


def set_key(service: str) -> None:
    import getpass

    kr = _keyring()
    if kr is None:
        raise RuntimeError("install keyring (pip install keyring) or set RADARWOW_<SERVICE>_KEY in your shell")
    key = getpass.getpass(f"{service} API key (not shown): ").strip()
    if not key:
        raise SystemExit("nothing stored")
    kr.set_password(f"radarwow-{service.lower()}", "api_key", key)
    print(f"{service} key saved to the keychain.")


def forget(service: str) -> None:
    kr = _keyring()
    try:
        if kr:
            kr.delete_password(f"radarwow-{service.lower()}", "api_key")
    except Exception:  # noqa: BLE001
        pass
    print(f"{service} key removed (if it was stored).")


if __name__ == "__main__":
    cmd, svc = (sys.argv[1:3] + ["", ""])[:2]
    if cmd == "set" and svc:
        set_key(svc)
    elif cmd == "forget" and svc:
        forget(svc)
    else:
        print(__doc__)
