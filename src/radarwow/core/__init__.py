"""radar-wow core: data model, band configuration, I/O, test data and diagnostics."""

from .algorithm import Algorithm, MissingMomentError, Reference, list_algorithms, register
from .bands import Band, BandConfig, band_from_frequency, load_band
from .knmi import knmi_files, knmi_list
from .data import MOSDAC_SITES, SAMPLES, fmi_aws_files, ideam_aws_files, dwd_files, load_sample, mosdac_files, opera_files, nexrad_aws, nexrad_aws_files
from .diagnose import diagnose
from .io import open_volume, sweep_names
from .moments import CANONICAL, standardize

__version__ = "0.1.0"
__all__ = ["Algorithm", "Band", "BandConfig", "CANONICAL", "MissingMomentError", "Reference", "SAMPLES",
           "band_from_frequency", "diagnose", "dwd_files", "fmi_aws_files", "ideam_aws_files", "list_algorithms", "mosdac_files", "opera_files", "load_band", "load_sample", "nexrad_aws", "nexrad_aws_files",
           "open_volume", "register", "standardize", "sweep_names"]


def __getattr__(name):  # lazy, so `python -m radarwow.core.mosdac` runs without a double-import warning
    if name in ("mosdac_download", "mosdac_search", "mosdac_forget"):
        from . import mosdac

        return getattr(mosdac, name)
    raise AttributeError(name)
