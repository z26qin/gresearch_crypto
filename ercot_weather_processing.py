"""Utilities for processing geo-weather data for ERCOT power price forecasting.

This module leverages Dask and Xarray to handle large, gridded weather
products commonly distributed as NetCDF or GRIB files. The functions below
provide a minimal workflow to load a dataset, spatially subset it to the
approximate ERCOT footprint, and compute daily mean features suitable for use
in power price forecasting models.
"""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import pandas as pd
import xarray as xr

# Default geographic boundaries roughly covering the ERCOT region (Texas)
DEFAULT_LAT_RANGE: Tuple[float, float] = (25.0, 37.0)
DEFAULT_LON_RANGE: Tuple[float, float] = (-107.0, -93.0)


def load_weather_dataset(path: str, chunks: Dict[str, int] | None = None) -> xr.Dataset:
    """Load a weather dataset using xarray with optional Dask chunking.

    Parameters
    ----------
    path: str
        File path or URL pointing to a NetCDF/GRIB weather dataset.
    chunks: Dict[str, int] | None, optional
        Mapping of dimension names to chunk sizes for Dask. If ``None``, xarray
        will attempt to load the dataset without chunking.

    Returns
    -------
    xr.Dataset
        The lazily loaded dataset backed by Dask arrays when ``chunks`` are
        provided.
    """

    return xr.open_dataset(path, chunks=chunks)


def subset_ercot_region(
    ds: xr.Dataset,
    lat_range: Tuple[float, float] = DEFAULT_LAT_RANGE,
    lon_range: Tuple[float, float] = DEFAULT_LON_RANGE,
) -> xr.Dataset:
    """Subset the dataset to the approximate ERCOT geographical region.

    The selection uses simple latitude/longitude slices and does not account
    for the irregular ERCOT boundary but provides a quick approximation.

    Parameters
    ----------
    ds: xr.Dataset
        Source dataset containing ``lat`` and ``lon`` coordinates.
    lat_range: tuple of float, optional
        Inclusive latitude bounds for the selection.
    lon_range: tuple of float, optional
        Inclusive longitude bounds for the selection.

    Returns
    -------
    xr.Dataset
        Dataset subset to the specified geographic region.
    """

    return ds.sel(lat=slice(*lat_range), lon=slice(*lon_range))


def compute_daily_mean(ds: xr.Dataset, variable: str) -> xr.DataArray:
    """Compute the daily mean for a given variable using Dask operations."""
    return ds[variable].resample(time="1D").mean()


def prepare_ercot_features(
    path: str,
    variables: Iterable[str],
    *,
    chunks: Dict[str, int] | None = None,
    lat_range: Tuple[float, float] = DEFAULT_LAT_RANGE,
    lon_range: Tuple[float, float] = DEFAULT_LON_RANGE,
) -> pd.DataFrame:
    """Generate daily mean weather features for ERCOT power price models.

    Parameters
    ----------
    path: str
        Path or URL to the raw weather dataset.
    variables: Iterable[str]
        Collection of variable names (e.g., ``"t2m"``) to extract.
    chunks: Dict[str, int] | None, optional
        Dask chunk sizes passed to :func:`xarray.open_dataset`.
    lat_range: tuple of float, optional
        Latitude range of the ERCOT region.
    lon_range: tuple of float, optional
        Longitude range of the ERCOT region.

    Returns
    -------
    pandas.DataFrame
        A DataFrame containing daily mean values for the requested variables.
        The computation is performed lazily with Dask and materialised when the
        resulting DataFrame is returned.
    """

    ds = load_weather_dataset(path, chunks=chunks)
    ds = subset_ercot_region(ds, lat_range=lat_range, lon_range=lon_range)

    data_arrays = {}
    for var in variables:
        if var in ds:
            data_arrays[var] = compute_daily_mean(ds, var)

    feature_ds = xr.Dataset(data_arrays)

    # Convert to a pandas DataFrame; ``compute`` triggers Dask execution
    return feature_ds.to_dataframe().compute()


__all__ = [
    "load_weather_dataset",
    "subset_ercot_region",
    "compute_daily_mean",
    "prepare_ercot_features",
]
