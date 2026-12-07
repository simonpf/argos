"""
argos.data.dataset
==================

This module provides functionality to create Argos training data files as well
as the dataset class for loading training samples from the extracted training
data files.

The data extraction uses a super-grid with a grid-cell size of 200 km. The super cells
correspond to 80 x 80 tiles of geostationary observations and 40 x 40 cells of microwave
and reference precipitation data.

The ArgosData class is used to extract co-located observations and reference precipitation
estimates from the raw Argos observations.

The ArgosDataset class provides a PyTorch interface to load the data for training the Argos
retrievals.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import cache, cached_property
import hashlib
import html
import logging
from math import trunc
import multiprocessing
from pathlib import Path
import re
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
from pytorch_retrieve.inference import run_inference, InferenceConfig
import torch
from torch import nn
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as tv_functional
from tqdm import tqdm
import xarray as xr
import zarr

from argos.grids import get_default_grid
from argos.data.satellite import (
    N_GEO_SLOTS,
    N_MW_SLOTS,
    get_satellite,
    Satellite
)



LOGGER = logging.getLogger(__name__)


# Geometry of the global grids. The availability/time fields are stored on a
# grid coarsened by ``COARSENING`` relative to the 0.025-degree input grid, so
# each availability cell covers ``GEO_CELL`` input pixels and ``REF_CELL``
# reference pixels.
N_CELLS_LAT = 90
N_CELLS_LON = 180
GEO_CELL = 80  # Input (0.025-degree) pixels per availability cell.
REF_CELL = 40  # Reference (0.05-degree) pixels per availability cell.
MW_CELL = 40
RESOLUTION_RATIO = GEO_CELL // REF_CELL  # Input pixels per reference pixel.

DEFAULT_INPUT_SATELLITES = ("goes16", "goes18", "goes19", "seviri", "seviri_io")
DEFAULT_MICROWAVE_SATELLITES = (
    "gpm_gmi", "gcomw1_amsr2", "noaa20_atms", "npp_atms",
    "f16_ssmis", "f17_ssmis", "f18_ssmis", "f19_ssmis",
    "noaa18_mhs", "noaa19_mhs", "metopa_mhs", "metopb_mhs", "metopc_mhs",
    "tropics03_tms", "tropics05_tms", "tropics06_tms",
)
DEFAULT_REFERENCE = "gprof_gmi"




def slot_observations(
    obs: np.ndarray, satellite: str, fill: float = np.nan
) -> np.ndarray:
    """
    Map a satellite's observations onto its common set of channel slots.

    Geostationary satellites are mapped onto the :data:`N_SLOTS` spectral slots
    and microwave satellites onto the :data:`N_MW_SLOTS` frequency slots.

    Args:
        obs: An observation array of shape ``(channels, ...)`` in the
            satellite's stored channel order.
        satellite: The satellite name (must match a TOML definition).
        fill: Value used for slots the satellite does not provide.

    Returns:
        An array of shape ``(n_slots, ...)`` with each channel placed in its
        slot and missing slots set to ``fill``.
    """
    sat = get_satellite(satellite)
    slots, n_slots = sat.slots, sat.n_slots
    if obs.shape[0] != len(slots):
        raise ValueError(
            f"'{satellite}' observations have {obs.shape[0]} channels but the "
            f"slotting scheme expects {len(slots)}."
        )
    out = np.full((n_slots,) + obs.shape[1:], fill, dtype=np.float32)
    for channel, slot in enumerate(slots):
        if slot >= 0:
            out[slot] = obs[channel]
    return out


_TIMESTAMP_REGEXP = re.compile(r"(\d{14})")


def _parse_timestamp(path: Path) -> Optional[np.datetime64]:
    """Parse the ``YYYYmmddHHMMSS`` timestamp from a store's file name."""
    match = _TIMESTAMP_REGEXP.search(path.stem)
    if match is None:
        return None
    return np.datetime64(
        f"{match[1][:4]}-{match[1][4:6]}-{match[1][6:8]}T"
        f"{match[1][8:10]}:{match[1][10:12]}:{match[1][12:14]}",
        "ns",
    )


def worker_init_fn(worker_id: int) -> None:
    """
    Seed NumPy's global RNG for a ``DataLoader`` worker.

    The dataset uses ``numpy.random`` for the random center jitter and sensor
    selection in :meth:`ArgosTrainingData.__getitem__`. Forked workers would
    otherwise inherit the same RNG state and produce identical random draws, so
    pass this as the ``worker_init_fn`` of a ``torch.utils.data.DataLoader``::

        DataLoader(dataset, num_workers=4, worker_init_fn=worker_init_fn)

    Each worker is seeded from its (already worker-distinct) torch seed, so draws
    differ across workers and across epochs.
    """
    np.random.seed(torch.initial_seed() % (2**32))



class ArgosData(Dataset):
    """
    The ArgosData class provides an interface to prepare training data in .zarr format for
    the Argos retrieval.
    """
    def __init__(
        self,
        path: Union[str, Path],
        input_satellites: Sequence[str] = DEFAULT_INPUT_SATELLITES,
        microwave_satellites: Sequence[str] = DEFAULT_MICROWAVE_SATELLITES,
        reference_name: str = DEFAULT_REFERENCE,
        time_window: np.timedelta64 = np.timedelta64(10, "m"),
        position_jitter: int = REF_CELL,
        slot_channels: bool = True,
        normalize: bool = True,
        require_both_inputs: bool = False,
    ):
        """
        Args:
            path: Root directory containing the per-satellite sub-directories.
            input_satellites: Names of the geostationary satellite
                sub-directories to use as the high-resolution ``"geo"`` input.
            microwave_satellites: Names of the microwave satellite
                sub-directories (ATMS, SSMIS, ...) to use as the ``"mw"``
                input. These are on the lower (reference) resolution grid and,
                like the reference, have a per-cell scan time.
            reference_name: Name of the reference sub-directory.
            time_window: Maximum allowed difference between an input
                acquisition time and a reference cell's scan time.
            position_jitter: Maximum random shift of the tile center applied
                when loading a sample, in reference (0.05-degree) pixels (and
                ``RESOLUTION_RATIO`` times as many input pixels). Defaults to
                half an availability cell (20 reference / 40 input pixels). Set
                to 0 to disable jittering.
            slot_channels: If ``True`` (the default), the loaded satellite's
                observations are mapped onto the common spectral slots (see
                :func:`slot_observations`) and returned as the ``"geo"`` and
                ``"mw"`` inputs of shape ``(n_slots, H, W)`` (absent bands set
                to ``NaN``). If ``False``, the raw observation tensor of the
                loaded satellite is returned under the satellite's name.
            normalize: If ``True`` (the default), the loaded observations are
                scaled to ``[0, 1]`` per channel using the satellite-wise
                :attr:`normalization_stats` (min/max across all of the
                satellite's stores).
            require_both_inputs: If ``True``, only keep samples that have both
                a geostationary and a microwave observation (by default a sample
                is kept if it has either).
        """
        super().__init__()
        self.path = Path(path)
        self.input_satellites = tuple(input_satellites)

        get_priority = lambda name: get_satellite(name).priority
        microwave_satellites = sorted(microwave_satellites, key=get_priority)

        self.microwave_satellites = tuple(microwave_satellites)
        self.reference_name = reference_name
        self.time_window = np.timedelta64(time_window, "ns")
        self.position_jitter = int(position_jitter)

        # Map each satellite name to its type ("geo" or "mw") from the registry.
        self._satellite_group = {
            **{sat: "geo" for sat in self.input_satellites},
            **{sat: "mw" for sat in self.microwave_satellites},
        }

    worker_init_fn = staticmethod(worker_init_fn)

    @cached_property
    def geo_files(self) -> Dict[str, List[Path]]:
        """Mapping of each input satellite name to its sorted list of '.zarr' stores."""
        return {
            sat: sorted((self.path / sat).glob("*.zarr"))
            for sat in self.input_satellites
        }

    @cached_property
    def mw_files(self) -> Dict[str, List[Path]]:
        """Mapping of each microwave satellite name to its sorted '.zarr' stores."""
        return {
            sat: sorted((self.path / sat).glob("*.zarr"))
            for sat in self.microwave_satellites
        }

    @cached_property
    def reference_files(self) -> Dict[str, List[Path]]:
        """Mapping of the reference name to its sorted list of '.zarr' stores."""
        files = sorted((self.path / self.reference_name).glob("*.zarr"))
        return {self.reference_name: files}

    def load_target_precip(
            self,
            sample_ind: int,
            cell_ind_row: int,
            cell_ind_col: int,
            size: int
    ) -> np.ndarray:
        """
        Load and decode reference precipitation.

        Args:
            sample_ind: The sample index identifying the reference data file.
            cell_ind_row: The reference cell row index.
            cell_ind_col: The reference cell column index.
            size: The numbers of cells to load.

        Return:
            The reference precipitation with scaling factors and missing values
            applied.

        """
        meta = self.reference_meta
        filename = meta.filename.data[sample_ind]
        lat_slc = slice(
            REF_CELL * (cell_ind_row - size // 2),
            REF_CELL * (cell_ind_row + size // 2)
        )
        lon_slc = slice(
            REF_CELL * (cell_ind_col - size // 2),
            REF_CELL * (cell_ind_col + size // 2)

        )
        store =  zarr.open(self.path / self.reference_name  / filename, mode="r")
        ref = np.array(store["surface_precip"][lat_slc, lon_slc])
        scale = float(store.attrs.get("scale_factor", 0.02))
        fill = store.attrs.get("fill_value", -1)
        ref_f = ref.astype(np.float32) * scale
        ref_f[ref == fill] = np.nan
        return ref_f


    def load_target_precip_slc(
            self,
            sample_ind: int,
            lat_slc: slice,
            lon_slc: slice
    ) -> np.ndarray:
        """
        Load and decode reference precipitation.

        Args:
            sample_ind: The sample index identifying the reference data file.
            lat_slc: Slice defining the latitudinal extent of the data to load.
            lon_slc: Slice defining the longitudinal extent of the data to load.

        Return:
            The reference precipitation with scaling factors and missing values
            applied.

        """
        meta = self.reference_meta
        filename = meta.filename.data[sample_ind]
        store =  zarr.open(self.path / self.reference_name  / filename, mode="r")
        ref = np.array(store["surface_precip"][lat_slc, lon_slc])
        scale = float(store.attrs.get("scale_factor", 0.02))
        fill = store.attrs.get("fill_value", -1)
        ref_f = ref.astype(np.float32) * scale
        ref_f[ref == fill] = np.nan
        return ref_f


    def load_geo_obs(
            self,
            path: Path,
            cell_ind_row: int,
            cell_ind_col: int,
            size: int
    ):
        """
        Load slice of geo observations centered on a super-grid cell.

        Args:
            path: A path object pointing to the file from which to read the observations.
            cell_ind_row: The row index of the cell for which to load the observations.
            cell_ind_col: The column index of the cell for which to load the observations.

        Return:
            The observations with scaling factors applied and missing values replaced.

        """
        lat_slc = slice(
            GEO_CELL * (cell_ind_row - size // 2),
            GEO_CELL * (cell_ind_row + size // 2)
        )
        lon_slc = slice(
            GEO_CELL * (cell_ind_col - size // 2),
            GEO_CELL * (cell_ind_col + size // 2)

        )
        return self.load_geo_obs_slc(path, lat_slc, lon_slc)


    def load_geo_obs_slc(
            self,
            path: Path,
            lat_slc: slice,
            lon_slc: slice
    ):
        """
        Load slice of geo observations from .zarr file.

        Args:
            path: A path object pointing to the file from which to read the observations.
            lat_slc: A slice object defining the latitudinal extent to read.
            lon_slc: A slice object defining the longitudinal extent to read.

        Return:
            The observations with scaling factors applied and missing values replaced.

        """
        store =  zarr.open(path)
        obs = np.array(store["obs"][:, lat_slc, lon_slc])

        fval = store.attrs["fill_value"]
        mask = obs == fval
        obs = obs.astype(np.float32)
        obs[mask] = np.nan

        if "scale_factor" in store.attrs:
            sfac = store.attrs["scale_factor"]
            obs = sfac * obs

        if "offsets" in store.attrs:
            offsets = store.attrs["offsets"]
        else:
            offsets = np.zeros(obs.shape[0], dtype=obs.dtype)

        obs = np.array(offsets)[:, None, None] + obs

        if path.name.startswith("goes"):
            obs[:6] *= 100.0

        return obs


    def load_mw_obs(
            self,
            path: Path,
            cell_ind_row: int,
            cell_ind_col: int,
            size: int
    ):
        """
        Load slice of microwave observations centered on a super-grid cell.

        Args:
            path: A path object pointing to the file from which to read the observations.
            cell_ind_row: The row index of the cell for which to load the observations.
            cell_ind_col: The column index of the cell for which to load the observations.

        Return:
            The observations with scaling factors applied and missing values replaced.

        """
        lat_slc = slice(
            MW_CELL * (cell_ind_row - size // 2),
            MW_CELL * (cell_ind_row + size // 2)
        )
        lon_slc = slice(
            MW_CELL * (cell_ind_col - size // 2),
            MW_CELL * (cell_ind_col + size // 2)

        )
        return self.load_mw_obs_slc(path, lat_slc, lon_slc)


    def load_mw_obs_slc(
            self,
            path: Path,
            lat_slc: slice,
            lon_slc: slice,
    ):
        """
        Load slice of MW observations from .zarr file.

        Args:
            path: A path object pointing to the file from which to read the observations.
            lat_slc: A slice object defining the latitudinal extent to read.
            lon_slc: A slice object defining the longitudinal extent to read.

        Return:
            The observations with scaling factors applied and missing values replaced.

        """
        store =  zarr.open(path)
        obs = np.array(store["obs"][:, lat_slc, lon_slc])

        fval = store.attrs["fill_value"]
        mask = obs == fval
        obs = obs.astype(np.float32)
        obs[mask] = np.nan

        sfac = store.attrs["scale_factor"]
        obs = sfac * obs


        return obs


    def extract_matches_geo_mw(
            self,
            ref_ind: int,
            subsample: int = 10,
            n_steps: int = 8,
            tile_size: int = 4 ,
    ) -> xr.Dataset:
        """
        Extract matched observations and reference precipitation including both
        Geo and MW observations.

        Args:
            ref_ind: The index identifying the reference data file.
            subsample: Subsampling applied to the valid reference indices.
            n_steps: The number of times steps to include.
            tile_size: The size of the tiles to extract given in units of overview grid.
        """
        ref_data = self.reference_meta[{"samples": ref_ind}]
        ref_time = ref_data.time.data
        ref_time = ref_time[np.isfinite(ref_time)]

        time_step = 2.0 * self.time_window
        start_ref = ref_time.min() - (n_steps + 1) * time_step
        end_ref = ref_time.max()

        samples = []

        mw_meta = {}
        for sat, data in self.microwave_meta.items():
            inds = (start_ref < data.time_max) * (data.time_min < end_ref)
            data = data[{"samples": inds}]
            mw_meta[sat] = data

        for geo_sat in self.input_satellites:

            geo_data = self.geo_meta[geo_sat]
            geo_slice = (
                ((start_ref - np.timedelta64(10, "m")) < geo_data.time.data) *
                (geo_data.time.data < (end_ref + np.timedelta64(10, "m")))
            )
            geo_data = geo_data[{"samples": geo_slice}]

            d_t = (geo_data.time - ref_data.time).data
            valid = geo_data.availability.data * (np.abs(d_t) < np.timedelta64(10, "m"))
            valid_geo = np.stack([data.availability.data.any(0) for data in mw_meta.values()]).sum(0)
            valid = valid * valid_geo
            cells = list(zip(*np.where(valid)))
            sze = tile_size
            cells = [
                cell for cell in cells
                if sze // 2 <= cell[1] and cell[1] <= N_CELLS_LAT - sze // 2
                and sze // 2 <= cell[2] and cell[2] <= N_CELLS_LON - sze // 2
                and 15 < cell[1] and cell[1] < 75
            ]


            cell_inds = np.random.permutation(len(cells))
            cells = [cells[ind] for ind in cell_inds]
            if subsample != 1:
                cells = cells[len(cells) // subsample]

            while len(cells):

                cell = cells[0]

                lat_slc = slice(cell[1] - sze // 2, cell[1] + sze // 2)
                lon_slc = slice(cell[2] - sze // 2, cell[2] + sze // 2)
                mw_meta_c = {
                    name: data[{"lat_cell": lat_slc, "lon_cell": lon_slc}]
                    for name, data in mw_meta.items()
                }

                obs_geo = []
                obs_mw = []
                mw_sensor = []

                time_geo = []
                time_mw = []

                x_jitter = np.random.randint(-MW_CELL // 2, MW_CELL // 2)
                y_jitter = np.random.randint(-MW_CELL // 2, MW_CELL // 2)

                lat_slc_mw = slice(
                    cell[1] - sze // 2 * MW_CELL + y_jitter,
                    cell[1] + sze // 2 * MW_CELL + y_jitter
                )
                lon_slc_mw = slice(
                    cell[2] - sze // 2 * MW_CELL + y_jitter,
                    cell[2] + sze // 2 * MW_CELL + y_jitter
                )
                lat_slc_geo = slice(
                    cell[1] - sze // 2 * GEO_CELL + y_jitter * 2,
                    cell[1] + sze // 2 * GEO_CELL + y_jitter * 2
                )
                lon_slc_geo = slice(
                    cell[2] - sze // 2 * GEO_CELL + y_jitter * 2,
                    cell[2] + sze // 2 * GEO_CELL + y_jitter * 2
                )

                for step in range(0, n_steps + 1):

                    slot_time = ref_data.time.data[cell[1:]] - step * time_step
                    slot_min = slot_time - self.time_window
                    slot_max = slot_time + self.time_window

                    d_t = np.abs(geo_data.time.data - slot_time)
                    geo_ind = np.argmin(d_t)
                    if d_t[geo_ind] < self.time_window:
                        geo_file = geo_data.filename.data[geo_ind]
                        geo_time = geo_data.time.data[geo_ind]
                        obs = self.load_geo_obs_slc(
                            self.path / geo_sat / geo_file,
                            lat_slc_geo,
                            lon_slc_geo
                        )
                        obs = slot_observations(obs, geo_sat)
                    else:
                        obs = np.nan * np.zeros_like(obs_geo[-1])

                    obs_geo.append(obs)
                    time_geo.append(geo_time)

                    M, N = obs.shape[1:]
                    obs_mw_s = np.nan * np.zeros((N_MW_SLOTS, M // 2, N // 2))
                    mw_sensor_s = -1.0 * np.ones_like(obs_mw_s[0])
                    mw_time = np.datetime64("NAT", "ns")

                    for sat_ind, (mw_sat, data) in enumerate(mw_meta_c.items()):

                        d_t = np.abs(slot_time - data.time.data)
                        mw_inds = np.where(d_t < self.time_window)[0]
                        if len(mw_inds) == 0:
                            continue
                        slot_data = data[{"samples": mw_inds[0]}]
                        mw_file = slot_data.filename.data
                        slot_times = slot_data.time.data
                        mw_time = slot_times[np.isfinite(slot_times)][0]
                        obs_s = slot_observations(
                            self.load_mw_obs_slc(
                                self.path / mw_sat / mw_file,
                                lat_slc_mw,
                                lon_slc_mw
                            ),
                            mw_sat
                        )
                        new = np.isnan(obs_mw_s) * np.isfinite(obs_s)
                        obs_mw_s[new] = obs_s[new]
                        mw_sensor_s[new.any(0)] = sat_ind

                    time_mw.append(mw_time)
                    obs_mw.append(obs_mw_s)
                    mw_sensor.append(mw_sensor_s)

                obs_geo = np.stack(obs_geo, axis=1)
                obs_mw = np.stack(obs_mw, axis=1)
                mw_sensor = np.stack(mw_sensor, axis=0)
                targ = self.load_target_precip_slc(
                    ref_ind,
                    lat_slc_mw,
                    lon_slc_mw
                )
                sample = xr.Dataset({
                    "obs_geo": (("channels_geo", "time", "y_geo", "x_geo"), obs_geo),
                    "obs_mw": (("channels_mw", "time", "y", "x"), obs_mw),
                    "mw_sensor": (("time", "y", "x"), mw_sensor.astype(np.int8)),
                    "time_mw": (("time"), np.array(time_mw).astype("datetime64[s]")),
                    "time_geo": (("time"), np.array(time_geo).astype("datetime64[s]")),
                    "surface_precip": (("y", "x"), targ),
                })
                sat_names = list(mw_meta)
                sample.attrs["microwave_satellites"] = sat_names
                samples.append(sample)

                # Remove cells covered by the observations
                new_cells = []
                cell_lower = cell[0] - tile_size // 2
                cell_upper = cell[0] + tile_size // 2
                cell_left = cell[1] - tile_size // 2
                cell_right = cell[1] + tile_size // 2
                for other_cell in cells[1:]:
                    if ((cell_lower <= other_cell[0]) and (other_cell[0] <= cell_upper) and (cell_left <= other_cell[1]) and (other_cell[0] <= cell_right)):
                        print("Removing cell :: ", other_cell, cell)
                        continue
                    new_cells.append(other_cell)
                cells = other_cells

        if len(samples) == 0:
            return None

        return xr.concat(samples, dim="samples")


    def extract_matches(self, ref_ind: int, subsample: int = 10) -> xr.Dataset:

        ref_data = self.reference_meta[{"samples": ref_ind}]
        ref_time = ref_data.time.data
        ref_time = ref_time[np.isfinite(ref_time)]
        start_ref = ref_time.min()
        end_ref = ref_time.max()

        samples = []

        for geo_sat in self.input_satellites:
            geo_data = self.geo_meta[geo_sat]
            geo_slice = (
                ((start_ref - np.timedelta64(10, "m")) < geo_data.time.data) *
                (geo_data.time.data < (end_ref + np.timedelta64(10, "m")))
            )
            geo_data = geo_data[{"samples": geo_slice}]
            d_t = (geo_data.time - ref_data.time).data
            valid = geo_data.availability.data * (np.abs(d_t) < np.timedelta64(10, "m"))
            cells = list(zip(*np.where(valid)))
            sze = 6
            cells = [
                cell for cell in cells
                if sze // 2 <= cell[1] and cell[1] <= N_CELLS_LAT - sze // 2
                and sze // 2 <= cell[2] and cell[2] <= N_CELLS_LON - sze // 2
                and 15 < cell[1] and cell[1] < 75
            ]

            cell_inds = np.random.choice(np.arange(len(cells)), len(cells) // subsample, replace=False)
            cells = [cells[ind] for ind in cell_inds]


            for cell_ind, cell in enumerate(cells):
                geo_file = geo_data.filename.data[cell[0]]
                obs = self.load_geo_obs(self.path / geo_sat / geo_file, *cell[1:], 4)
                targ = self.load_target_precip(ref_ind, cell[1], cell[2], 4)
                obs = slot_observations(obs, geo_sat)
                sample = xr.Dataset({
                    "obs_geo": (("channels_geo", "y_geo", "x_geo"), obs),
                    "surface_precip": (("y", "x"), targ),
                    "time_lag": d_t[*cell]
                })
                samples.append(sample)

        if len(samples) == 0:
            return None

        return xr.concat(samples, dim="samples")


    def extract_training_data_geo(
            self,
            output_path: Path,
            start_time: np.datetime64,
            end_time: np.datetime64,
            include_mw: bool = False,
            subsample: int = 10,
            randomize: bool = False
    ) -> None:
        """
        Extract training data from matched reference and geostationary observations.

        Args:
            output_path: The file path for the output file.
            start_time: The start time a which to start data extraction.
            end_time: The end time at which to end data extraction.
            include_mw: Whether to include observations from microwave sensors.
            subsample: Subsampling applied to thin the matched reference cells.
            randomize: Set to 'True' to randomize order of reference files.
        """
        from numcodecs.zarr3 import Blosc
        output_path = Path(output_path)

        compressor = Blosc(cname="zstd", clevel=4)
        encoding = {
            "obs_geo": {
                "chunks": (1, N_GEO_SLOTS, 320, 320),
                "compressors": compressor,
                "dtype": "int16",
                "scale_factor": 1.0,
                "_FillValue": np.int16(-32768),
            },
            "surface_precip":  {
                "chunks": (1, 160, 160),
                "compressors": compressor,
                "dtype": "uint16",
                "scale_factor": 0.01,
                "_FillValue": np.uint16(2 ** 16 - 1),
            },
        }
        if include_mw:
            encoding["obs_mw"] = {
                "chunks": (1, N_MW_SLOTS, 160, 160),
                "compressors": compressor,
                "dtype": "int16",
                "scale_factor": 1.0,
                "_FillValue": np.int16(-32768),
            }
            encoding["time_geo"] = {
                "dtype": "float32"
            }
            encoding["time_mw"] = {
                "dtype": "float32"
            }
        ref_meta = self.reference_meta
        ref_time = ref_meta.time
        in_range = (start_time <= ref_time) * (ref_time < end_time)

        ref_inds = sorted(list(np.unique(np.where(in_range.data)[0])))
        if randomize:
            ref_inds = np.random.permutation(ref_inds)

        for ref_ind in tqdm(ref_inds, "Extracting Training Samples"):
            if include_mw:
                samples = self.extract_matches_geo_mw(
                    ref_ind,
                    subsample=subsample,
                    n_steps=12
                )
                if samples is not None:
                    has_mw = np.isfinite(samples.obs_mw).any(("channels_mw", "time", "y", "x"))
                    samples = samples[{"samples": has_mw}]
            else:
                samples = self.extract_matches(ref_ind, subsample=subsample)

            if samples is not None:
                if output_path.exists():
                    samples.to_zarr(
                        output_path,
                        mode="a",
                        append_dim="samples"
                    )
                else:
                    samples.to_zarr(
                        output_path,
                        mode="a",
                        encoding=encoding,
                    )


    def extract_matches_mw(
            self,
            ref_ind: int,
            subsample: int = 10,
            tile_size: int = 4
    ) -> xr.Dataset:

        ref_data = self.reference_meta[{"samples": ref_ind}]
        ref_time = ref_data.time.data
        ref_time = ref_time[np.isfinite(ref_time)]
        start_ref = ref_time.min() - self.time_window
        end_ref = ref_time.max() + self.time_window

        samples = []

        for mw_sat in self.microwave_meta:

            mw_data = self.microwave_meta[mw_sat]

            time_min = mw_data.time_min
            time_max = mw_data.time_max
            inds = (start_ref <= time_max) * (time_min <= end_ref)
            mw_data = mw_data[{"samples": inds}]

            d_t = (mw_data.time - ref_data.time).data
            valid_mw = mw_data.availability.data * (np.abs(d_t) < self.time_window)
            mw_cells = list(zip(*np.where(valid_mw)))
            sze = tile_size
            mw_cells = {
                (cell[1], cell[2]): cell[0] for cell in mw_cells
                if sze // 2 <= cell[1] and cell[1] <= N_CELLS_LAT - sze // 2
                and sze // 2 <= cell[2] and cell[2] <= N_CELLS_LON - sze // 2
                and 15 < cell[1] and cell[1] < 75
            }

            if len(mw_cells) == 0:
                continue


            for geo_sat in self.geo_meta:
                geo_data = self.geo_meta[geo_sat]
                d_t = (geo_data.time - ref_data.time)
                inds = (start_ref <= geo_data.time) * (geo_data.time <= end_ref)
                geo_data = geo_data[{"samples": inds}]

                d_t = geo_data.time - ref_data.time
                valid_geo = geo_data.availability.data * (np.abs(d_t) < self.time_window)

                geo_cells = list(zip(*np.where(valid_geo)))
                geo_cells = [
                    cell for cell in geo_cells
                    if (cell[1], cell[2]) in mw_cells
                ]
                cell_inds = np.random.choice(
                    np.arange(len(geo_cells)),
                    max(len(geo_cells) // subsample, min(1, len(geo_cells))),
                    replace=False
                )
                geo_cells = [geo_cells[ind] for ind in cell_inds]


                for cell_ind, geo_cell in enumerate(geo_cells):
                    mw_ind = mw_cells[(geo_cell[1], geo_cell[2])]
                    mw_file = mw_data.filename.data[mw_ind]
                    obs_mw = slot_observations(
                        self.load_mw_obs(self.path / mw_sat / mw_file, *geo_cell[1:], 4),
                        mw_sat
                    )
                    valid_mw = np.isfinite(obs_mw).mean((-2, -1)).max()

                    geo_file = geo_data.filename.data[geo_cell[0]]
                    obs_geo = slot_observations(
                        self.load_geo_obs(self.path / geo_sat / geo_file, *geo_cell[1:], 4),
                        geo_sat
                    )
                    valid_geo = np.isfinite(obs_geo).mean((-2, -1)).max()

                    if (valid_mw < 0.5) and (valid_geo < 0.5):
                        continue

                    targ = self.load_target_precip(ref_ind, geo_cell[1], geo_cell[2], 4)
                    sample = xr.Dataset({
                        "obs_geo": (("channels_geo", "y_geo", "x_geo"), obs_geo),
                        "obs_mw": (("channels_mw", "y", "x"), obs_mw),
                        "surface_precip": (("y", "x"), targ),
                        "time_lag": d_t[*geo_cell]
                    })
                    samples.append(sample)

        if len(samples) == 0:
            return None

        return xr.concat(samples, dim="samples")

    def extract_training_data_mw(
            self,
            output_path: Path,
            start_time: np.datetime64,
            end_time: np.datetime64,
            subsample: int = 10
    ):
        from numcodecs.zarr3 import Blosc
        output_path = Path(output_path)

        compressor = Blosc(cname="zstd", clevel=4)
        encoding = {
            "obs_geo": {
                "chunks": (1, N_GEO_SLOTS, 320, 320),
                "compressors": compressor,
                "dtype": "int16",
                "scale_factor": 0.01,
                "_FillValue": np.int16(-32768),
            },
            "surface_precip":  {
                "chunks": (1, 160, 160),
                "compressors": compressor,
                "dtype": "uint16",
                "scale_factor": 0.01,
                "_FillValue": np.uint16(2 ** 16 - 1),
            },
            "obs_mw": {
                "chunks": (1, N_MW_SLOTS, 160, 160),
                "compressors": compressor,
                "dtype": "int16",
                "scale_factor": 0.01,
                "_FillValue": np.int16(-32768),
            }
        }

        ref_meta = self.reference_meta
        ref_time = ref_meta.time
        in_range = (start_time <= ref_time) * (ref_time < end_time)
        ref_inds = sorted(list(np.unique(np.where(in_range.data)[0])))
        for ref_ind in tqdm(ref_inds, "Extracting Training Samples"):
            samples = self.extract_matches_mw(ref_ind, tile_size=6, subsample=subsample)
            if samples is not None:
                if output_path.exists():
                    samples.to_zarr(
                        output_path,
                        mode="a",
                        append_dim="samples"
                    )
                else:
                    samples.to_zarr(
                        output_path,
                        mode="a",
                        encoding=encoding,
                    )


    def load_input_data(
            self,
            time: np.datetime64,
            bounds: Tuple[float, float, float, float]=(-180., -90.0, 180.0, 90.0),
            n_steps: int = 0
    ):
        """
        Load retrieval input data for a given reference time.

        Args:
            time: A numpy.datetype64 object specifying the reference time for which
                to load the retrieval input data.
            bounds: A tuple ``(lon_min, lat_min, lon_max, lat_max)`` defining a spatial
                bounding box for the data to load.
            n_steps: The number of timesteps to load.

        Return:
            A dictionary holding the input data as well as the output grid
            coordinates.
        """
        lon_min, lat_min, lon_max, lat_max = bounds
        ref_meta = self.reference_meta

        lons = np.linspace(-180, 180, 181)
        lats = np.linspace(90, -90, 91)

        lon_mask = (lon_min <= lons) * (lons <= lon_max)
        lon_inds = np.where(lon_mask.data)[0]
        lon_start = max(0, lon_inds[0] - 1)
        lon_end = min(ref_meta.lon_cell.size - 1, lon_inds[-1] + 1)

        lat_mask = (lat_min <= lats) * (lats <= lat_max)
        lat_inds = np.where(lat_mask.data)[0]
        lat_start = max(0, lat_inds[0] - 1)
        lat_end = min(ref_meta.lat_cell.size - 1, lat_inds[-1] + 1)

        times = time - 2.0 * self.time_window * np.arange(0, n_steps + 1)
        time_max = times[0] + self.time_window
        time_min = times[-1] - self.time_window

        mw_meta = {}
        lon_slc = slice(lon_start, lon_end)
        lat_slc = slice(lat_start, lat_end)
        for sat, data in self.microwave_meta.items():
            inds = (time_min < data.time_max) * (data.time_min < time_max)
            data = data[{"samples": inds, "lon_cell": lon_slc, "lat_cell": lat_slc}]
            mw_meta[sat] = data

        geo_avail = []
        for geo_sat in self.input_satellites:
            if not geo_sat in self.geo_meta:
                continue
            geo_data = self.geo_meta[geo_sat]
            geo_slice = (
                ((times[0] - self.time_window) < geo_data.time.data) *
                (geo_data.time.data < (times[0] + self.time_window))
            )
            geo_data = geo_data[{"samples": geo_slice, "lon_cell": lon_slc, "lat_cell": lat_slc}]
            if 0 < geo_data.samples.size:
                geo_avail.append(geo_data[{"samples": 0}].availability.data.sum())
            else:
                geo_avail.append(0)

        geo_ind = np.argmax(geo_avail)
        geo_sat = self.input_satellites[geo_ind]
        geo_data = self.geo_meta[geo_sat]
        geo_slice = (
            ((times[-1] - self.time_window) < geo_data.time.data) *
            (geo_data.time.data < (times[0] + self.time_window))
        )
        geo_data = geo_data[{"samples": geo_slice, "lon_cell": lon_slc, "lat_cell": lat_slc}]

        obs_geo = []
        time_geo = []
        obs_mw = []
        time_mw = []

        for step, slot_time in enumerate(times):

            slot_min = slot_time - self.time_window
            slot_max = slot_time + self.time_window

            d_t = np.abs(geo_data.time.data - slot_time)
            if 0 < len(d_t) and d_t.min() <= self.time_window:
                geo_ind = np.argmin(d_t)
                geo_file = geo_data.filename.data[geo_ind]
                geo_time = geo_data.time.data[geo_ind]
                lat_slc_geo = slice(GEO_CELL * lat_slc.start, GEO_CELL * lat_slc.stop)
                lon_slc_geo = slice(GEO_CELL * lon_slc.start, GEO_CELL * lon_slc.stop)
                obs = self.load_geo_obs_slc(
                    self.path / geo_sat / geo_file,
                    lat_slc_geo,
                    lon_slc_geo
                )
                obs = slot_observations(obs, geo_sat)
            else:
                obs = np.nan * np.zeros_like(obs_geo[-1])

            obs_geo.append(obs)
            time_geo.append(geo_time)

            # Add microwave observations.
            M, N = obs.shape[1:]
            obs_mw_s = np.nan * np.zeros((N_MW_SLOTS, M // 2, N // 2))
            mw_time = np.datetime64("NAT", "ns")

            for mw_sat, data in mw_meta.items():

                d_t = np.abs(slot_time - data.time.data)
                if len(d_t) == 0:
                    continue
                mw_inds = np.where(d_t <= self.time_window)[0]
                if len(mw_inds) == 0:
                    continue
                slot_data = data[{"samples": mw_inds[0]}]
                mw_file = slot_data.filename.data
                slot_times = slot_data.time.data
                mw_time = slot_times[np.isfinite(slot_times)][0]

                lat_slc_mw = slice(MW_CELL * lat_slc.start, MW_CELL * lat_slc.stop)
                lon_slc_mw = slice(MW_CELL * lon_slc.start, MW_CELL * lon_slc.stop)

                obs_s = slot_observations(
                    self.load_mw_obs_slc(self.path / mw_sat / mw_file, lat_slc_mw, lon_slc_mw),
                    mw_sat
                )
                new = np.isnan(obs_mw_s) * np.isfinite(obs_s)
                time_mask = np.abs(slot_times - slot_time) <= self.time_window
                time_mask = time_mask.repeat(MW_CELL, 0).repeat(MW_CELL, 1)
                mask = new * time_mask[None]
                obs_mw_s[mask] = obs_s[mask]

            time_mw.append(mw_time)
            obs_mw.append(obs_mw_s)

        obs_geo = np.stack(obs_geo, axis=1)
        time_geo = np.stack(time_mw)
        obs_mw = np.stack(obs_mw, axis=1)
        time_mw = np.stack(time_mw)

        inpt = {
            "geo": obs_geo,
            "time_geo": time_geo,
            "mw": obs_mw,
            "time_mw": time_mw
        }

        lat_slc_mw = slice(MW_CELL * lat_slc.start, MW_CELL * lat_slc.stop)
        lon_slc_mw = slice(MW_CELL * lon_slc.start, MW_CELL * lon_slc.stop)
        grid = get_default_grid()[::2, ::2]
        lons, lats = grid[lat_slc_mw, lon_slc_mw].get_lonlats()
        inpt["longitude"] = lons
        inpt["latitude"] = lats

        return inpt


    def run_retrieval(
            self,
            model: nn.Module,
            time: np.datetime64,
            bnds: Tuple[float, float, float, float] = (-180, -90, 180, 90),
            device: str = "cuda",
            dtype: torch.dtype = torch.float32
    ) -> xr.Dataset:
        """
        Run retrieval for given output time.

        Args:
            model: The trained Argos retrieval model.
            time: The valid retrieval time.
            bnds: An optional tuple of the form
                ``(lon_min, lat_min, lon_max, lat_max)`` specifying a
                rectangular longitude-latitude bounding box.
            device: The device on which to run the retrieval.
            dtype: The dtype to use for inference.

        Return:
            An xarray.Dataset containing the retrieval results.
        """
        lon_min, lat_min, lon_max, lat_max = bnds
        input_data = self.load_input_data(
            time - np.timedelta64(15, "m"),
            (lon_min, lat_min, lon_max, lat_max),
            n_steps=12
        )
        lons_in = input_data["longitude"]
        lats_in = input_data["latitude"]
        inputs = ["mw", "geo"]
        input_data = {
            name: torch.tensor(input_data[name])[None] for name in inputs
        }
        print({name: np.where(torch.isfinite(tnsr).any(0).any(0).any(1).any(1)) for name, tnsr in input_data.items()})

        inference_config = InferenceConfig.parse(
            model.output_config,
            {
                "batch_size": 16,
                "tile_size": 320,
                "spatial_overlap": 80,
                "retrieval_output": {
                    "surface_precip": {
                        "surface_precip": "ExpectedValue"
                    }
                }
            }
        )
        res = run_inference(
            model,
            input_data,
            inference_config,
            device=device,
            dtype=dtype
        )[0]
        results = xr.Dataset({
            "latitude": (("latitude",), lats_in[:, 0]),
            "longitude": (("longitude",), lons_in[0]),
            "surface_precip": (("latitude", "longitude"), res.surface_precip.data)
        })
        return results

    # ------------------------------------------------------------------
    # Metadata loading
    # ------------------------------------------------------------------
    def _list_stores(self, name: str) -> List[Path]:
        """
        List a dataset's ``.zarr`` stores by globbing its sub-directory.

        This is only used when an index has to be (re)computed; on the cached
        path the store filenames are taken from ``index_<name>.nc`` instead,
        avoiding the slow directory listing over the network filesystem.
        """
        return sorted((self.path / name).glob("*.zarr"))

    def _load_indices(self, satellites, compute) -> Dict[str, xr.Dataset]:
        """
        Load (or compute and cache) the per-satellite index of each named dataset.

        Returns a mapping of name to its index dataset (availability and time
        only; normalization stats are kept in separate files under
        ``.argos/stats/``). Both the index and the stats are (re)computed if
        either is missing.
        """
        indices = {}
        for name in satellites:
            index_ok = self._index_path(name).exists()
            stats_ok = self._stats_path(name).exists()
            if not index_ok or not stats_ok:
                meta = compute(name, self._list_stores(name))
                self._write_index(name, meta)
                self._write_stats(name, meta)
            else:
                meta = self._read_index(name)

            if "lat_cell" in meta.time.dims:
                time_min = meta.time.min(("lat_cell", "lon_cell"), skipna=True)
                time_max = meta.time.max(("lat_cell", "lon_cell"), skipna=True)
                meta["time_min"] = time_min
                meta["time_max"] = time_max

            if meta is not None and meta.sizes["samples"] > 0:
                indices[name] = meta.drop_vars(
                    ["obs_min", "obs_max"], errors="ignore"
                )
        return indices

    @cached_property
    def geo_meta(self) -> Dict[str, xr.Dataset]:
        """
        Per-satellite availability and acquisition time of the geostationary inputs.

        A mapping of satellite name to its own :class:`xarray.Dataset` (kept
        separate, not concatenated across satellites). Each dataset holds
        ``availability`` (``(samples, lat_cell, lon_cell)`` boolean), the scalar
        ``time`` (``(samples,)`` ``datetime64[ns]``), the per-channel
        ``obs_min``/``obs_max`` statistics and a ``filename`` coordinate (the
        full store path is built on the fly with :meth:`_store_path`). The
        per-satellite metadata is cached to ``index_<satellite>.nc`` and loaded
        from there on subsequent runs (see :meth:`recompute_indices` to refresh).
        """
        return self._load_indices(self.input_satellites, self._compute_geo_meta)

    def _compute_geo_meta(self, satellite: str, files: List[Path]) -> xr.Dataset:
        """Read the availability and acquisition time of one satellite's stores."""
        sensor = satellite  # local alias for log messages / tqdm labels
        LOGGER.info(
            "Loading metadata for input satellite '%s' (%d files).", sensor, len(files)
        )
        names: List[str] = []
        avail: List[np.ndarray] = []
        time: List[np.datetime64] = []
        obs_min: List[np.ndarray] = []
        obs_max: List[np.ndarray] = []
        for rec in tqdm(files, desc=f"Loading {sensor} metadata", unit="file"):
            try:
                store = zarr.open_group(str(rec), mode="r")
                availability = np.asarray(store["availability"][:]) > 0
                # Prefer the stored acquisition time, fall back to the name.
                stored = np.asarray(store["time"][...])
                acq = (
                    stored.astype("datetime64[ns]")
                    if stored.size == 1
                    else _parse_timestamp(rec)
                )
            except Exception as exc:  # noqa: BLE001 - skip unreadable stores.
                LOGGER.warning("Skipping input store '%s': %s", rec, exc)
                continue
            if acq is None:
                LOGGER.warning("No timestamp for input store '%s'.", rec)
                continue
            names.append(rec.name)
            avail.append(availability)
            time.append(np.datetime64(acq, "ns"))
            if "obs_min" in store:
                obs_min.append(np.asarray(store["obs_min"][:], dtype=np.float32))
                obs_max.append(np.asarray(store["obs_max"][:], dtype=np.float32))
        LOGGER.info(
            "Loaded metadata for %d/%d '%s' stores.", len(names), len(files), sensor
        )
        availability = (
            np.stack(avail)
            if avail
            else np.empty((0, N_CELLS_LAT, N_CELLS_LON), dtype=bool)
        )
        data_vars = {
            "availability": (
                ("samples", "lat_cell", "lon_cell"),
                availability.astype("int8"),
            ),
            "time": ("samples", np.array(time, dtype="datetime64[ns]")),
        }
        if len(obs_min) == len(names) and obs_min:
            data_vars["obs_min"] = (("samples", "channel"), np.stack(obs_min))
            data_vars["obs_max"] = (("samples", "channel"), np.stack(obs_max))
        return xr.Dataset(
            data_vars,
            coords={"filename": ("samples", np.array(names, dtype=object))},
        )

    @cached_property
    def reference_meta(self) -> xr.Dataset:
        """
        Availability and per-cell scan time of the reference stores.

        A single :class:`xarray.Dataset` (the reference is one dataset) holding
        ``availability`` (``(samples, lat_cell, lon_cell)`` boolean), ``time``
        (``(samples, lat_cell, lon_cell)`` ``datetime64[ns]``, ``NaT`` where no
        data was observed) and a ``filename`` coordinate. Cached to
        ``index_<reference_name>.nc`` (see :meth:`recompute_indices`).
        """
        name = self.reference_name
        meta = self._read_index(name)
        if meta is None:
            files = self._list_stores(name)
            meta = self._compute_reference_meta(name, files)
            self._write_index(name, meta)
            self._write_stats(name, meta)
        return meta

    @cached_property
    def microwave_meta(self) -> Dict[str, xr.Dataset]:
        """
        Per-sensor availability and per-cell scan time of the microwave inputs.

        Like :attr:`geo_meta`, but each per-sensor dataset has a per-cell ``time``
        (``(samples, lat_cell, lon_cell)``, ``NaT`` where no data was observed)
        on the reference grid. Empty if there are no microwave stores.
        """
        return self._load_indices(
            self.microwave_satellites, self._compute_reference_meta
        )

    @property
    def normalization_stats(self) -> Dict[str, Dict[str, np.ndarray]]:
        """
        Per-sensor input normalization statistics.

        A mapping of input sensor name to ``{"min": ..., "max": ...}``, each a
        per-channel array giving the minimum and maximum observed value across
        all of the sensor's stores (in the sensor's stored channel order). Used
        by :meth:`__getitem__` to scale the inputs to ``[0, 1]`` when
        ``normalize`` is enabled. Computed once with the sample index and stored
        in its cache.
        """
        return self.samples.norm_stats

    @staticmethod
    def _sensor_type(name: str) -> str:
        """Sensor instrument name for a satellite instance (e.g. ``'ABI'`` for ``'goes16'``)."""
        return get_satellite(name).sensor

    def _compute_normalization_stats(self) -> Dict[str, Dict[str, np.ndarray]]:
        """Per-channel min/max keyed by sensor type, aggregated across all instances."""
        type_mins: Dict[str, List[np.ndarray]] = {}
        type_maxs: Dict[str, List[np.ndarray]] = {}
        for sensor in (*self.input_satellites, *self.microwave_satellites):
            ds = self._read_stats(sensor)
            if ds is None or "obs_min" not in ds:
                continue
            stype = self._sensor_type(sensor)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                type_mins.setdefault(stype, []).append(
                    np.nanmin(ds["obs_min"].values, axis=0)
                )
                type_maxs.setdefault(stype, []).append(
                    np.nanmax(ds["obs_max"].values, axis=0)
                )
        stats = {}
        for stype in type_mins:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                stats[stype] = {
                    "min": np.nanmin(type_mins[stype], axis=0),
                    "max": np.nanmax(type_maxs[stype], axis=0),
                }
        return stats

    def _compute_reference_meta(self, name: str, files: List[Path]) -> xr.Dataset:
        """Read the availability and per-cell scan time of the reference stores."""
        LOGGER.info(
            "Loading metadata for reference '%s' (%d files).", name, len(files)
        )
        names: List[str] = []
        avail: List[np.ndarray] = []
        time: List[np.ndarray] = []
        obs_min: List[np.ndarray] = []
        obs_max: List[np.ndarray] = []
        for rec in tqdm(files, desc=f"Loading {name} metadata", unit="file"):
            try:
                store = zarr.open_group(str(rec), mode="r")
                availability = np.asarray(store["availability"][:]) > 0
                raw = np.asarray(store["time"][:]).astype("int64")
                times = raw.astype("datetime64[ns]")
                # A scan time of 0 (the epoch) marks cells without data.
                times[raw == 0] = np.datetime64("NaT")
                max_time = times[np.isfinite(times)].max()
            except Exception as exc:  # noqa: BLE001 - skip unreadable stores.
                LOGGER.warning("Skipping reference store '%s': %s", rec, exc)
                continue
            names.append(rec.name)
            avail.append(availability)
            time.append(times)
            # Microwave stores carry per-channel obs statistics; the reference
            # (surface precipitation) store does not.
            if "obs_min" in store:
                obs_min.append(np.asarray(store["obs_min"][:], dtype=np.float32))
                obs_max.append(np.asarray(store["obs_max"][:], dtype=np.float32))
        LOGGER.info(
            "Loaded metadata for %d/%d '%s' stores.", len(names), len(files), name
        )
        availability = (
            np.stack(avail)
            if avail
            else np.empty((0, N_CELLS_LAT, N_CELLS_LON), dtype=bool)
        )
        times = (
            np.stack(time)
            if time
            else np.empty((0, N_CELLS_LAT, N_CELLS_LON), dtype="datetime64[ns]")
        )
        data_vars = {
            "availability": (
                ("samples", "lat_cell", "lon_cell"),
                availability.astype("int8"),
            ),
            "time": (("samples", "lat_cell", "lon_cell"), times),
        }
        if len(obs_min) == len(names) and obs_min:
            data_vars["obs_min"] = (("samples", "channel"), np.stack(obs_min))
            data_vars["obs_max"] = (("samples", "channel"), np.stack(obs_max))
        return xr.Dataset(
            data_vars,
            coords={"filename": ("samples", np.array(names, dtype=object))},
        )

    @staticmethod
    def _as_str(value) -> str:
        """Coerce a coordinate value to a plain ``str`` (decoding bytes)."""
        if isinstance(value, bytes):
            return value.decode()
        return str(value)

    def _store_path(self, name, filename) -> Path:
        """Reconstruct a store path from its sensor name and filename."""
        return self.path / self._as_str(name) / self._as_str(filename)

    # ------------------------------------------------------------------
    # Index caching
    # ------------------------------------------------------------------
    @property
    def _indices_dir(self) -> Path:
        """Directory for compressed availability / scan-time index files."""
        return self.path / ".argos" / "indices"

    @property
    def _stats_dir(self) -> Path:
        """Directory for per-satellite normalization statistics files."""
        return self.path / ".argos" / "stats"

    def _index_path(self, name: str) -> Path:
        return self._indices_dir / f"{name}.nc"

    def _stats_path(self, name: str) -> Path:
        return self._stats_dir / f"{name}.nc"

    def _read_index(self, name: str) -> Optional[xr.Dataset]:
        """Load a cached availability/time index, or ``None`` if absent."""
        path = self._index_path(name)
        if not path.exists():
            return None
        with xr.open_dataset(path) as ds:
            meta = ds.load()
        LOGGER.info(
            "Loaded cached index for '%s' from '%s' (%d stores).",
            name, path, meta.sizes["samples"],
        )
        return meta

    def _write_index(self, name: str, meta: xr.Dataset) -> None:
        """Write the availability/time index to ``.argos/indices/`` with compression."""
        if meta.sizes["samples"] == 0:
            return
        path = self._index_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        index_ds = meta.drop_vars(["obs_min", "obs_max"], errors="ignore")
        encoding = {
            v: {"zlib": True, "complevel": 4}
            for v in index_ds.data_vars
        }
        index_ds.to_netcdf(path, encoding=encoding)
        LOGGER.info("Wrote index for '%s' to '%s'.", name, path)

    def _read_stats(self, name: str) -> Optional[xr.Dataset]:
        """Load a cached normalization-stats dataset, or ``None`` if absent."""
        path = self._stats_path(name)
        if not path.exists():
            return None
        with xr.open_dataset(path) as ds:
            return ds.load()

    def _write_stats(self, name: str, meta: xr.Dataset) -> None:
        """Write per-file obs_min/obs_max to ``.argos/stats/``."""
        if "obs_min" not in meta:
            return
        path = self._stats_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        stats_ds = meta[["obs_min", "obs_max"]]
        stats_ds.to_netcdf(path)
        LOGGER.info("Wrote normalization stats for '%s' to '%s'.", name, path)

    def recompute_indices(self) -> None:
        """
        Delete cached indices and stats and recompute them from the stores.

        This discards the files under ``.argos/indices/`` and ``.argos/stats/``
        as well as the sample-index cache, so the next access re-reads all
        stores and rebuilds everything.
        """
        names = (
            *self.input_satellites,
            *self.microwave_satellites,
            self.reference_name,
        )
        for name in names:
            for path in (self._index_path(name), self._stats_path(name)):
                if path.exists():
                    path.unlink()
                    LOGGER.info("Removed cached file '%s'.", path)
        for attr in (
            "geo_meta", "microwave_meta", "reference_meta",
            "_reference_grid",
        ):
            self.__dict__.pop(attr, None)

    @cached_property
    def _reference_grid(self) -> Tuple[np.ndarray, np.ndarray]:
        """The (latitude, longitude) arrays of the global reference grid."""
        first = self._store_path(
            self.reference_name, self.samples.ref_filenames[0]
        )
        store = zarr.open_group(str(first), mode="r")
        return (
            np.asarray(store["latitude"][:]).astype(np.float32),
            np.asarray(store["longitude"][:]).astype(np.float32),
        )


    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    @cached_property
    def _grid_latlon(self) -> Tuple[np.ndarray, np.ndarray]:
        """The (latitude, longitude) arrays of the reference grid (from a store)."""
        first = self.reference_files[self.reference_name][0]
        store = zarr.open_group(str(first), mode="r")
        return (
            np.asarray(store["latitude"][:]).astype(np.float32),
            np.asarray(store["longitude"][:]).astype(np.float32),
        )

    @staticmethod
    def _coord_window(axis: np.ndarray, lo: float, hi: float) -> Tuple[int, int]:
        """Half-open index range ``[start, end)`` of ``axis`` covering ``[lo, hi]``."""
        within = np.where((axis >= lo) & (axis <= hi))[0]
        if within.size == 0:
            return 0, 0
        return int(within.min()), int(within.max()) + 1

    @staticmethod
    def _tile_starts(begin: int, end: int, tile: int, stride: int, limit: int) -> List[int]:
        """Tile start indices covering ``[begin, end)`` with windows inside ``limit``."""
        if tile >= limit:
            return [0]
        starts = list(range(begin, end, stride)) or [begin]
        if starts[-1] + tile < end:  # make sure the far edge is covered
            starts.append(end - tile)
        return sorted({min(max(s, 0), limit - tile) for s in starts})

    @staticmethod
    def _accumulate_tile(
        acc, wgt, pred, window, tr0, tc0, tile, r_start, c_start, r_end, c_end
    ) -> None:
        """Blend a tile's prediction into the region accumulators via ``window``."""
        rr0, rr1 = max(tr0, r_start), min(tr0 + tile, r_end)
        cc0, cc1 = max(tc0, c_start), min(tc0 + tile, c_end)
        if rr1 <= rr0 or cc1 <= cc0:
            return
        tile_rows, tile_cols = slice(rr0 - tr0, rr1 - tr0), slice(cc0 - tc0, cc1 - tc0)
        acc_rows = slice(rr0 - r_start, rr1 - r_start)
        acc_cols = slice(cc0 - c_start, cc1 - c_start)
        p = pred[tile_rows, tile_cols]
        w = window[tile_rows, tile_cols]
        valid = np.isfinite(p)
        acc[acc_rows, acc_cols] += np.where(valid, p * w, 0.0)
        wgt[acc_rows, acc_cols] += np.where(valid, w, 0.0)

    @staticmethod
    def _merge_aux_tile(
        age_acc, sensor_acc, tile_age, tile_sensor,
        tr0, tc0, tile, r_start, c_start, r_end, c_end,
    ) -> None:
        """
        Merge a tile's per-pixel age/sensor fields into the region accumulators.

        Unlike the (continuous) prediction, these fields are categorical, so
        overlapping tiles are resolved by keeping the most recent observation
        (smallest age) per pixel rather than by blending.
        """
        rr0, rr1 = max(tr0, r_start), min(tr0 + tile, r_end)
        cc0, cc1 = max(tc0, c_start), min(tc0 + tile, c_end)
        if rr1 <= rr0 or cc1 <= cc0:
            return
        tile_rows, tile_cols = slice(rr0 - tr0, rr1 - tr0), slice(cc0 - tc0, cc1 - tc0)
        acc_rows = slice(rr0 - r_start, rr1 - r_start)
        acc_cols = slice(cc0 - c_start, cc1 - c_start)
        sub_age = tile_age[tile_rows, tile_cols]
        sub_sensor = tile_sensor[tile_rows, tile_cols]
        current = age_acc[acc_rows, acc_cols]
        better = np.isfinite(sub_age) & (~np.isfinite(current) | (sub_age < current))
        age_acc[acc_rows, acc_cols][better] = sub_age[better]
        sensor_acc[acc_rows, acc_cols][better] = sub_sensor[better]

    def infer(
        self,
        model: "torch.nn.Module",
        target_time: Union[str, np.datetime64],
        bounds: Tuple[float, float, float, float],
        tile_size: Optional[int] = None,
        overlap: int = 0,
        n_steps: int = 1,
        step: np.timedelta64 = np.timedelta64(20, "m"),
        tolerance: Optional[np.timedelta64] = None,
        geo_only: bool = False,
        device: Optional[Union[str, "torch.device"]] = None,
    ) -> xr.Dataset:
        """
        Run tiled inference for a target time over a lon/lat bounding box.

        The bounding box (on the reference 0.05-degree grid) is covered with
        overlapping ``tile_size`` tiles, stepping by ``tile_size - overlap``. For
        every tile the geostationary and microwave observations available around
        ``target_time`` are loaded -- as a temporal stack of ``n_steps`` frames,
        ``step`` apart and ending at ``target_time`` -- slotted exactly as for
        training, and passed through ``model``. Per-tile point predictions (the
        posterior mean of quantile outputs) are blended back together with a Hann
        window and returned as a gridded field.

        Args:
            model: The trained model, taking the ``{"geo", "mw"}`` input dict.
            target_time: The time to run the retrieval for (the last frame).
            bounds: The bounding box as ``(lon_ll, lat_ll, lon_ur, lat_ur)`` --
                the lower-left and upper-right longitude/latitude corners.
            tile_size: Side length of the (square) reference tile in reference
                pixels. Defaults to the dataset's ``tile_size``.
            overlap: Overlap between neighbouring tiles in reference pixels.
            n_steps: Number of time steps (frames) to load. The last frame is at
                ``target_time`` and earlier frames are ``step`` apart before it;
                ``n_steps == 1`` gives a single (non-temporal) input.
            step: Time between frames (``numpy.timedelta64``; default 20 minutes).
            tolerance: Maximum offset between an observation and a frame time for
                it to fill the frame (default ``step / 2``).
            geo_only: If ``True``, run the retrieval on the geostationary
                observations alone: no microwave observations are loaded and the
                ``mw`` input stays all-``NaN`` (which the model treats as
                missing).
            device: Device to run the model on. Defaults to the model's device.

        Returns:
            An :class:`xarray.Dataset` with the retrieved ``surface_precip`` on the
            reference grid, with ``latitude``/``longitude`` coordinates spanning
            the bounding box and a scalar ``time`` coordinate. Two auxiliary
            per-pixel fields describe the microwave input: ``mw_age``, the age (in
            minutes before ``target_time``, based on the frame times) of the most
            recent microwave observation covering the pixel (``NaN`` where none),
            and ``mw_sensor``, the index into ``microwave_satellites`` (listed in the
            variable's ``sensors`` attribute) of the sensor that provided it
            (``-1`` where none). Where tiles overlap, the most recent observation
            wins.
        """
        tile = int(self.tile_size if tile_size is None else tile_size)
        overlap = int(overlap)
        n_steps = int(n_steps)
        if not 0 <= overlap < tile:
            raise ValueError("overlap must satisfy 0 <= overlap < tile_size.")
        if n_steps < 1:
            raise ValueError("n_steps must be >= 1.")
        step = np.timedelta64(step)
        tolerance = np.timedelta64(step / 2 if tolerance is None else tolerance)
        target = np.datetime64(target_time, "ns")
        temporal = n_steps > 1
        # Frame times: ``n_steps`` slots ``step`` apart, ending at ``target``.
        slot_times = [target - (n_steps - 1 - s) * step for s in range(n_steps)]

        if device is None:
            try:
                device = next(model.parameters()).device
            except StopIteration:
                device = torch.device("cpu")
        device = torch.device(device)
        model = model.to(device).eval()

        # Map the bounding box to a reference-grid window and tile it.
        latitude, longitude = self._grid_latlon
        lon_ll, lat_ll, lon_ur, lat_ur = bounds
        r_start, r_end = self._coord_window(latitude, lat_ll, lat_ur)
        c_start, c_end = self._coord_window(longitude, lon_ll, lon_ur)
        if r_end <= r_start or c_end <= c_start:
            raise ValueError("The bounding box does not intersect the reference grid.")
        ref_rows, ref_cols = latitude.shape[0], longitude.shape[0]
        obs_size = tile * RESOLUTION_RATIO
        stride = tile - overlap
        row_starts = self._tile_starts(r_start, r_end, tile, stride, ref_rows)
        col_starts = self._tile_starts(c_start, c_end, tile, stride, ref_cols)

        # Restrict the metadata to the stores relevant for the target time window,
        # so the per-tile search stays cheap.
        window_lo = min(slot_times) - tolerance
        window_hi = max(slot_times) + tolerance
        geo_pool = {}
        for sensor, meta in self.geo_meta.items():
            times = meta["time"].values
            sel = (times >= window_lo) & (times <= window_hi)
            if sel.any():
                geo_pool[sensor] = (
                    times[sel],
                    meta["filename"].values[sel],
                    meta["availability"].values.astype(bool)[sel],
                )
        # With ``geo_only`` the microwave pool stays empty, so no microwave
        # observations are loaded and the ``mw`` input remains all-NaN.
        mw_pool = {}
        if not geo_only:
            for sensor, meta in self.microwave_meta.items():
                times = meta["time"].values
                avail = meta["availability"].values.astype(bool)
                in_win = (
                    avail
                    & ~np.isnat(times)
                    & (times >= window_lo)
                    & (times <= window_hi)
                )
                sel = in_win.reshape(times.shape[0], -1).any(axis=1)
                if sel.any():
                    mw_pool[sensor] = (
                        times[sel], meta["filename"].values[sel], avail[sel]
                    )

        # Normalization statistics, computed from the metadata indices so that
        # inference does not need the (reference-granule) sample index.
        norm_stats = self._compute_normalization_stats() if self.normalize else {}

        # Trapezoidal blending window: linear ramp over the overlap region, flat (1.0) in the interior.
        taper = np.ones(tile, dtype=np.float64)
        if overlap > 0:
            ramp = np.linspace(0.0, 1.0, overlap + 1)[1:]
            taper[:overlap] = ramp
            taper[tile - overlap:] = ramp[::-1]
        window = np.outer(taper, taper)

        acc = np.zeros((r_end - r_start, c_end - c_start), dtype=np.float64)
        wgt = np.zeros_like(acc)
        # Auxiliary per-pixel fields: age (minutes before ``target_time``) and
        # sensor index of the most recent microwave observation covering a pixel.
        step_minutes = float(step / np.timedelta64(1, "m"))
        sensor_index = {s: i for i, s in enumerate(self.microwave_satellites)}
        age_acc = np.full(acc.shape, np.nan, dtype=np.float32)
        sensor_acc = np.full(acc.shape, -1, dtype=np.int16)

        for tr0 in tqdm(row_starts, desc="Inferring tiles", unit="row"):
            for tc0 in col_starts:
                geo_scene, mw_scene, mw_frame_sensors, has_valid = (
                    self._load_inference_tile(
                        tr0, tc0, tile, obs_size, slot_times, tolerance,
                        geo_pool, mw_pool, norm_stats,
                    )
                )
                if not has_valid:
                    continue

                # Per-pixel microwave age/sensor fields for this tile. Iterating
                # frames oldest-to-newest makes the most recent observation win.
                tile_age = np.full((tile, tile), np.nan, dtype=np.float32)
                tile_sensor = np.full((tile, tile), -1, dtype=np.int16)
                covered = np.isfinite(mw_scene).any(axis=0)  # (n_steps, tile, tile)
                for s in range(n_steps):
                    if mw_frame_sensors[s] is None:
                        continue
                    here = covered[s]
                    tile_age[here] = (n_steps - 1 - s) * step_minutes
                    tile_sensor[here] = sensor_index[mw_frame_sensors[s]]
                self._merge_aux_tile(
                    age_acc, sensor_acc, tile_age, tile_sensor,
                    tr0, tc0, tile, r_start, c_start, r_end, c_end,
                )
                if temporal:
                    geo = torch.from_numpy(geo_scene[None])
                    mw = torch.from_numpy(mw_scene[None])
                else:
                    geo = torch.from_numpy(geo_scene[:, 0][None])
                    mw = torch.from_numpy(mw_scene[:, 0][None])
                inpt = {"geo": geo.to(device), "mw": mw.to(device)}
                with torch.no_grad():
                    out = model(inpt)
                sp = out["surface_precip"] if isinstance(out, dict) else out
                if hasattr(sp, "expected_value"):
                    sp = sp.expected_value()
                pred = (
                    torch.as_tensor(sp).detach().to("cpu", torch.float32).numpy()
                ).reshape(tile, tile)
                self._accumulate_tile(
                    acc, wgt, pred, window, tr0, tc0, tile,
                    r_start, c_start, r_end, c_end,
                )

        with np.errstate(invalid="ignore"):
            result = np.where(wgt > 0, acc / wgt, np.nan).astype(np.float32)

        results = xr.Dataset(
            {
                "surface_precip": (("latitude", "longitude"), result),
                "mw_age": (("latitude", "longitude"), age_acc),
                "mw_sensor": (("latitude", "longitude"), sensor_acc),
            },
            coords={
                "latitude": ("latitude", latitude[r_start:r_end]),
                "longitude": ("longitude", longitude[c_start:c_end]),
                "time": target,
            },
        )
        results.mw_age.attrs.update(
            full_name="Age of the most recent microwave observation",
            unit="minutes before target time",
        )
        results.mw_sensor.attrs.update(
            full_name="Sensor of the most recent microwave observation",
            sensors=list(self.microwave_satellites),
            fill_value=-1,
        )
        return results

    def _load_inference_tile(
        self, tr0, tc0, tile, obs_size, slot_times, tolerance,
        geo_pool, mw_pool, norm_stats,
    ):
        """
        Load the slotted geo/microwave frames for one inference tile.

        Returns ``(geo_scene, mw_scene, mw_frame_sensors, has_valid)`` where
        ``geo_scene`` has shape ``(N_SLOTS, n_steps, obs_size, obs_size)`` and
        ``mw_scene`` ``(N_MW_SLOTS, n_steps, tile, tile)`` (missing frames left
        ``NaN``), ``mw_frame_sensors`` names the microwave sensor filling each
        frame (``None`` for empty frames), and ``has_valid`` indicates whether
        any observation was loaded at all.
        """
        n_steps = len(slot_times)
        obs_r0, obs_c0 = tr0 * RESOLUTION_RATIO, tc0 * RESOLUTION_RATIO
        cr0, cr1 = tr0 // MW_CELL, (tr0 + tile - 1) // MW_CELL + 1
        cc0, cc1 = tc0 // MW_CELL, (tc0 + tile - 1) // MW_CELL + 1

        geo_scene = np.full((N_SLOTS, n_steps, obs_size, obs_size), np.nan, np.float32)
        mw_scene = np.full((N_MW_SLOTS, n_steps, tile, tile), np.nan, np.float32)
        mw_frame_sensors: List[Optional[str]] = [None] * n_steps
        has_valid = False

        # Geo: satellite with the best tile coverage; priority breaks ties.
        geo_sensor, best_cov, best_prio = None, 0, -1
        for sensor, (_, files, avail) in geo_pool.items():
            cov = avail[:, cr0:cr1, cc0:cc1].reshape(len(files), -1).sum(axis=1)
            top = int(cov.max()) if cov.size else 0
            prio = get_satellite(sensor).priority
            if top > best_cov or (top == best_cov and prio > best_prio):
                geo_sensor, best_cov, best_prio = sensor, top, prio
        if geo_sensor is not None:
            gtimes, gfiles, gavail = geo_pool[geo_sensor]
            covers = gavail[:, cr0:cr1, cc0:cc1].reshape(len(gfiles), -1).any(axis=1)
            for s, slot in enumerate(slot_times):
                offsets = np.abs(gtimes - slot)
                candidates = np.where(covers & (offsets <= tolerance))[0]
                if candidates.size == 0:
                    continue
                k = int(candidates[np.argmin(offsets[candidates])])
                array = self._load_obs(
                    self._store_path(geo_sensor, gfiles[k]), obs_r0, obs_c0, obs_size
                )
                stats = norm_stats.get(self._sensor_type(geo_sensor))
                if stats is not None:
                    array = self._scale_to_unit(array, stats)
                geo_scene[:, s] = slot_observations(array, geo_sensor)
                has_valid = True

        # Microwave: nearest observation from any sensor covering the tile.
        mw_candidates = []  # (representative scan time, sensor, filename)
        for sensor, (mtimes, mfiles, mavail) in mw_pool.items():
            sub_avail = mavail[:, cr0:cr1, cc0:cc1]
            sub_time = mtimes[:, cr0:cr1, cc0:cc1]
            covered = sub_avail & ~np.isnat(sub_time)
            for k in np.where(covered.reshape(len(mfiles), -1).any(axis=1))[0]:
                times_k = np.sort(sub_time[k][covered[k]])
                mw_candidates.append((times_k[times_k.size // 2], sensor, mfiles[k]))
        for s, slot in enumerate(slot_times):
            best = None  # (offset, sensor, filename)
            for scan_time, sensor, filename in mw_candidates:
                offset = abs(scan_time - slot)
                if offset <= tolerance and (best is None or offset < best[0]):
                    best = (offset, sensor, filename)
            if best is None:
                continue
            _, sensor, filename = best
            array = self._load_mw_obs(
                self._store_path(sensor, filename), tr0, tc0, tile
            )
            stats = norm_stats.get(self._sensor_type(sensor))
            if stats is not None:
                array = self._scale_to_unit(array, stats)
            mw_scene[:, s] = slot_observations(array, sensor)
            mw_frame_sensors[s] = sensor
            has_valid = True

        return geo_scene, mw_scene, mw_frame_sensors, has_valid

    # ------------------------------------------------------------------
    # Slot assignment tables
    # ------------------------------------------------------------------
    @staticmethod
    def _slot_table_html(caption, slot_columns, sensors, channel_cells) -> str:
        """
        Render a slot-assignment table as an HTML string.

        Args:
            caption: The table caption.
            slot_columns: A list of ``(header, values)`` pairs describing the
                per-slot leading columns (e.g. slot index, band name), where
                ``values`` has one entry per slot.
            sensors: The sensor names forming the remaining columns.
            channel_cells: A ``{sensor: [cell, ...]}`` mapping giving, for each
                slot, the HTML cell content of the channel(s) mapped to it (empty
                where the sensor has no channel in that slot).
        """
        n_slots = len(slot_columns[0][1])
        style = (
            "border-collapse:collapse;font-family:sans-serif;font-size:13px;"
            "text-align:center"
        )
        cell = "border:1px solid #ccc;padding:4px 8px"
        head = f"{cell};background:#f0f0f0"

        parts = [f'<table style="{style}">']
        parts.append(f"<caption style='padding:6px;font-weight:bold'>{html.escape(caption)}</caption>")
        headers = [h for h, _ in slot_columns] + list(sensors)
        parts.append("<tr>" + "".join(
            f'<th style="{head}">{html.escape(str(h))}</th>' for h in headers
        ) + "</tr>")

        for slot in range(n_slots):
            row = [
                f'<td style="{head}">{values[slot]}</td>' for _, values in slot_columns
            ]
            for sensor in sensors:
                content = channel_cells[sensor][slot]
                bg = "" if content else ";background:#fafafa;color:#bbb"
                row.append(f'<td style="{cell}{bg}">{content or "&mdash;"}</td>')
            parts.append("<tr>" + "".join(row) + "</tr>")
        parts.append("</table>")
        return "".join(parts)

    def geo_slot_table_html(self) -> str:
        """
        Render the geostationary channel-to-slot assignment as an HTML table.

        Rows are the :data:`N_SLOTS` spectral slots (with the slot's band name
        and canonical wavelength) and columns are the dataset's input satellites;
        each cell shows the satellite channel mapped to that slot (its stored
        index and central wavelength), or a dash where the satellite has no such
        channel.

        Returns:
            The table as an HTML string (renders in a Jupyter notebook).
        """
        satellites = [s for s in self.input_satellites if get_satellite(s).is_geo]
        cells = {sat: ["" for _ in range(N_SLOTS)] for sat in satellites}
        for sat_name in satellites:
            sat = get_satellite(sat_name)
            for channel, slot in enumerate(sat.slots):
                if slot < 0:
                    continue
                wl = sat.channels[channel]
                entry = f"ch {channel} ({wl:g} &micro;m)"
                cells[sat_name][slot] = (
                    f"{cells[sat_name][slot]}<br>{entry}"
                    if cells[sat_name][slot]
                    else entry
                )
        slot_columns = [
            ("Slot", [str(s) for s in range(N_SLOTS)]),
            ("Band", [html.escape(name) for name in SLOT_NAMES]),
            (
                "&lambda; (&micro;m)",
                [
                    f"{wl:g}" if np.isfinite(wl) else "&mdash;"
                    for wl in SLOT_WAVELENGTHS
                ],
            ),
        ]
        return self._slot_table_html(
            "Geostationary channel slots", slot_columns, satellites, cells
        )

    def mw_slot_table_html(self) -> str:
        """
        Render the microwave channel-to-slot assignment as an HTML table.

        Rows are the :data:`N_MW_SLOTS` frequency slots (with the slot's band
        name, frequency and polarization) and columns are the dataset's
        microwave satellites; each cell shows the satellite channel mapped to
        that slot (its stored index and frequency/polarization), or a dash.

        Returns:
            The table as an HTML string (renders in a Jupyter notebook).
        """
        satellites = [
            s for s in self.microwave_satellites if get_satellite(s).is_mw
        ]
        cells = {sat: ["" for _ in range(N_MW_SLOTS)] for sat in satellites}
        for sat_name in satellites:
            sat = get_satellite(sat_name)
            for channel, slot in enumerate(sat.slots):
                if slot < 0:
                    continue
                ch = sat.channels[channel]
                freq, offset, pol = ch
                label = f"{freq:g}&plusmn;{offset:g}" if offset else f"{freq:g}"
                entry = f"ch {channel} ({label} GHz {html.escape(pol)})"
                cells[sat_name][slot] = (
                    f"{cells[sat_name][slot]}<br>{entry}"
                    if cells[sat_name][slot]
                    else entry
                )
        slot_columns = [
            ("Slot", [str(s) for s in range(N_MW_SLOTS)]),
            ("Band", [html.escape(name) for name in MW_SLOT_NAMES]),
            ("Freq (GHz)", [f"{freq:g}" for freq, _, _ in MW_SLOTS]),
            ("Pol", [html.escape(pol) for _, _, pol in MW_SLOTS]),
        ]
        return self._slot_table_html(
            "Microwave channel slots", slot_columns, satellites, cells
        )

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    @staticmethod
    def _file_days(meta: xr.Dataset) -> np.ndarray:
        """Per-file day (``datetime64[D]``) for an availability/time index."""
        times = meta["time"].values
        if times.ndim > 1:
            # Reference: reduce the per-cell scan times to the earliest valid one.
            flat = times.reshape(times.shape[0], -1)
            reduced = []
            for row in flat:
                valid = row[~np.isnat(row)]
                reduced.append(valid.min() if valid.size else np.datetime64("NaT"))
            times = np.array(reduced, dtype="datetime64[ns]")
        return times.astype("datetime64[D]")

    def plot_file_availability(self, ax=None):
        """
        Plot the number of available files per day for every dataset.

        One line per input sensor (geostationary and microwave) and one for the
        reference dataset, showing how many files are available on each day
        across the full date range.

        Args:
            ax: An optional ``matplotlib`` axis to draw into.

        Returns:
            The created or parent ``matplotlib`` figure.
        """
        import matplotlib.pyplot as plt

        # Per-dataset arrays of per-file days, for every input sensor and the
        # reference.
        days_per_dataset: Dict[str, np.ndarray] = {}
        for meta_by_sensor in (self.geo_meta, self.microwave_meta):
            for sensor, meta in meta_by_sensor.items():
                days_per_dataset[sensor] = self._file_days(meta)
        days_per_dataset[self.reference_name] = self._file_days(self.reference_meta)

        # Common, contiguous range of days.
        valid = [d[~np.isnat(d)] for d in days_per_dataset.values()]
        valid = [d for d in valid if d.size]
        if not valid:
            raise ValueError("No dated files available to plot.")
        all_days = np.concatenate(valid)
        day_range = np.arange(
            all_days.min(),
            all_days.max() + np.timedelta64(1, "D"),
            dtype="datetime64[D]",
        )

        if ax is None:
            fig, ax = plt.subplots(figsize=(8.0, 4.0))
        else:
            fig = ax.figure

        for name, days in days_per_dataset.items():
            days = days[~np.isnat(days)]
            counts = np.zeros(len(day_range), dtype=int)
            if days.size:
                unique, n = np.unique(days, return_counts=True)
                counts[np.searchsorted(day_range, unique)] = n
            ax.plot(day_range, counts, marker="o", markersize=3, label=name)

        ax.set_xlabel("day")
        ax.set_ylabel("number of files")
        ax.set_title("File availability by day")
        ax.legend()
        fig.autofmt_xdate()
        fig.tight_layout()
        return fig


class ArgosSimpleDataset(Dataset):
    """
    A stripped down Argos training dataset.
    """

    def __init__(
        self,
        paths: Union[str, Path, List[str], List[Path]],
        validation: bool = False,
        sampling_rate: float = 1.0,
        channel_dropout: float = 0.1,
        sensor_dropout: float = 0.2,
    ):
        """
        Args:
            paths: A single path or a list of paths poiting to .zarr files containing
                extract training data.
            validation: If ``True``, disable random offset randomisation so
                the same deterministic subset is used every time.  Has no effect
                when ``fraction == 1.0``.
        """
        super().__init__()
        if not isinstance(paths, (list, tuple)):
            paths = [Path(paths)]
        else:
            paths = [Path(pth) for pth in paths]
        self.paths = paths

        self.sampling_rate = sampling_rate

        stores = [zarr.open(path, mode="r") for path in self.paths]
        sample_bins = [0]
        for store in stores:
            sample_bins.append(sample_bins[-1] + store["obs_geo"].shape[0])
        self.sample_bins = np.array(sample_bins)

        self.validation = validation
        self.rng = np.random.default_rng()
        self.channel_dropout = channel_dropout
        self.sensor_dropout = sensor_dropout


    @cached_property
    def stores(self):
        return [xr.open_zarr(path, chunks=None) for path in self.paths]

    def worker_init_fn(self, worker_id: int) -> None:
        """
        Seed NumPy's global RNG for a ``DataLoader`` worker.

        The dataset uses ``numpy.random`` for the random center jitter and sensor
        selection in :meth:`ArgosTrainingData.__getitem__`. Forked workers would
        otherwise inherit the same RNG state and produce identical random draws, so
        pass this as the ``worker_init_fn`` of a ``torch.utils.data.DataLoader``::

            DataLoader(dataset, num_workers=4, worker_init_fn=worker_init_fn)

        Each worker is seeded from its (already worker-distinct) torch seed, so draws
        differ across workers and across epochs.
        """
        self.rng = np.random.default_rng(torch.initial_seed() % (2**32))

    def __len__(self) -> int:
        return trunc(self.sampling_rate * self.sample_bins[-1])

    def __getitem__(self, index: int) -> Tuple[Dict[str, object], torch.Tensor]:

        if len(self) <= index:
            raise IndexError(
                "Sample index %s is out of bounds.",
                index
            )

        lower = trunc(index / self.sampling_rate)
        upper = trunc((index + 1) / self.sampling_rate)
        if lower < upper:
            index = self.rng.integers(lower, upper)
        else:
            index = lower

        store_ind = np.digitize(index, self.sample_bins) - 1
        store = self.stores[store_ind]
        index = index - self.sample_bins[store_ind]

        obs_geo = torch.tensor(np.array(store["obs_geo"][index]).astype(np.float32))
        if "obs_mw" in list(store):
            obs_mw = torch.tensor(np.array(store["obs_mw"][index]).astype(np.float32))
        else:
            obs_mw = torch.zeros((N_MW_SLOTS,) + obs_geo[0, ::2, ::2].shape)
        surface_precip = torch.tensor(np.array(store["surface_precip"][index]).astype(np.float32))

        if not self.validation:
            n_chans_geo = obs_geo.shape[0]
            geo_drop = torch.tensor(self.rng.random(n_chans_geo) < self.channel_dropout)
            obs_geo[geo_drop] = torch.nan

            n_chans_mw = obs_mw.shape[0]
            mw_drop = torch.tensor(self.rng.random(n_chans_mw) < self.channel_dropout)
            obs_mw[mw_drop] = torch.nan

            drop_sensor = self.rng.random() < self.sensor_dropout
            if drop_sensor:
                if self.rng.random() < 0.5:
                    obs_geo[:] = torch.nan
                else:
                    obs_mw[:] = torch.nan

        if not self.validation:
            angle = self.rng.uniform(-90, 90)
            scale = self.rng.uniform(0.9, 1.1)
            transform = lambda tensor: tv_functional.affine(
                tensor[None],
                angle=angle,
                translate=[0, 0],
                scale=scale,
                shear=[0, 0],
                fill=torch.nan,
            )[0]
            obs_geo = transform(obs_geo)
            obs_mw = transform(obs_mw)
            surface_precip = transform(surface_precip)

        valid_ref = torch.isfinite(surface_precip)
        valid_mw = torch.any(torch.isfinite(obs_mw), 0)
        valid_geo = torch.any(torch.isfinite(obs_geo), 0)
        M, N = valid_geo.shape
        valid_geo = valid_geo.reshape((M // 2, 2, N // 2, 2)).any((1, 3))

        if self.validation:
            surface_precip[~valid_geo] = torch.nan

        valid = (valid_ref * (valid_geo + valid_mw)).to(dtype=torch.float32).sum()
        n_valid = valid.sum()
        if n_valid < 50:
            LOGGER.warning(
                "Less then 50 valid pixels in scene %s. Falling back to randomly chosen "
                "sample.",
                n_valid
            )
            new_ind = self.rng.integers(len(self))
            return self[new_ind]

        obs_geo[obs_geo < 0] = torch.nan
        obs_mw[obs_mw < 0] = torch.nan

        inputs = {
            "geo": obs_geo,
            "mw": obs_mw
        }
        return inputs, surface_precip


class ArgosMultiDataset(Dataset):
    """
    A stripped down Argos training dataset.
    """

    def __init__(
        self,
        paths: Union[str, Path],
        validation: bool = False,
        sampling_rate: float = 1.0, channel_dropout: float = 0.1,
        sensor_dropout: float = 0.2,
    ):
        """
        Args:
            path: Path of a ``.zarr`` store written by ``extract_samples``, or a
                directory containing multiple such stores (all ``.zarr`` entries
                found by glob are loaded and concatenated).
            validation: If ``True``, disable random offset randomisation so
                the same deterministic subset is used every time.  Has no effect
                when ``fraction == 1.0``.
        """
        super().__init__()
        if not isinstance(paths, (list, tuple)):
            paths = [Path(paths)]
        else:
            paths = [Path(pth) for pth in paths]
        self.paths = paths

        self.sampling_rate = sampling_rate
        sample_bins = [0]
        for path in self.paths:
            store = zarr.open(path, mode="r")
            sample_bins.append(sample_bins[-1] + store["obs_geo"].shape[0])
        self.sample_bins = np.array(sample_bins)

        self.sampling_rate = sampling_rate
        self.validation = validation
        self.rng = np.random.default_rng()
        self.channel_dropout = channel_dropout
        self.sensor_dropout = sensor_dropout

    @cached_property
    def stores(self):
        return [zarr.open(path) for path in self.paths]

    @cache
    def open_store(self, store_index: int):
        return xr.open_dataset(self.paths[store_index], chunks=None)


    def worker_init_fn(self, worker_id: int) -> None:
        """
        Seed NumPy's global RNG for a ``DataLoader`` worker.

        The dataset uses ``numpy.random`` for the random center jitter and sensor
        selection in :meth:`ArgosTrainingData.__getitem__`. Forked workers would
        otherwise inherit the same RNG state and produce identical random draws, so
        pass this as the ``worker_init_fn`` of a ``torch.utils.data.DataLoader``::

            DataLoader(dataset, num_workers=4, worker_init_fn=worker_init_fn)

        Each worker is seeded from its (already worker-distinct) torch seed, so draws
        differ across workers and across epochs.
        """
        self.rng = np.random.default_rng(torch.initial_seed() % (2**32))

    def __len__(self) -> int:
        return trunc(self.sampling_rate * self.sample_bins[-1])

    def __getitem__(self, index: int) -> Tuple[Dict[str, object], torch.Tensor]:

        if len(self) <= index:
            raise IndexError(
                "Sample index %s is out of bounds.",
                index
            )

        lower = trunc(index / self.sampling_rate)
        upper = trunc((index + 1) / self.sampling_rate)
        if lower < upper:
            index = self.rng.integers(lower, upper)
        else:
            index = lower

        store_ind = np.digitize(index, self.sample_bins) - 1
        #store = self.open_store(store_ind)
        store = self.stores[store_ind]# zarr.open(self.paths[store_ind])
        #with xr.open_zarr(self.paths[store_ind], chunks=None, create_default_indexes=False) as store:
        index = index - self.sample_bins[store_ind]
        #print("Loading sample")
        #sample = store[{"samples": index}].compute()
        #print("Loaded")

        #obs_geo = torch.tensor(np.array(sample["obs_geo"]).astype(np.float32))
        obs_geo = torch.tensor(np.array(store["obs_geo"][index]))
        fval = store["obs_geo"].attrs["_FillValue"]
        sfac = store["obs_geo"].attrs["scale_factor"]
        mask = obs_geo == fval
        obs_geo = obs_geo.to(dtype=torch.float32)
        obs_geo[mask] = torch.nan
        obs_geo = sfac * obs_geo
        #if "obs_mw" in list(sample):
            #obs_mw = torch.tensor(np.array(sample["obs_mw"]).astype(np.float32))
        obs_mw = torch.tensor(np.array(store["obs_mw"][index]).astype(np.float32))
        fval = store["obs_mw"].attrs["_FillValue"]
        sfac = store["obs_mw"].attrs["scale_factor"]
        mask = obs_mw == fval
        obs_mw = obs_mw.to(dtype=torch.float32)
        obs_mw[mask] = torch.nan
        obs_mw = sfac * obs_mw
        #else:
        #    obs_mw = torch.zeros((N_MW_SLOTS,) + obs_geo[:, ::2, ::2].shape)

        #surface_precip = torch.tensor(np.array(sample["surface_precip"]).astype(np.float32))
        surface_precip = torch.tensor(np.array(store["surface_precip"][index]).astype(np.float32))
        fval = store["surface_precip"].attrs["_FillValue"]
        sfac = store["surface_precip"].attrs["scale_factor"]
        mask = surface_precip == fval
        surface_precip = surface_precip.to(dtype=torch.float32)
        surface_precip[surface_precip == fval] = torch.nan
        surface_precip = sfac * surface_precip

        n_times = obs_mw.shape[1]

        if not self.validation:
            n_chans_geo = obs_geo.shape[0]
            geo_drop = torch.tensor(self.rng.random((n_chans_geo, n_times)) < self.channel_dropout)
            obs_geo[geo_drop] = torch.nan

            n_chans_mw = obs_mw.shape[0]
            mw_drop = torch.tensor(self.rng.random((n_chans_mw, n_times)) < self.channel_dropout)
            obs_mw[mw_drop] = torch.nan

            # Drop Microwave in first slot most of the time
            drop_sensor = self.rng.random() < self.sensor_dropout
            if drop_sensor:
                if self.rng.random() < 0.5:
                    obs_geo[:] = torch.nan
                else:
                    obs_mw[:] = torch.nan
            else:
                if self.rng.random() < 0.9:
                    obs_mw[:, 0] = torch.nan

        #if not self.validation:
        #    angle = self.rng.uniform(-90, 90)
        #    scale = self.rng.uniform(0.9, 1.1)
        #    transform = lambda tensor: tv_functional.affine(
        #        tensor[None],
        #        angle=angle,
        #        translate=[0, 0],
        #        scale=scale,
        #        shear=[0, 0],
        #        fill=torch.nan,
        #    )[0]
        #    obs_geo = transform(obs_geo)
        #    obs_mw = transform(obs_mw)
        #    surface_precip = transform(surface_precip)

        valid_ref = torch.isfinite(surface_precip)
        valid_mw = torch.any(torch.any(torch.isfinite(obs_mw), 0), 0)
        valid_geo = torch.any(torch.any(torch.isfinite(obs_geo), 0), 0)
        M, N = valid_geo.shape
        valid_geo = valid_geo.reshape((M // 2, 2, N // 2, 2)).any((1, 3))

        if self.validation:
            surface_precip[~valid_geo] = torch.nan

        valid = (valid_ref * (valid_geo + valid_mw)).to(dtype=torch.float32).sum()
        n_valid = valid.sum()
        if n_valid < 50:
            LOGGER.warning(
                "Less then 50 valid pixels in scene %s. Falling back to randomly chosen "
                "sample.",
                n_valid
            )
            new_ind = self.rng.integers(len(self))
            return self[new_ind]

        inputs = {
            "geo": obs_geo,
            "mw": obs_mw
        }

        if self.validation:
            mw_sensor = torch.tensor(store["mw_sensor"][index])
            inputs["mw_sensor"] = mw_sensor

        return inputs, {"surface_precip": surface_precip}

class ArgosDataset(Dataset):
    """
    Dataset of pre-extracted training scenes.

    Loads the fixed-size, slotted scenes written by
    :meth:`ArgosData.extract_samples` or :meth:`ArgosData.extract_super_cell_samples`.
    Accepts either a path to a single ``.zarr`` store or a directory containing
    multiple ``.zarr`` stores; in the latter case all stores are concatenated into
    one logical dataset. Each item is the same ``(inputs, target)`` tuple a model
    consumes -- ``inputs`` holding the ``geo`` and ``mw`` tensors (and the tile
    ``coordinates``) and ``target`` the ``surface_precip`` tensor. Absent inputs
    are kept as ``NaN`` so the keys are always present (and batch cleanly); the
    model treats them as zeros.

    When a temporal step dimension is present its size-1 case is collapsed: if
    ``geo`` or ``mw`` are 4-D with a step axis of length 1, that axis is squeezed
    so the model sees the same 3-D shape as scenes without temporal context.

    With ``augment=True`` a random affine transform (rotation, isotropic scaling
    and shear) is drawn per item and applied identically to ``geo``, ``mw`` and
    the target, so they stay co-registered. Resampling is NaN-aware: missing
    pixels do not bleed into valid ones and stay ``NaN``.
    """

    def __init__(
        self,
        path: Union[str, Path],
        augment: bool = False,
        rotation: Tuple[float, float] = (-180.0, 180.0),
        scale: Tuple[float, float] = (0.8, 1.2),
        shear: Tuple[float, float] = (-15.0, 15.0),
        fraction: float = 1.0,
        validation: bool = False,
    ):
        """
        Args:
            path: Path of a ``.zarr`` store written by ``extract_samples``, or a
                directory containing multiple such stores (all ``.zarr`` entries
                found by glob are loaded and concatenated).
            augment: If ``True``, apply a random affine augmentation to each item.
            rotation: Range (degrees) for the random rotation.
            scale: Range for the random isotropic scale factor.
            shear: Range (degrees) for the random x/y shear.
            fraction: Fraction of all samples to expose per epoch, in ``(0, 1]``
                (default 1.0 = all).  A stride of ``round(1 / fraction)`` is
                used so the sample count is deterministic.  In training mode a
                fresh random offset in ``[0, stride)`` is drawn on every
                ``__getitem__`` call, so the slice of data seen varies
                continuously across the epoch.
            validation: If ``True``, disable random offset randomisation so
                the same deterministic subset is used every time.  Has no effect
                when ``fraction == 1.0``.
        """
        super().__init__()
        self.path = Path(path)
        self.augment = bool(augment)
        self.rotation = rotation
        self.scale = scale
        self.shear = shear
        if not 0.0 < fraction <= 1.0:
            raise ValueError("fraction must be in (0, 1].")
        self.fraction = float(fraction)
        self.validation = bool(validation)

        # Discover store paths: single store or all *.zarr in a directory.
        p = self.path
        if p.suffix == ".zarr" or (p / ".zgroup").exists():
            self._store_paths: List[Path] = [p]
        else:
            self._store_paths = sorted(p.glob("*.zarr"))
            if not self._store_paths:
                raise FileNotFoundError(f"No .zarr stores found in '{p}'.")

        # Per-file sample counts, cumulative offsets, and valid-sample index.
        # Open briefly (just for metadata) before workers are forked.
        lengths: List[int] = []
        valid: List[int] = []
        offset = 0
        for sp in self._store_paths:
            s = zarr.open_group(str(sp), mode="r")
            n = s["surface_precip"].shape[0]
            lengths.append(n)
            geo_s = np.asarray(s["geo_sensor"][:])   # (n,) or (n, frames)
            mw_s = np.asarray(s["mw_sensor"][:])
            has_geo = (geo_s >= 0).reshape(n, -1).any(axis=1)
            has_mw = (mw_s >= 0).reshape(n, -1).any(axis=1)
            valid.extend((offset + np.where(has_geo & has_mw)[0]).tolist())
            offset += n
        self._file_lengths: List[int] = lengths
        self._cumlen: np.ndarray = np.concatenate([[0], np.cumsum(lengths)])
        self._valid_indices: np.ndarray = np.array(valid, dtype=np.int64)
        self._stride: int = max(1, round(1.0 / self.fraction))

    # ``DataLoader(worker_init_fn=...)`` helper to seed NumPy per worker (the
    # augmentation uses ``numpy.random``).
    worker_init_fn = staticmethod(worker_init_fn)

    @cached_property
    def _stores(self) -> List["zarr.Group"]:
        """Lazily opened zarr stores, one per file (opened per process for fork safety)."""
        return [zarr.open_group(str(p), mode="r") for p in self._store_paths]

    @property
    def store(self) -> "zarr.Group":
        """The first zarr store (backward-compatible single-store accessor)."""
        return self._stores[0]

    @property
    def sensors(self) -> List[str]:
        """The sensor names indexed by ``geo_sensor``/``mw_sensor``."""
        return list(self._stores[0].attrs.get("sensors", []))

    def __len__(self) -> int:
        return len(self._valid_indices) // self._stride

    def _sample_affine_params(self) -> Dict[str, object]:
        """Draw random affine parameters (rotation, scale, x/y shear)."""
        return {
            "angle": float(np.random.uniform(*self.rotation)),
            "scale": float(np.random.uniform(*self.scale)),
            "shear": [
                float(np.random.uniform(*self.shear)),
                float(np.random.uniform(*self.shear)),
            ],
        }

    @staticmethod
    def _apply_affine(tensor: torch.Tensor, params: Dict[str, object]) -> torch.Tensor:
        """
        Apply an affine transform to a spatial tensor about its center.

        Uses nearest-neighbor resampling, so values are copied rather than
        blended: ``NaN`` pixels stay ``NaN`` and never contaminate valid
        neighbours. Samples that fall outside the input (e.g. the corners exposed
        by a rotation) are filled with ``NaN`` via ``fill``, so no separate
        validity mask is needed. Leading channel/step dimensions are flattened;
        the transform acts on the trailing ``(H, W)`` axes.
        """
        shape = tensor.shape
        height, width = shape[-2], shape[-1]
        x = tensor.reshape(1, -1, height, width).float()
        out = tv_functional.affine(
            x,
            angle=params["angle"],
            translate=[0, 0],
            scale=params["scale"],
            shear=params["shear"],
            interpolation=InterpolationMode.NEAREST,
            fill=float("nan"),
        )
        return out.reshape(shape)

    def __getitem__(self, index: int) -> Tuple[Dict[str, object], torch.Tensor]:
        offset = 0 if self.validation else int(np.random.randint(0, self._stride))
        index = int(self._valid_indices[index * self._stride + offset])
        file_idx = int(np.searchsorted(self._cumlen[1:], index, side="right"))
        local_idx = index - int(self._cumlen[file_idx])
        store = self._stores[file_idx]

        coords = np.asarray(store["coordinates"][local_idx])
        geo = torch.from_numpy(np.asarray(store["geo"][local_idx]))
        mw = torch.from_numpy(np.asarray(store["mw"][local_idx]))
        target = torch.from_numpy(np.asarray(store["surface_precip"][local_idx]))

        # Collapse a size-1 temporal step axis so that single-frame stores produce
        # the same (channel, H, W) shape as non-temporal ones.
        if geo.ndim == 4 and geo.shape[1] == 1:
            geo = geo.squeeze(1)
        if mw.ndim == 4 and mw.shape[1] == 1:
            mw = mw.squeeze(1)

        # Skip samples without any valid reference data by falling back to a
        # randomly drawn sample.
        if not bool(torch.isfinite(target).any()):
            LOGGER.warning(
                "Sample %d has no valid surface_precip values; drawing a "
                "random replacement sample.",
                index,
            )
            return self[np.random.randint(len(self))]

        if self.augment:
            # One transform per item, applied to every field so they stay aligned.
            params = self._sample_affine_params()
            geo = self._apply_affine(geo, params)
            mw = self._apply_affine(mw, params)
            target = self._apply_affine(target, params)

        inputs = {
            "geo": geo,
            "mw": mw,
            "coordinates": (int(coords[0]), int(coords[1])),
        }
        return inputs, target


# Reference surface-precipitation contour levels and their line styles.
PRECIP_LEVELS = (0.1, 1.0, 10.0)
PRECIP_LINESTYLES = (":", "--", "-")


def plot_sample(sample: Tuple[Dict[str, object], object], n_channels: int = 3, rng=None):
    """
    Plot a sample with one row of input channels per sensor.

    For every input sensor ``n_channels`` randomly chosen channels are shown,
    each overlaid with grey contours of the reference surface precipitation at
    ``PRECIP_LEVELS`` (0.1, 1.0 and 10.0), drawn dotted, dashed and solid
    respectively.

    Args:
        sample: An ``(inputs, target)`` tuple as returned by
            ``ArgosTrainingData.__getitem__`` -- ``inputs`` holding the
            observation tensors keyed by group/sensor at the top level alongside
            ``"latitude"`` / ``"longitude"`` coordinate tensors, and ``target``
            the surface precipitation tensor.
        n_channels: The number of channels to show per input sensor.
        rng: Optional seed or ``numpy.random.Generator`` controlling the random
            channel selection.

    Returns:
        The created ``matplotlib`` figure.
    """
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(rng)

    inputs, target = sample
    obs = {
        key: value
        for key, value in inputs.items()
        if key not in ("coordinates", "latitude", "longitude")
    }
    sensors = list(obs)
    precip = np.asarray(target)
    lat = np.asarray(inputs["latitude"])
    lon = np.asarray(inputs["longitude"])
    extent = [float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())]
    lon_grid, lat_grid = np.meshgrid(lon, lat)

    # Only contour the levels that fall within the available precip range.
    levels, linestyles = [], []
    if np.isfinite(precip).any():
        pmin, pmax = np.nanmin(precip), np.nanmax(precip)
        for level, style in zip(PRECIP_LEVELS, PRECIP_LINESTYLES):
            if pmin <= level <= pmax:
                levels.append(level)
                linestyles.append(style)

    fig, axs = plt.subplots(
        len(sensors),
        n_channels,
        figsize=(4 * n_channels, 4 * len(sensors)),
        squeeze=False,
    )

    for row, sensor in enumerate(sensors):
        data = np.asarray(obs[sensor])
        channels = rng.choice(
            data.shape[0], size=min(n_channels, data.shape[0]), replace=False
        )
        for col in range(n_channels):
            ax = axs[row, col]
            if col >= len(channels):
                ax.set_axis_off()
                continue
            channel = int(channels[col])
            image = data[channel]
            if np.isfinite(image).any():
                vmin, vmax = np.nanpercentile(image, [2, 98])
            else:
                vmin, vmax = None, None
            ax.imshow(
                image,
                extent=extent,
                origin="upper",
                cmap="magma",
                vmin=vmin,
                vmax=vmax,
                aspect="auto",
            )
            if levels:
                ax.contour(
                    lon_grid,
                    lat_grid,
                    precip,
                    levels=levels,
                    colors="grey",
                    linestyles=linestyles,
                    linewidths=2.0,
                )
            ax.set_title(f"{sensor} — channel {channel}")
            if col == 0:
                ax.set_ylabel("latitude")
            if row == len(sensors) - 1:
                ax.set_xlabel("longitude")

    fig.tight_layout()
    return fig
