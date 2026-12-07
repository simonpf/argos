"""
argos.satrain
=============

Interface for running Argos retrieval on the SatRain benchmark dataset.
"""
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import Dict, List, Tuple
import warnings

import numpy as np
from pytorch_retrieve.inference import InferenceConfig, run_inference
import torch
from torch import nn
import xarray as xr

from .dataset import ArgosData


class ArgosRetrieval:
    """
    Helper class implementing a SatRain retrieval callback for the Argos retrieval.
    """

    def __init__(
        self,
        input_data_path: Path,
        model: nn.Module,
        device: str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ):
        """
        Args:
            input_data_path: A path object pointing to the directory containing
                the Argos input data.
            model: The Argos retrieval model.
            device: The device to use for inference
            dtype: The dtype to use for inference.
        """
        input_data_path = Path(input_data_path)
        self.input_data = ArgosData(input_data_path)
        self.model = model
        self.device = device
        self.dtype = dtype


    def __call__(
        self,
        retrieval_input
    ):
        time = retrieval_input.time.data
        valid = np.isfinite(time)
        time_min = time[valid].min().astype("datetime64[s]")
        time_max = time[valid].max().astype("datetime64[s]")
        time = retrieval_input.time.fillna(time_min)
        time = time_min + 0.5 * (time_max - time_min)

        lats = retrieval_input.latitude.data
        lons = retrieval_input.longitude.data
        lat_min, lat_max = lats.min() - 1.0, lats.max() + 1.0
        lon_min, lon_max = lons.min() - 1.0, lons.max() + 1.0

        input_data = self.input_data.load_input_data(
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
        input_data["mw"][:, :, :] = torch.nan
        print({name: np.where(torch.isfinite(tnsr).any(0).any(0).any(1).any(1)) for name, tnsr in input_data.items()})

        inference_config = InferenceConfig.parse(
            self.model.output_config,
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
            self.model,
            input_data,
            inference_config,
            device=self.device,
            dtype=self.dtype
        )[0]
        results = xr.Dataset({
            "latitude": (("latitude",), lats_in[:, 0]),
            "longitude": (("longitude",), lons_in[0]),
            "surface_precip": (("latitude", "longitude"), res.surface_precip.data)
        })
        results = results.interp(
            latitude=retrieval_input.latitude,
            longitude=retrieval_input.longitude,
        )

        if "probability_of_precip" in results:
            results["precip_flag"] = 0.5 < results.probability_of_precip
            results["probability_of_precip"] = results.probability_of_precip
            results["heavy_precip_flag"] = 0.5 < results.probability_of_heavy_precip
            results["probability_of_heavy_precip"] = results.probability_of_heavy_precip
        else:
            results["precip_flag"] = 0.1 < results.surface_precip
            results["probability_of_precip"] = results.surface_precip
            results["heavy_precip_flag"] = 10.0 < results.surface_precip
            results["probability_of_heavy_precip"] = results.surface_precip

        output_vars = [
            "surface_precip",
            "precip_flag",
            "heavy_precip_flag",
            "probability_of_precip",
            "probability_of_heavy_precip"
        ]
        return results[output_vars]
