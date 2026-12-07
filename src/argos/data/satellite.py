"""
argos.data.satellite
====================

TOML-based satellite definitions with channel-to-slot mapping.

Each satellite (a platform/sensor pair, e.g. ATMS on NOAA-20) is described
by a ``.toml`` file in the ``satellites/`` sub-directory next to this module.
The file stem is the satellite's identifier, which is also the name of the
per-satellite sub-directory used in the training-data tree.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tomllib
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


SATELLITES_DIR = Path(__file__).parent / "satellites"

#
# Observations Slots
#

GEO_SLOTS = {
    0: "0.47",
    1: "0.64",
    2: "0.86",
    3: "1.37",
    4: "1.6",
    5: "2.2",
    6: "3.9",
    7: "6.2",
    8: "6.9",
    9: "7.3",
    10: "8.4",
    11: "9.6",
    12: "10.3",
    13: "11.2",
    14: "12.3",
    15: "13.3",
    16: "broadband"
}
N_GEO_SLOTS = len(GEO_SLOTS)

MW_SLOTS = {
    0: "10V",
    1: "10H",
    2: "19V",
    3: "19H",
    4: "23V",
    5: "23H",
    6: "37V",
    7: "37H",
    8: "89V",
    9: "89H",
    10: "165V",
    11: "165H",
    12: "183±1",
    13: "183±1.8",
    14: "183±3",
    15: "183±4.5",
    16: "183±7",
    17: "205"
}
N_MW_SLOTS = len(MW_SLOTS)

#
# Satellite Objects
#

GeoChannel = float  # center wavelength in micrometers
MWChannel = Tuple[float, float, str]  # (frequency GHz, offset GHz, polarization)
AnyChannel = Union[GeoChannel, MWChannel]


@dataclass
class Satellite:
    """
    A satellite instrument (platform + sensor) with channel-to-slot mapping.

    Attributes:
        name:     Identifier matching the TOML filename stem and the data
                  sub-directory name (e.g. ``"noaa20_atms"``).
        platform: Human-readable platform name (e.g. ``"NOAA-20"``).
        sensor:   Instrument name (e.g. ``"ATMS"``).
        type:     ``"geo"`` for geostationary imagers, ``"mw"`` for microwave
                  cross-track / conical scanners.
        priority: Integer preference when multiple satellites have overlapping
                  observations; higher wins.
        channels: Per-channel specifications -- a list of wavelengths (μm) for
                  geo satellites, or ``(frequency GHz, offset GHz, polarization)``
                  tuples for microwave satellites.
        slots:    Per-channel slot index into the common geo or MW slot set.
    """
    name: str
    platform: str
    sensor: str
    type: str
    priority: int
    channels: List[AnyChannel]
    slots: List[int]

    @property
    def is_geo(self) -> bool:
        return self.type == "geo"

    @property
    def is_mw(self) -> bool:
        return self.type == "mw"

    @property
    def n_channels(self) -> int:
        return len(self.channels)

    @property
    def n_slots(self) -> int:
        return N_GEO_SLOTS if self.is_geo else N_MW_SLOTS

    @classmethod
    def from_toml(cls, path: Path) -> "Satellite":
        """Load a satellite definition from a TOML file."""
        with open(path, "rb") as f:
            data = tomllib.load(f)

        name = path.stem
        sat_type = data["type"]
        if sat_type not in ("geo", "mw"):
            raise ValueError(
                f"Satellite '{name}': type must be 'geo' or 'mw', got '{sat_type}'."
            )

        raw_channels = data.get("channels", [])


        if sat_type == "geo":
            channels: List[AnyChannel] = [
                float(ch["wavelength"]) for ch in raw_channels
            ]
            slots = [ch.get("slot") for ch in raw_channels]
        else:
            channels = []
            slots = []
            for ch in raw_channels:
                channels.append((
                    float(ch["frequency"]),
                    float(ch.get("offset", 0.0)),
                    str(ch["polarization"]),
                ))
                slots.append(ch.get("slot"))

        return cls(
            name=name,
            platform=str(data["platform"]),
            sensor=str(data["sensor"]),
            type=sat_type,
            priority=int(data.get("priority", 0)),
            channels=channels,
            slots=slots,
        )


_SATELLITES: Optional[Dict[str, Satellite]] = None


def load_all_satellites(
    satellites_dir: Optional[Path] = None,
) -> Dict[str, Satellite]:
    """Load all satellite definitions from the ``satellites/`` directory."""
    if satellites_dir is None:
        satellites_dir = SATELLITES_DIR
    return {
        path.stem: Satellite.from_toml(path)
        for path in sorted(satellites_dir.glob("*.toml"))
    }


def get_satellite(name: str) -> Satellite:
    """Return the named satellite, loading the registry on first call."""
    global _SATELLITES
    if _SATELLITES is None:
        _SATELLITES = load_all_satellites()
    if name not in _SATELLITES:
        raise KeyError(
            f"No satellite definition found for '{name}'. "
            f"Available: {sorted(_SATELLITES)}."
        )
    return _SATELLITES[name]
