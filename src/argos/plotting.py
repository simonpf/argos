"""
argos.plotting
==============

Plotting utilities for argos surface-precipitation retrievals.

:func:`animate_results` renders one or more retrieval datasets (each holding a
``surface_precip`` field with a ``time`` coordinate) as a time animation on a
cartopy map with coastlines; :func:`plot_frame` renders a single frame at a
specific time. The datasets need not share the same time steps: every dataset is
interpolated in time onto the requested time(s), so they advance together.
"""
import pathlib
from typing import List, Optional, Sequence, Union
import urllib

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator
import numpy as np
from PIL import Image
from pyresample import geometry
import xarray as xr


__all__ = ["animate_results", "plot_frame"]


def set_style():
    """
    Set the Argos matplotlib style.
    """
    plt.style.use(pathlib.Path(__file__).parent / "files" / "argos.mplstyle")


def _dataset_times(ds: xr.Dataset) -> Optional[np.ndarray]:
    """The dataset's time coordinate as a 1-D array, or ``None`` if absent."""
    if "time" not in ds.coords and "time" not in ds.variables:
        return None
    return np.atleast_1d(np.asarray(ds["time"].values)).astype("datetime64[ns]")


def _common_times(
    datasets: Sequence[xr.Dataset],
    times: Optional[np.ndarray],
    n_frames: Optional[int],
) -> np.ndarray:
    """Build the common animation time axis for the datasets."""
    if times is not None:
        return np.asarray(times, dtype="datetime64[ns]")

    per_dataset = [t for t in (_dataset_times(ds) for ds in datasets) if t is not None]
    if not per_dataset:
        raise ValueError("None of the datasets carries a 'time' coordinate.")
    union = np.unique(np.concatenate(per_dataset))

    if n_frames is None or union.size <= 1:
        return union
    # A regular grid of ``n_frames`` times spanning the overall time range.
    span = union[-1] - union[0]
    fracs = np.linspace(0.0, 1.0, int(n_frames))
    return (union[0] + fracs * span).astype("datetime64[ns]")


def download_blue_marble(texture_file: pathlib.Path) -> pathlib.Path:
    """
    Download the texture file if it doesn't exist.

    Args:
        url: String specifying the URL of the texture file.
        texture_file: Path object pointing to the file to which to download the texture image.
    """
    url = "https://eoimages.gsfc.nasa.gov/images/imagerecords/73000/73751/world.topo.bathy.200407.3x21600x10800.jpg"
    if not texture_file.exists():
        urllib.request.urlretrieve(url, texture_file)
    return texture_file


def get_blue_marble(area: "pyresample.AreaDefinition") -> Image:
    """
    Get NASA Blue Marble background image.
    """
    from pansat.utils import resample_data
    Image.MAX_IMAGE_PIXELS = None   # disables the warning
    texture_file = pathlib.Path(".") / "blue_marble_hires.jpg"
    img = np.array(Image.open(download_blue_marble(texture_file)))
    lats = np.linspace(90, -90, img.shape[0])
    lons = np.linspace(-180, 180, img.shape[1])
    blue_marble = xr.Dataset({
        "longitude": (("longitude"), lons),
        "latitude": (("latitude"), lats),
        "img": (("latitude", "longitude", "channels"), img / 256)
    })
    blue_marble_r = resample_data(blue_marble, area)
    return Image.fromarray((blue_marble_r.img.data * 255).astype("uint8"))


def add_ticks(
        ax: plt.Axes,
        lons: List[float],
        lats: list[float],
        left=True,
        bottom=True,
        color: str = "none",
        linewidth: int = 0,
) -> None:
    import cartopy.crs as ccrs
    """
    Add tick to cartopy Axes object.

    Args:
        ax: The Axes object to which to add the ticks.
        lons: The longitude coordinate at which to add ticks.
        lats: The latitude coordinate at which to add ticks.
        left: Whether or not to draw ticks on the y-axis.
        bottom: Whether or not to draw ticks on the x-axis.
    """
    gl = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=True,
        linewidth=linewidth,
        color=color
    )
    gl.top_labels = False
    gl.right_labels = False
    gl.left_labels = left
    gl.bottom_labels = bottom
    gl.xlocator = FixedLocator(lons)
    gl.ylocator = FixedLocator(lats)


def _interp_to_times(ds: xr.Dataset, times: np.ndarray) -> xr.DataArray:
    """
    Interpolate a dataset's ``surface_precip`` onto ``times``.

    Datasets with several time steps are linearly interpolated (frames outside
    their own time range become ``NaN``); a single-time dataset is held constant,
    and a dataset without a time dimension is broadcast across all frames.
    """
    da = ds["surface_precip"]
    if "time" not in da.dims:
        return da.expand_dims(time=times).transpose("time", ...)
    if da.sizes["time"] == 1:
        return da.reindex(time=times, method="nearest")
    return da.interp(time=times)


def _draw_panels(
    datasets: Sequence[xr.Dataset],
    fields: Sequence[xr.DataArray],
    frame: int,
    titles: Optional[Sequence[str]],
    vmin: float,
    vmax: float,
    cmap: str,
    norm,
    figsize: Optional[tuple],
    coastline_resolution: str,
):
    """
    Draw one cartopy panel (with coastlines) per dataset for a given frame.

    Returns ``(fig, axes, meshes)``, with the colorbar already attached.
    """
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt
    from matplotlib import colors

    n = len(datasets)
    if norm is None:
        norm = colors.LogNorm(vmin=vmin, vmax=vmax)
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad("0.9")  # grey for missing/zero precipitation

    if figsize is None:
        figsize = (4.5 * n, 4.5)
    # Data are on a regular lon/lat grid, so use a plate-carrée map projection.
    data_crs = ccrs.PlateCarree()
    fig, axes = plt.subplots(
        1, n, figsize=figsize, squeeze=False,
        subplot_kw={"projection": data_crs},
    )
    axes = axes.ravel()

    meshes = []
    for i, (ax, ds, da) in enumerate(zip(axes, datasets, fields)):
        lon = np.asarray(ds["longitude"].values)
        lat = np.asarray(ds["latitude"].values)
        first = np.ma.masked_invalid(da.isel(time=frame).values)
        mesh = ax.pcolormesh(
            lon, lat, first, norm=norm, cmap=cmap_obj, shading="nearest",
            transform=data_crs,
        )
        ax.coastlines(resolution=coastline_resolution, linewidth=0.8, color="grey")
        ax.set_extent(
            [lon.min(), lon.max(), lat.min(), lat.max()], crs=data_crs
        )
        gridlines = ax.gridlines(
            draw_labels=True, linewidth=0.4, color="0.6", alpha=0.5
        )
        gridlines.top_labels = False
        gridlines.right_labels = False
        ax.set_title(titles[i] if titles is not None else f"Dataset {i + 1}")
        meshes.append(mesh)

    fig.colorbar(
        meshes[-1], ax=list(axes), shrink=0.85,
        label=r"Surface precip. (mm h$^{-1}$)",
    )
    return fig, axes, meshes


def plot_frame(
    datasets: Union[xr.Dataset, Sequence[xr.Dataset]],
    time: Union[str, np.datetime64],
    titles: Optional[Sequence[str]] = None,
    vmin: float = 0.1,
    vmax: float = 50.0,
    cmap: str = "turbo",
    norm=None,
    figsize: Optional[tuple] = None,
    coastline_resolution: str = "50m",
    save_path: Optional[str] = None,
):
    """
    Plot the surface-precipitation retrievals of a single time as a static map.

    Each dataset is drawn in its own panel on a cartopy map with coastlines,
    exactly as one frame of :func:`animate_results`: datasets whose time steps do
    not include ``time`` are linearly interpolated onto it (a time outside a
    dataset's own range yields an empty panel).

    Args:
        datasets: A dataset or list of datasets, each with a ``surface_precip``
            field (dimensions ``(time, latitude, longitude)``, or
            ``(latitude, longitude)`` for a constant field) and
            ``latitude``/``longitude`` coordinates.
        time: The time to plot (anything ``numpy.datetime64`` accepts).
        titles: Optional per-panel titles.
        vmin: Lower bound of the (logarithmic) color scale, in mm/h.
        vmax: Upper bound of the color scale, in mm/h.
        cmap: Name of the colormap.
        norm: Optional explicit :class:`matplotlib.colors.Normalize`. Defaults to
            a :class:`~matplotlib.colors.LogNorm` over ``[vmin, vmax]``.
        figsize: Figure size; defaults to ``(4.5 * n_panels, 4.5)``.
        coastline_resolution: Resolution of the cartopy coastlines
            (``"110m"``, ``"50m"`` or ``"10m"``).
        save_path: If given, save the figure to this path.

    Returns:
        The :class:`matplotlib.figure.Figure` instance.
    """
    if isinstance(datasets, xr.Dataset):
        datasets = [datasets]
    datasets = list(datasets)
    if not datasets:
        raise ValueError("Provide at least one dataset.")

    when = np.atleast_1d(np.datetime64(time, "ns"))
    fields = [_interp_to_times(ds, when) for ds in datasets]

    fig, _, _ = _draw_panels(
        datasets, fields, 0, titles, vmin, vmax, cmap, norm,
        figsize, coastline_resolution,
    )
    fig.suptitle(np.datetime_as_string(when[0], unit="m"))
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def animate_results(
    datasets: Union[xr.Dataset, Sequence[xr.Dataset]],
    times: Optional[Sequence[np.datetime64]] = None,
    n_frames: Optional[int] = None,
    titles: Optional[Sequence[str]] = None,
    vmin: float = 0.1,
    vmax: float = 50.0,
    cmap: str = "turbo",
    norm=None,
    figsize: Optional[tuple] = None,
    interval: int = 200,
    coastline_resolution: str = "50m",
    save_path: Optional[str] = None,
    fps: int = 5,
):
    """
    Animate surface-precipitation retrievals over time.

    Each dataset is drawn in its own panel on a cartopy map (with coastlines) and
    animated over a shared time axis. Because the datasets may be sampled at
    different times, every dataset is interpolated in time onto the common axis
    (see :func:`_interp_to_times`).

    Args:
        datasets: A dataset or list of datasets, each with a ``surface_precip``
            field (dimensions ``(time, latitude, longitude)``, or
            ``(latitude, longitude)`` for a constant field) and
            ``latitude``/``longitude`` coordinates.
        times: Explicit animation times. If omitted, the union of the datasets'
            times is used (optionally resampled to ``n_frames``).
        n_frames: If given (and ``times`` is not), resample the overall time range
            to this many equally spaced frames.
        titles: Optional per-panel titles.
        vmin: Lower bound of the (logarithmic) color scale, in mm/h.
        vmax: Upper bound of the color scale, in mm/h.
        cmap: Name of the colormap.
        norm: Optional explicit :class:`matplotlib.colors.Normalize`. Defaults to
            a :class:`~matplotlib.colors.LogNorm` over ``[vmin, vmax]``.
        figsize: Figure size; defaults to ``(4.5 * n_panels, 4.5)``.
        interval: Delay between frames in milliseconds.
        coastline_resolution: Resolution of the cartopy coastlines
            (``"110m"``, ``"50m"`` or ``"10m"``).
        save_path: If given, save the animation to this path (e.g. ``.gif`` or
            ``.mp4``) using ``fps``.
        fps: Frames per second used when saving.

    Returns:
        The :class:`matplotlib.animation.FuncAnimation` instance.
    """
    from matplotlib import animation

    if isinstance(datasets, xr.Dataset):
        datasets = [datasets]
    datasets = list(datasets)
    if not datasets:
        raise ValueError("Provide at least one dataset.")

    frame_times = _common_times(datasets, times, n_frames)
    fields = [_interp_to_times(ds, frame_times) for ds in datasets]

    fig, _, meshes = _draw_panels(
        datasets, fields, 0, titles, vmin, vmax, cmap, norm,
        figsize, coastline_resolution,
    )
    suptitle = fig.suptitle(np.datetime_as_string(frame_times[0], unit="m"))

    def update(frame: int):
        for mesh, da in zip(meshes, fields):
            data = np.ma.masked_invalid(da.isel(time=frame).values)
            mesh.set_array(data.ravel())
        suptitle.set_text(np.datetime_as_string(frame_times[frame], unit="m"))
        return [*meshes, suptitle]

    ani = animation.FuncAnimation(
        fig, update, frames=len(frame_times), interval=interval, blit=False
    )
    if save_path is not None:
        ani.save(save_path, fps=fps)
    return ani

def make_latlon_area(
    lon_min: float,
    lat_min: float,
    lon_max: float,
    lat_max: float,
    width: int,
    height: int,
) -> geometry.AreaDefinition:
    """Create a pyresample AreaDefinition for a regular latitude/longitude grid.

    Args:
        lon_min: Western longitude bound in degrees.
        lat_min: Southern latitude bound in degrees.
        lon_max: Eastern longitude bound in degrees.
        lat_max: Northern latitude bound in degrees.
        width: Number of pixels in the longitude direction.
        height: Number of pixels in the latitude direction.

    Returns:
        A pyresample AreaDefinition using an equirectangular/lat-lon projection.
    """
    proj_dict = {
        "proj": "longlat",
        "datum": "WGS84",
    }

    area_extent = (lon_min, lat_min, lon_max, lat_max)

    return geometry.AreaDefinition(
        area_id="latlongrid",
        description=f"Regular lat/lon grid",
        proj_id="latlon",
        projection=proj_dict,
        width=width,
        height=height,
        area_extent=area_extent,
    )


def scale_bar(
        ax,
        length,
        location=(0.5, 0.05),
        linewidth=3,
        height=0.01,
        border=0.05,
        border_color="k",
        parts=4,
        zorder=50,
        textcolor="k"
):
    """
    Draw a scale bar on a cartopy map.

    Args:
        ax: The matplotlib.Axes object to draw the axes on.
        length: The length of the scale bar in meters.
        location: A tuple ``(h, w)`` defining the fractional horizontal
            position ``h`` and vertical position ``h`` in the given axes
            object.
        linewidth: The width of the line.
    """
    import cartopy.crs as ccrs
    lon_min, lon_max, lat_min, lat_max = ax.get_extent(ccrs.PlateCarree())

    lon_c = lon_min + (lon_max - lon_min) * location[0]
    lat_c = lat_min + (lat_max - lat_min) * location[1]
    transverse_merc = ccrs.TransverseMercator(lon_c, lat_c)

    x_min, x_max, y_min, y_max = ax.get_extent(transverse_merc)

    x_c = x_min + (x_max - x_min) * location[0]
    y_c = y_min + (y_max - y_min) * location[1]

    x_left = x_c - length / 2
    x_right = x_c  + length / 2

    def to_axes_coords(point):
        crs = ax.projection
        p_data = crs.transform_point(*point, src_crs=transverse_merc)
        return ax.transAxes.inverted().transform(ax.transData.transform(p_data))

    def axes_to_lonlat(point):
        p_src = ax.transData.inverted().transform(ax.transAxes.transform(point))
        return ccrs.PlateCarree().transform_point(*p_src, src_crs=ax.projection)

    left_ax = to_axes_coords([x_left, y_c])
    right_ax = to_axes_coords([x_right, y_c])

    l_ax = right_ax[0] - left_ax[0]
    l_part = l_ax / parts

    left_bg = [
        left_ax[0] - border,
        left_ax[1] - height / 2 - border
    ]

    background = Rectangle(
        left_bg,
        l_ax + 2 * border,
        height + 2 * border,
        facecolor="none",
        transform=ax.transAxes,
        zorder=zorder
    )
    ax.add_patch(background)

    for i in range(parts):
        left = left_ax[0] + i * l_part
        bottom = left_ax[1] - height / 2

        color = "k" if i % 2 == 0 else "w"
        rect = Rectangle(
            (left, bottom),
            l_part,
            height,
            facecolor=color,
            edgecolor=border_color,
            transform=ax.transAxes,
            zorder=zorder
        )
        ax.add_patch(rect)

    x_bar = [x_c - length / 2, x_c + length / 2]
    x_text = 0.5 * (left_ax[0] + right_ax[0])
    y_text = left_ax[1] + 0.5 * height + 2 * border
    ax.text(x_text,
            y_text,
            f"{length / 1e3:g} km",
            transform=ax.transAxes,
            horizontalalignment='center',
            verticalalignment='top',
            color=textcolor
    )
