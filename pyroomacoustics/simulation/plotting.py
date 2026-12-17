# Plotting utilities for stateless 3D room geometries and RIRResult
# Copyright (C) 2026  Robin Scheibler
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# You should have received a copy of the MIT License along with this program. If
# not, see <https://opensource.org/licenses/MIT>.
"""Visualization helpers for ``RoomGeometry`` (3D and top-down) and ``RIRResult``."""

import warnings
from typing import Optional

import numpy as np

from .config import SeedLike
from .geometry import RoomGeometry
from .result import RIRResult
from .transducers import (
    MicrophonesInput,
    SourcesInput,
    normalize_microphones,
    normalize_sources,
)


def plot_scene(
    geometry: RoomGeometry,
    *,
    sources: Optional[SourcesInput] = None,
    mics: Optional[MicrophonesInput] = None,
    result: Optional[RIRResult] = None,
    img_order: int = 0,
    view: str = "3d",
    plot_directivity: bool = True,
    plot_walls: bool = True,
    mic_marker_size: float = 20.0,
    figsize=None,
    ax=None,
):
    """
    Plot a 3D room geometry along with optional sources, microphones, and ISM
    image sources.

    Parameters
    ----------
    geometry : RoomGeometry
        Room geometry to visualize.
    sources : SourcesInput, optional
        Sources to draw.
    mics : MicrophonesInput, optional
        Microphones to draw.
    result : RIRResult, optional
        Simulation result containing ``ism_paths`` (computed with
        ``return_paths=True``) for drawing image sources when ``img_order > 0``.
    img_order : int, optional
        Maximum image source order to display from ``result.ism_paths``
        (default: ``0``, real sources only).
    view : {"3d", "top"}, optional
        ``"3d"`` renders a 3D perspective plot; ``"top"`` renders a crisp 2D
        top-down XY floorplan projection. Default: ``"3d"``.
    plot_directivity : bool, optional
        Draw source and microphone directivity patterns when present.
    plot_walls : bool, optional
        Draw room walls/polygons (ignored for ``AnechoicGeometry``).
    mic_marker_size : float, optional
        Marker size for microphones.
    figsize : tuple of float, optional
        Matplotlib figure size.
    ax : matplotlib Axes, optional
        Existing axes to draw onto.

    Returns
    -------
    fig, ax
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        warnings.warn("Matplotlib is required for plotting")
        return None, None

    if view not in ("3d", "top"):
        raise ValueError(f"`view` must be '3d' or 'top' (got {view!r}).")

    src_tuple = normalize_sources(sources) if sources is not None else ()
    mic_tuple = normalize_microphones(mics) if mics is not None else ()

    markers = ["o", "s", "v", "."]
    cmap = plt.get_cmap("YlGnBu")

    if view == "top":
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.get_figure()
        ax.set_aspect("equal", adjustable="box")

        if plot_walls and not geometry.is_anechoic:
            for corners in geometry.wall_corners:
                xs = np.append(corners[:, 0], corners[0, 0])
                ys = np.append(corners[:, 1], corners[0, 1])
                ax.plot(xs, ys, color="k", linewidth=0.8, alpha=0.7)

        src_ch_offset = 0
        for i, src in enumerate(src_tuple):
            ax.scatter(
                src.position[0],
                src.position[1],
                c=[cmap(1.0)],
                s=30,
                marker=markers[i % len(markers)],
                edgecolor=cmap(1.0),
            )
            if (
                img_order > 0
                and result is not None
                and result.ism_paths is not None
                and src_ch_offset < len(result.ism_paths)
            ):
                paths = result.ism_paths[src_ch_offset]
                mask = (paths.orders > 0) & (paths.orders <= img_order)
                if np.any(mask):
                    att_mean = np.maximum(
                        np.mean(paths.attenuations, axis=0)[mask], 1e-6
                    )
                    val = np.clip((np.log2(att_mean) + 10.0) / 10.0, 0.0, 1.0)
                    ax.scatter(
                        paths.images[mask, 0],
                        paths.images[mask, 1],
                        c=cmap(val),
                        s=20,
                        marker=markers[i % len(markers)],
                    )
            src_ch_offset += src.n_channels

        for mic in mic_tuple:
            ax.scatter(
                mic.position[0],
                mic.position[1],
                marker="x",
                linewidth=1.0,
                s=mic_marker_size,
                c="k",
            )

        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        return fig, ax

    # 3D view
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    if ax is None:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.get_figure()

    if plot_walls and not geometry.is_anechoic:
        poly_verts = [c.tolist() for c in geometry.wall_corners]
        poly = Poly3DCollection(
            poly_verts,
            alpha=0.2,
            facecolor=(0.8, 0.85, 0.9),
            edgecolor=(0.2, 0.2, 0.2),
            linewidths=0.6,
        )
        ax.add_collection3d(poly)

    has_drawn_img = False
    dir_az = None
    dir_co = None
    src_ch_offset = 0
    for i, src in enumerate(src_tuple):
        ax.scatter(
            src.position[0],
            src.position[1],
            src.position[2],
            c=[cmap(1.0)],
            s=30,
            marker=markers[i % len(markers)],
            edgecolor=cmap(1.0),
        )
        if plot_directivity:
            for d in src.directivities:
                if d is not None and hasattr(d, "plot_response"):
                    if dir_az is None:
                        dir_az = np.linspace(0, 360, 361)
                        dir_co = np.linspace(0, 180, 180)
                    ax = d.plot_response(
                        azimuth=dir_az,
                        colatitude=dir_co,
                        degrees=True,
                        ax=ax,
                        offset=src.position,
                    )

        if (
            img_order > 0
            and result is not None
            and result.ism_paths is not None
            and src_ch_offset < len(result.ism_paths)
        ):
            paths = result.ism_paths[src_ch_offset]
            mask = (paths.orders > 0) & (paths.orders <= img_order)
            if np.any(mask):
                has_drawn_img = True
                att_mean = np.maximum(np.mean(paths.attenuations, axis=0)[mask], 1e-6)
                val = np.clip((np.log2(att_mean) + 10.0) / 10.0, 0.0, 1.0)
                ax.scatter(
                    paths.images[mask, 0],
                    paths.images[mask, 1],
                    paths.images[mask, 2],
                    c=cmap(val),
                    s=20,
                    marker=markers[i % len(markers)],
                    edgecolor=cmap(val),
                )
        src_ch_offset += src.n_channels

    for mic in mic_tuple:
        ax.scatter(
            mic.position[0],
            mic.position[1],
            mic.position[2],
            marker="x",
            linewidth=1.0,
            s=mic_marker_size,
            c="k",
        )
        if plot_directivity:
            for d in mic.directivities:
                if d is not None and hasattr(d, "plot_response"):
                    if dir_az is None:
                        dir_az = np.linspace(0, 360, 361)
                        dir_co = np.linspace(0, 180, 180)
                    ax = d.plot_response(
                        azimuth=dir_az,
                        colatitude=dir_co,
                        degrees=True,
                        ax=ax,
                        offset=mic.position,
                    )

    if not has_drawn_img or img_order == 0:
        if not geometry.is_anechoic:
            bbox = geometry.bbox
            ax.set_xlim3d(bbox[0, 0], bbox[1, 0])
            ax.set_ylim3d(bbox[0, 1], bbox[1, 1])
            ax.set_zlim3d(bbox[0, 2], bbox[1, 2])
        else:
            pts = [s.position for s in src_tuple] + [m.position for m in mic_tuple]
            if pts:
                arr = np.vstack(pts)
                lo = np.min(arr, axis=0) - 0.5
                hi = np.max(arr, axis=0) + 0.5
                ax.set_xlim3d(lo[0], hi[0])
                ax.set_ylim3d(lo[1], hi[1])
                ax.set_zlim3d(lo[2], hi[2])

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    return fig, ax


def plot_rir(
    result: RIRResult,
    *,
    select=None,
    FD: bool = False,
    kind: Optional[str] = None,
    seed: SeedLike = None,
):
    """
    Plot impulse responses, transfer functions, or spectrograms from ``RIRResult``.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        warnings.warn("Matplotlib is required for plotting")
        return None, None

    if kind is None:
        kind = "tf" if FD else "ir"

    if kind == "ir":
        y_label = None
        x_label = "Time (ms)"
    elif kind == "tf":
        x_label = "Freq. (kHz)"
        y_label = "Power (dB)"
    elif kind == "spec":
        x_label = "Time (ms)"
        y_label = "Freq. (kHz)"
    else:
        raise ValueError("The value of 'kind' should be 'ir', 'tf', or 'spec'.")

    n_src = result.n_sources
    n_mic = result.n_mics
    if select is None:
        pairs = [(r, s) for r in range(n_mic) for s in range(n_src)]
    elif isinstance(select, int):
        pairs = [(select, s) for s in range(n_src)]
    elif isinstance(select, (list, tuple)):
        if (
            len(select) == 2
            and isinstance(select[0], int)
            and isinstance(select[1], int)
        ):
            pairs = [select]
        else:
            pairs = select
    else:
        raise ValueError('Invalid type for "select".')

    if len(pairs) == 0:
        raise ValueError("`select` cannot be empty.")

    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)

    def plot_func(ax, h):
        if len(h) == 0:
            return
        if kind == "ir":
            ax.plot(np.arange(len(h)) / float(result.fs / 1000.0), h)
        elif kind == "tf":
            H = 20.0 * np.log10(np.abs(np.fft.rfft(h)) + 1e-15)
            freq = np.arange(H.shape[0]) / max(1, h.shape[0]) * (result.fs / 1000.0)
            ax.plot(freq, H)
        elif kind == "spec":
            h_n = h + rng.normal(size=h.shape) * 1e-15
            ax.specgram(h_n, Fs=result.fs / 1000.0)

    if select is None:
        fig, axes = plt.subplots(n_mic, n_src, squeeze=False, sharex=True, sharey=True)
        for r in range(n_mic):
            for s in range(n_src):
                h = result.rirs[r, s, : int(result.lengths[r, s])]
                plot_func(axes[r, s], h)
        for r in range(n_mic):
            if y_label is not None:
                axes[r, 0].set_ylabel(y_label)
            axes[r, -1].annotate(
                f"Mic {r}",
                xy=(1.02, 0.5),
                xycoords="axes fraction",
                rotation=270,
                ha="left",
                va="center",
            )
        for s in range(n_src):
            axes[0, s].set_title(f"Source {s}", fontsize="medium")
            if x_label is not None:
                axes[-1, s].set_xlabel(x_label)
        fig.align_ylabels(axes[:, 0])
        fig.tight_layout()
    else:
        fig, axes = plt.subplots(len(pairs), 1, squeeze=False, sharex=True, sharey=True)
        for k, (r, s) in enumerate(pairs):
            h = result.rirs[r, s, : int(result.lengths[r, s])]
            plot_func(axes[k, 0], h)
            if len(pairs) == 1:
                axes[k, 0].set_title(f"Mic {r}, Source {s}")
            else:
                axes[k, 0].annotate(
                    f"M{r}, S{s}",
                    xy=(1.02, 0.5),
                    xycoords="axes fraction",
                    rotation=270,
                    ha="left",
                    va="center",
                )
            if y_label is not None:
                axes[k, 0].set_ylabel(y_label)
        if x_label is not None:
            axes[-1, 0].set_xlabel(x_label)
        fig.align_ylabels(axes[:, 0])
        fig.tight_layout()

    return fig, axes
