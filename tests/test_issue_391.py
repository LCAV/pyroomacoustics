"""
Regression tests for issue #391: ``MeasuredDirectivity.plot_response`` and
``Room.plot()`` with measured (SOFA) directivities.

https://github.com/LCAV/pyroomacoustics/issues/391
"""

import sys
import warnings
from unittest import mock

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from mpl_toolkits.mplot3d import Axes3D

import pyroomacoustics as pra
from pyroomacoustics.directivities import (
    MeasuredDirectivity,
    MeasuredDirectivityFile,
    Rotation3D,
)
from pyroomacoustics.doa import GridSphere

FS = 16000
N_IR = 64
ROOM_DIM = [6.0, 6.0, 2.4]
SRC_POS = [1.52, 0.883, 1.044]
MIC_POS = [2.31, 1.65, 1.163]

AZIMUTH_PLOT = np.linspace(0.0, 360.0, 37, endpoint=True)
COLATITUDE_PLOT = np.linspace(0.0, 180.0, 19, endpoint=True)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _synthetic_directivity(
    fs=FS, n_points=200, n_ir=N_IR, zero=False, orientation=None
):
    if orientation is None:
        orientation = Rotation3D([0, 0], "yz", degrees=True)
    rng = np.random.default_rng(391)
    grid = GridSphere(n_points=n_points)
    irs = np.zeros((n_points, n_ir)) if zero else rng.standard_normal((n_points, n_ir))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return MeasuredDirectivity(orientation, grid, irs, fs)


@pytest.fixture(scope="module")
def synth_directivity():
    return _synthetic_directivity()


def _artist_count(ax):
    return len(ax.lines) + len(ax.collections)


def _polar_radius(ax, offset=(0.0, 0.0)):
    xy = ax.lines[-1].get_xydata()
    return np.hypot(xy[:, 0] - offset[0], xy[:, 1] - offset[1])


def _normalized_magnitude(directivity, irs, freq_bin):
    magnitude = np.abs(np.fft.rfft(irs, axis=-1))[:, freq_bin]
    norm = np.abs(np.fft.rfft(directivity._irs, axis=-1))[:, freq_bin].max()
    return magnitude / norm


def _capture_surface(directivity, ax, **kwargs):
    with mock.patch.object(ax, "plot_surface", wraps=ax.plot_surface) as surface:
        ret = directivity.plot_response(ax=ax, **kwargs)
    assert surface.call_count == 1
    return ret, surface.call_args.args[:3]


# ---------------------------------------------------------------------------
# Room.plot integration tests
# ---------------------------------------------------------------------------


def test_room_plot_3d_with_sofa_source_and_mic():
    """Issue #391: 3-D ``Room.plot`` works end-to-end with SOFA source and mic."""
    src_dir = MeasuredDirectivityFile(
        "LSPs_HATS_GuitarCabinets_Akustikmessplatz", fs=48000
    ).get_source_directivity(
        "Yamaha_DXR8", orientation=Rotation3D([73, 54], "yz", degrees=True)
    )
    mic_dir = MeasuredDirectivityFile(
        "AKG_c480_c414_CUBE", fs=48000
    ).get_mic_directivity(
        "AKG_c480", orientation=Rotation3D([0, 0], "yz", degrees=True)
    )

    room = pra.ShoeBox(ROOM_DIM, fs=48000, max_order=1)
    room.add_source(SRC_POS, directivity=src_dir)
    room.add_microphone(MIC_POS, directivity=mic_dir)

    fig_off, ax_off = room.plot(plot_directivity=False)
    fig_on, ax_on = room.plot(plot_directivity=True)

    assert isinstance(fig_on, plt.Figure)
    assert isinstance(ax_off, Axes3D) and isinstance(ax_on, Axes3D)
    assert _artist_count(ax_on) >= _artist_count(ax_off) + 2


def test_room_plot_passes_position_and_angles(synth_directivity):
    """``Room.plot`` calls ``plot_response`` centred on the source."""
    room = pra.ShoeBox(ROOM_DIM, fs=FS, max_order=0)
    room.add_source(SRC_POS, directivity=synth_directivity)

    with mock.patch.object(
        MeasuredDirectivity, "plot_response", autospec=True
    ) as plot_response:
        plot_response.side_effect = lambda self, *a, **k: k["ax"]
        room.plot()

    assert plot_response.call_count == 1
    kwargs = plot_response.call_args.kwargs
    np.testing.assert_allclose(kwargs["offset"], SRC_POS)
    assert kwargs["degrees"] is True
    colatitude = np.asarray(kwargs["colatitude"])
    assert colatitude.min() == pytest.approx(0.0)
    assert colatitude.max() == pytest.approx(180.0)


# ---------------------------------------------------------------------------
# MeasuredDirectivity.plot_response unit tests
# ---------------------------------------------------------------------------


def test_plot_response_polar_and_3d_match_get_response(synth_directivity):
    """Polar and 3-D plots draw the normalized magnitude of ``get_response``."""
    freq_bin = 6
    offset = np.array(SRC_POS)

    # Polar (2-D)
    fig, ax_polar = plt.subplots()
    ret = synth_directivity.plot_response(
        azimuth=AZIMUTH_PLOT,
        degrees=True,
        ax=ax_polar,
        offset=offset,
        freq_bin=freq_bin,
    )
    assert ret is ax_polar
    irs_2d = synth_directivity.get_response(
        azimuth=AZIMUTH_PLOT, colatitude=np.full(AZIMUTH_PLOT.shape, 90.0), degrees=True
    )
    expected_2d = _normalized_magnitude(synth_directivity, irs_2d, freq_bin)
    np.testing.assert_allclose(_polar_radius(ax_polar, offset), expected_2d, atol=1e-12)

    # Also creates axes when ax=None
    auto_polar = synth_directivity.plot_response(azimuth=AZIMUTH_PLOT)
    assert isinstance(auto_polar, Axes) and _artist_count(auto_polar) > 0
    auto_3d = synth_directivity.plot_response(
        azimuth=AZIMUTH_PLOT, colatitude=COLATITUDE_PLOT
    )
    assert isinstance(auto_3d, Axes3D) and _artist_count(auto_3d) > 0

    # 3-D surface
    fig3d = plt.figure()
    ax_3d = fig3d.add_subplot(1, 1, 1, projection="3d")
    ax_3d.set_title("my room")
    ret3d, (X, Y, Z) = _capture_surface(
        synth_directivity,
        ax_3d,
        azimuth=AZIMUTH_PLOT,
        colatitude=COLATITUDE_PLOT,
        degrees=True,
        offset=offset,
        freq_bin=freq_bin,
    )
    assert ret3d is ax_3d
    assert X.shape == Y.shape == Z.shape == (len(COLATITUDE_PLOT), len(AZIMUTH_PLOT))
    assert (ax_3d.get_xlabel(), ax_3d.get_ylabel(), ax_3d.get_zlabel()) == (
        "x",
        "y",
        "z",
    )
    assert ax_3d.get_title() == "my room"

    AZI, COL = np.meshgrid(AZIMUTH_PLOT, COLATITUDE_PLOT)
    irs_3d = synth_directivity.get_response(
        azimuth=AZI.flatten(), colatitude=COL.flatten(), degrees=True
    )
    expected_3d = _normalized_magnitude(synth_directivity, irs_3d, freq_bin).reshape(
        AZI.shape
    )
    radius = np.sqrt((X - offset[0]) ** 2 + (Y - offset[1]) ** 2 + (Z - offset[2]) ** 2)
    np.testing.assert_allclose(radius, expected_3d, atol=1e-12)
    assert 0.0 <= radius.min() and radius.max() <= 1.0 + 1e-12


def test_plot_response_radians_and_input_shapes(synth_directivity):
    """``degrees=False`` matches ``degrees=True``, and list/scalar inputs work."""
    fig, (ax_deg, ax_rad, ax_list, ax_scalar) = plt.subplots(1, 4)
    synth_directivity.plot_response(azimuth=AZIMUTH_PLOT, degrees=True, ax=ax_deg)
    synth_directivity.plot_response(
        azimuth=np.radians(AZIMUTH_PLOT), degrees=False, ax=ax_rad
    )
    np.testing.assert_allclose(
        ax_deg.lines[-1].get_xydata(), ax_rad.lines[-1].get_xydata()
    )

    synth_directivity.plot_response(azimuth=[0, 90, 180, 270], ax=ax_list)
    assert ax_list.lines[-1].get_xydata().shape == (4, 2)
    synth_directivity.plot_response(azimuth=45.0, ax=ax_scalar)
    assert ax_scalar.lines[-1].get_xydata().shape == (1, 2)

    fig3d = plt.figure()
    ax3d_deg = fig3d.add_subplot(1, 2, 1, projection="3d")
    ax3d_rad = fig3d.add_subplot(1, 2, 2, projection="3d")
    _, deg = _capture_surface(
        synth_directivity,
        ax3d_deg,
        azimuth=AZIMUTH_PLOT,
        colatitude=COLATITUDE_PLOT,
        degrees=True,
    )
    _, rad = _capture_surface(
        synth_directivity,
        ax3d_rad,
        azimuth=np.radians(AZIMUTH_PLOT),
        colatitude=np.radians(COLATITUDE_PLOT),
        degrees=False,
    )
    for a, b in zip(deg, rad):
        np.testing.assert_allclose(a, b)


def test_plot_response_follows_set_orientation():
    """Updating orientation rotates the plotted pattern to match a fresh instance."""
    directivity = _synthetic_directivity(
        orientation=Rotation3D([0, 0], "yz", degrees=True)
    )
    fresh = _synthetic_directivity(orientation=Rotation3D([0, 90], "yz", degrees=True))
    fig, (ax_before, ax_after, ax_fresh) = plt.subplots(1, 3)

    directivity.plot_response(azimuth=AZIMUTH_PLOT, ax=ax_before)
    directivity.set_orientation(Rotation3D([0, 90], "yz", degrees=True))
    directivity.plot_response(azimuth=AZIMUTH_PLOT, ax=ax_after)
    fresh.plot_response(azimuth=AZIMUTH_PLOT, ax=ax_fresh)

    assert not np.allclose(
        ax_before.lines[-1].get_xydata(), ax_after.lines[-1].get_xydata()
    )
    np.testing.assert_allclose(
        ax_after.lines[-1].get_xydata(), ax_fresh.lines[-1].get_xydata()
    )


def test_plot_response_freq_bin_options(synth_directivity):
    """Default 1 kHz bin, int/float equivalence, DC/Nyquist, and low-fs clipping."""
    default_bin = int(round(1000.0 / FS * N_IR))
    fig, axes = plt.subplots(1, 6)

    synth_directivity.plot_response(azimuth=AZIMUTH_PLOT, ax=axes[0])
    synth_directivity.plot_response(
        azimuth=AZIMUTH_PLOT, ax=axes[1], freq_bin=default_bin
    )
    synth_directivity.plot_response(
        azimuth=AZIMUTH_PLOT, ax=axes[2], freq_bin=np.int64(default_bin)
    )
    synth_directivity.plot_response(
        azimuth=AZIMUTH_PLOT,
        ax=axes[3],
        freq_bin=np.float32((default_bin + 0.5) / N_IR),
    )
    synth_directivity.plot_response(azimuth=AZIMUTH_PLOT, ax=axes[4], freq_bin=0)
    synth_directivity.plot_response(
        azimuth=AZIMUTH_PLOT, ax=axes[5], freq_bin=N_IR // 2
    )

    ref = axes[0].lines[-1].get_xydata()
    for ax in axes[1:4]:
        np.testing.assert_allclose(ax.lines[-1].get_xydata(), ref)
    assert not np.allclose(axes[4].lines[-1].get_xydata(), ref)
    assert np.all(np.isfinite(axes[4].lines[-1].get_xydata()))
    assert np.all(np.isfinite(axes[5].lines[-1].get_xydata()))

    # When 1 kHz exceeds Nyquist, default bin clips to the last bin
    low_fs = _synthetic_directivity(fs=1000, n_ir=N_IR)
    fig_lo, (ax_def, ax_last) = plt.subplots(1, 2)
    low_fs.plot_response(azimuth=AZIMUTH_PLOT, ax=ax_def)
    low_fs.plot_response(azimuth=AZIMUTH_PLOT, ax=ax_last, freq_bin=N_IR // 2)
    np.testing.assert_allclose(
        ax_def.lines[-1].get_xydata(), ax_last.lines[-1].get_xydata()
    )


def test_plot_response_all_zero_responses():
    """All-zero IRs draw a finite point at the offset with no RuntimeWarning."""
    directivity = _synthetic_directivity(zero=True)
    offset = [1.0, 2.0, 3.0]
    fig, ax = plt.subplots()

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        directivity.plot_response(azimuth=AZIMUTH_PLOT, ax=ax, offset=offset)

    np.testing.assert_allclose(_polar_radius(ax, offset), 0.0)


@pytest.mark.parametrize(
    "freq_bin, error",
    [
        (-1, ValueError),
        (-1e-4, ValueError),
        (0.75, ValueError),
        (N_IR // 2 + 1, ValueError),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        ("4", TypeError),
        (True, TypeError),
        (np.bool_(True), TypeError),
    ],
)
def test_plot_response_rejects_bad_freq_bin(synth_directivity, freq_bin, error):
    """Out-of-range, non-finite, or wrong-type ``freq_bin`` values are rejected."""
    with pytest.raises(error):
        synth_directivity.plot_response(azimuth=AZIMUTH_PLOT, freq_bin=freq_bin)


def test_plot_response_requires_matplotlib(synth_directivity, monkeypatch):
    """Warns and returns ``None`` when matplotlib is unavailable."""
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)

    with pytest.warns(UserWarning, match="Matplotlib is required"):
        ret = synth_directivity.plot_response(azimuth=AZIMUTH_PLOT)

    assert ret is None
