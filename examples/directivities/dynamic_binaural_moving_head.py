"""
Dynamic binaural auralization with a moving and rotating listener head.

This example demonstrates full dynamic binaural rendering inside a non-shoebox
L-shaped 3D room:

- Room geometry built from a 2D polygon floorplan (``RoomGeometry.from_floorplan``).
- Stationary speech source and a listener walking while turning their head
  (``Trajectory`` with position keyframes and quaternion SLERP yaw rotation).
- Co-located left/right KEMAR HRTFs loaded via ``MeasuredDirectivityFile`` and
  attached to a single moving ``Microphone`` so both ears share rigid-body
  rotation (:math:`R_{\\mathrm{eff}}(t) = R_{\\mathrm{traj}}(t) R_{\\mathrm{dir}}`).
- Hybrid dynamic early reflections (ISM + minimum-phase HRTF + VDL ITD) and
  coarse-anchor dynamic late reverberation (ray tracing with equal-power
  crossfading).
"""

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.spatial.transform import Rotation

import pyroomacoustics as pra
from pyroomacoustics.directivities import MeasuredDirectivityFile, Rotation3D


def _segment_ild_db(stereo: np.ndarray, fs: float, t0: float, t1: float) -> float:
    """Compute Left-minus-Right interaural level difference (dB) over [t0, t1]."""
    i0 = max(0, int(round(t0 * fs)))
    i1 = min(stereo.shape[1], int(round(t1 * fs)))
    rms_l = float(np.sqrt(np.mean(stereo[0, i0:i1] ** 2)) + 1e-12)
    rms_r = float(np.sqrt(np.mean(stereo[1, i0:i1] ** 2)) + 1e-12)
    return 20.0 * float(np.log10(rms_l / rms_r))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate a moving & rotating binaural listener in an L-shaped room."
    )
    parser.add_argument(
        "--hrtf",
        type=Path,
        default="mit_kemar_normal_pinna.sofa",
        help="Path or bundled filename of a SOFA HRTF file.",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(__file__).parents[1] / "input_samples/cmu_arctic_us_axb_a0004.wav",
        help="Path to dry mono speech WAV file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parents[1]
        / "output_samples/dynamic_binaural_moving_head.wav",
        help="Path to output binaural WAV file.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip matplotlib figure generation (useful for headless runs).",
    )
    args = parser.parse_args()

    fs, speech_raw = wavfile.read(args.source)
    speech = speech_raw.astype(np.float64)
    if speech.ndim > 1:
        speech = speech[:, 0]
    speech /= np.max(np.abs(speech)) + 1e-12
    duration = len(speech) / fs

    # 1. Load KEMAR left/right HRTF directivities (no SH resampling needed;
    #    dynamic rendering uses spherical Delaunay interpolation + min-phase/ITD).
    #    Identity orientation keeps the SOFA head frame (+x nose, +y left, +z up)
    #    aligned with the Trajectory body frame.
    hrtf = MeasuredDirectivityFile(path=args.hrtf, fs=fs)
    identity_rot = Rotation3D.from_matrix(np.eye(3))
    dir_left = hrtf.get_mic_directivity("left", orientation=identity_rot)
    dir_right = hrtf.get_mic_directivity("right", orientation=identity_rot)

    # 2. L-shaped 3D room (2.8 m ceiling height) with realistic wall scattering
    corners = np.array(
        [
            [0.0, 0.0],
            [7.0, 0.0],
            [7.0, 3.2],
            [4.0, 3.2],
            [4.0, 6.0],
            [0.0, 6.0],
        ]
    )  # row-major shape (N, 2)
    wall_mat = pra.Material(energy_absorption=0.22, scattering=0.25)
    floor_mat = pra.Material(energy_absorption=0.35, scattering=0.20)
    geom = pra.RoomGeometry.from_floorplan(
        corners,
        height=2.8,
        materials=wall_mat,
        floor_material=floor_mat,
        ceiling_material=wall_mat,
    )

    # 3. Stationary talker in the upper wing; listener walks across the lower wing
    #    while turning their head so the talker sweeps from left to right.
    source = pra.Source([2.0, 4.8, 1.5], name="talker")

    key_times = np.array([0.0, 0.5 * duration, duration])
    key_positions = np.array(
        [
            [1.6, 1.8, 1.5],
            [3.2, 2.0, 1.5],
            [5.2, 1.6, 1.5],
        ]
    )
    # Listener starts facing +15 deg (talker ~67 deg to the left), passes
    # straight-ahead (~115 deg) at midpoint, and ends facing 215 deg (talker
    # ~80 deg to the right).
    key_yaws_deg = np.array([[15.0], [115.0], [215.0]])
    head_traj = pra.Trajectory(
        times=key_times,
        positions=key_positions,
        orientations=Rotation.from_euler("z", key_yaws_deg, degrees=True),
        interpolation="linear",
    )

    # Co-located binaural pair sharing one moving/rotating head trajectory
    binaural_head = pra.Microphone(
        head_traj,
        directivity=[dir_left, dir_right],
        name="kemar_head",
    )

    # 4. Run hybrid dynamic ISM + coarse-anchor dynamic RT
    sim = pra.Simulator(
        geom,
        fs=fs,
        medium=pra.Medium(air_absorption=True),
        ism=pra.ISMConfig(max_order=2),
        rt=pra.RayTracingConfig(n_rays=20000),
        dynamic=pra.DynamicConfig(
            update_rate=150.0,
            rt_max_dist=0.75,
            rt_max_angle=35.0,
        ),
    )

    t0 = time.perf_counter()
    result = sim.compute_dynamic(
        sources=source, mics=binaural_head, duration=duration, seed=42
    )
    t_compute = time.perf_counter() - t0

    t1 = time.perf_counter()
    rendered = result.render([speech])
    t_render = time.perf_counter() - t1

    n_anchors = 0 if result.rt_anchor_times is None else len(result.rt_anchor_times)
    print(
        f"Dynamic binaural scene ({duration:.2f} s, fs={fs} Hz): "
        f"{len(result.control_times)} ISM frames, {n_anchors} RT anchors"
    )
    if result.rt_anchor_times is not None:
        print(
            "  RT anchor times (s): "
            + ", ".join(f"{t:.2f}" for t in result.rt_anchor_times)
        )
    print(f"  compute_dynamic: {t_compute:.3f} s | render: {t_render:.3f} s")

    # Report ILD shift across the head turn
    ild_start = _segment_ild_db(rendered, fs, 0.05 * duration, 0.30 * duration)
    ild_mid = _segment_ild_db(rendered, fs, 0.40 * duration, 0.60 * duration)
    ild_end = _segment_ild_db(rendered, fs, 0.70 * duration, 0.95 * duration)
    print(
        f"  ILD (L - R): start={ild_start:+.2f} dB, "
        f"mid={ild_mid:+.2f} dB, end={ild_end:+.2f} dB"
    )

    peak = float(np.max(np.abs(rendered)))
    if peak > 0.0:
        rendered = rendered * (0.95 / peak)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    wav_int16 = np.clip(rendered.T * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(args.output, int(fs), wav_int16)
    print(f"Saved binaural output to {args.output}")

    if not args.no_plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

        # Left: L-shaped floorplan + head trajectory and look-direction arrows
        ax = axes[0]
        poly = np.vstack([corners, corners[:1]])
        ax.plot(poly[:, 0], poly[:, 1], "k-", lw=1.8)
        ts_dense = np.linspace(0.0, duration, 80)
        pts = head_traj.position_at(ts_dense)
        ax.plot(pts[:, 0], pts[:, 1], "C0-", lw=2.0, label="Head path")
        ax.scatter(2.0, 4.8, c="C3", s=80, marker="*", zorder=5, label="Talker")

        # Draw head look-direction arrows (+x body axis in world frame)
        arrow_ts = np.linspace(0.0, duration, 7)
        for ta in arrow_ts:
            p = head_traj.position_at(ta)
            fwd = head_traj.rotation_at(ta) @ np.array([1.0, 0.0, 0.0])
            ax.arrow(
                p[0],
                p[1],
                0.45 * fwd[0],
                0.45 * fwd[1],
                head_width=0.14,
                color="C1",
                length_includes_head=True,
                zorder=4,
            )
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title("L-Shaped Room & Head Orientation")
        ax.set_aspect("equal")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

        # Right: Binaural waveforms
        ax = axes[1]
        t_sig = np.arange(rendered.shape[1]) / fs
        ax.plot(t_sig, rendered[0], alpha=0.75, lw=0.8, label="Left ear")
        ax.plot(t_sig, rendered[1], alpha=0.75, lw=0.8, label="Right ear")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.set_title("Rendered Binaural Signal")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
