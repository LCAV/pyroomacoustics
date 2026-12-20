"""
Moving sound source auralization and Doppler shift demonstration.

This example simulates a sound source moving linearly past a stationary stereo
microphone pair in a 3D shoebox room using ``Trajectory``, ``Simulator``, and
``compute_dynamic``.

Because ``DynamicResult`` is signal-independent, the same precomputed dynamic
scene is rendered twice without recomputing geometry or paths:

1. With a 1 kHz pure tone, verifying the approaching and receding Doppler
   frequency shifts against the analytical formula :math:`f_0 / (1 \\mp v / c)`.
2. With a dry speech recording, written to a stereo WAV file.
"""

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.io import wavfile

import pyroomacoustics as pra


def _peak_frequency(
    signal: np.ndarray, fs: float, f_min: float = 500.0, f_max: float = 1500.0
) -> float:
    """Estimate dominant frequency in [f_min, f_max] Hz via Hann-windowed FFT."""
    window = np.hanning(len(signal))
    n_fft = 1 << int(np.ceil(np.log2(max(len(signal) * 8, 4096))))
    spec = np.abs(np.fft.rfft(signal * window, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    mask = (freqs >= f_min) & (freqs <= f_max)
    band_freqs = freqs[mask]
    band_spec = spec[mask]
    return float(band_freqs[int(np.argmax(band_spec))])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate a moving sound source with Doppler shift in a 3D shoebox room."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(__file__).parent / "input_samples/cmu_arctic_us_aew_a0001.wav",
        help="Path to dry mono speech WAV file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "output_samples/dynamic_moving_source.wav",
        help="Path to output stereo WAV file.",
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

    # 1. Room geometry (10 m x 6 m x 3 m shoebox with moderate absorption)
    geom = pra.ShoeBoxGeometry(
        [10.0, 6.0, 3.0],
        materials=pra.Material(energy_absorption=0.35),
    )

    # 2. Moving source sweeping from x = 1.0 m to x = 9.0 m past the stereo array
    start_pos = np.array([1.0, 2.0, 1.5])
    end_pos = np.array([9.0, 2.0, 1.5])
    src_traj = pra.Trajectory.linear(start_pos, end_pos, duration=duration)
    speed = float(np.linalg.norm(end_pos - start_pos) / duration)

    # 3. Stationary stereo microphone pair near the center of the room
    mics = [
        pra.Microphone([4.85, 3.2, 1.5], name="left"),
        pra.Microphone([5.15, 3.2, 1.5], name="right"),
    ]

    # 4. Precompute the signal-independent dynamic acoustic scene
    t0 = time.perf_counter()
    result = pra.compute_dynamic(
        geom,
        fs=fs,
        sources=pra.Source(src_traj, name="moving_talker"),
        mics=mics,
        duration=duration,
        ism=pra.ISMConfig(max_order=3),
        dynamic=pra.DynamicConfig(update_rate=200.0),
        seed=0,
    )
    t_compute = time.perf_counter() - t0
    print(
        f"Computed dynamic scene ({duration:.2f} s, speed={speed:.2f} m/s, "
        f"{len(result.control_times)} control frames) in {t_compute:.3f} s"
    )

    # 5. Render a 1 kHz pure tone through the same DynamicResult to verify Doppler
    f0 = 1000.0
    t_vec = np.arange(len(speech), dtype=np.float64) / fs
    tone = 0.5 * np.sin(2.0 * np.pi * f0 * t_vec)

    # Also compute a direct-path-only (anechoic) pass-by for clean Doppler comparison
    anechoic_res = pra.compute_dynamic(
        pra.AnechoicGeometry(),
        fs=fs,
        sources=pra.Source(src_traj),
        mics=mics[0],
        duration=duration,
        dynamic=pra.DynamicConfig(update_rate=200.0),
    )
    tone_direct = anechoic_res.render([tone])[0]

    # Measure frequency in an approaching window and a receding window
    c = result.speed_of_sound
    t_approach_0, t_approach_1 = 0.05 * duration, 0.25 * duration
    t_recede_0, t_recede_1 = 0.75 * duration, 0.95 * duration
    f_app_meas = _peak_frequency(
        tone_direct[int(t_approach_0 * fs) : int(t_approach_1 * fs)], fs
    )
    f_rec_meas = _peak_frequency(
        tone_direct[int(t_recede_0 * fs) : int(t_recede_1 * fs)], fs
    )

    # Radial velocity at window midpoints: v_radial = dot(v_src, u_src_to_mic)
    def _expected_doppler(t_mid: float) -> float:
        p_s = src_traj.position_at(t_mid)
        v_s = src_traj.velocity_at(t_mid)
        u_sm = np.array([4.85, 3.2, 1.5]) - p_s
        u_sm /= np.linalg.norm(u_sm)
        v_rad = float(np.dot(v_s, u_sm))
        return f0 / (1.0 - v_rad / c)

    f_app_ref = _expected_doppler(0.5 * (t_approach_0 + t_approach_1))
    f_rec_ref = _expected_doppler(0.5 * (t_recede_0 + t_recede_1))
    print(
        f"Doppler check (f0={f0:.1f} Hz, c={c:.2f} m/s):\n"
        f"  Approaching: measured={f_app_meas:.2f} Hz, analytical={f_app_ref:.2f} Hz "
        f"(err={f_app_meas - f_app_ref:+.2f} Hz)\n"
        f"  Receding:    measured={f_rec_meas:.2f} Hz, analytical={f_rec_ref:.2f} Hz "
        f"(err={f_rec_meas - f_rec_ref:+.2f} Hz)"
    )

    # 6. Render the speech signal in the reverberant room and save stereo WAV
    t1 = time.perf_counter()
    rendered = result.render([speech])
    t_render = time.perf_counter() - t1
    print(f"Rendered reverberant stereo speech ({rendered.shape}) in {t_render:.3f} s")

    peak = float(np.max(np.abs(rendered)))
    if peak > 0.0:
        rendered = rendered * (0.95 / peak)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    wav_int16 = np.clip(rendered.T * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(args.output, int(fs), wav_int16)
    print(f"Saved stereo output to {args.output}")

    if not args.no_plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

        # Top-down trajectory plot
        ax = axes[0]
        pts = src_traj.position_at(np.linspace(0.0, duration, 100))
        ax.plot([0, 10, 10, 0, 0], [0, 0, 6, 6, 0], "k-", lw=1.5)
        ax.plot(pts[:, 0], pts[:, 1], "C0-", lw=2.0, label="Source trajectory")
        ax.scatter(pts[0, 0], pts[0, 1], c="C2", s=50, zorder=5, label="Start")
        ax.scatter(pts[-1, 0], pts[-1, 1], c="C3", s=50, zorder=5, label="End")
        ax.scatter(
            [4.85, 5.15], [3.2, 3.2], c="C1", marker="^", s=70, label="Stereo mics"
        )
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title("Top-Down Room & Trajectory")
        ax.set_aspect("equal")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

        # Spectrogram of the moving 1 kHz tone (direct path)
        ax = axes[1]
        ax.specgram(tone_direct, NFFT=1024, Fs=fs, noverlap=768, cmap="magma")
        ax.set_ylim(850, 1150)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)")
        ax.set_title("Doppler Shift of 1 kHz Tone")

        fig.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
