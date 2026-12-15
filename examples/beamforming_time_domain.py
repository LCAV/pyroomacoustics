"""
This is a longer example that applies time-domain beamforming towards a source
of interest in the presence of a strong interfering source.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

import pyroomacoustics as pra
from pyroomacoustics.transform import stft


def _paths_to_sound_source(paths, max_order):
    """Build a SoundSource containing ISM images up to ``max_order``."""
    mask = paths.orders <= max_order
    return pra.SoundSource(
        paths.source_position,
        images=paths.images[mask].T,
        damping=paths.attenuations[:, mask],
        orders=paths.orders[mask],
        generators=np.full(int(np.sum(mask)), -1, dtype=np.int32),
        walls=paths.gen_walls[mask],
    )


# Spectrogram figure properties
figsize = (15, 7)  # figure size
fft_size = 512  # fft size for analysis
fft_hop = 8  # hop between analysis frames
fft_zp = 512  # zero padding
analysis_window = pra.hann(fft_size)
t_cut = 0.83  # length in [s] to remove at end of signal (no sound)

# Simulation parameters
Fs = 8000
absorption = 0.1
max_order_sim = 2
sigma2_n = 5e-7

# Microphone array design parameters
mic1 = np.array([2.0, 1.5])  # position
M = 8  # number of microphones
d = 0.08  # distance between microphones
phi = 0.0  # angle from horizontal
max_order_design = 1  # maximum image generation used in design
shape = "Linear"  # array shape
Lg_t = 0.100  # filter size in seconds
Lg = int(np.ceil(Lg_t * Fs))  # filter size in samples
delay = 0.050  # beamformer delay in seconds

# FFT length
N = 1024

# Create a microphone array at height 1.5 m (R is (3, M) for Beamformer)
if shape == "Circular":
    R = pra.circular_2D_array(mic1, M, phi, d * M / (2 * np.pi))
else:
    R = pra.linear_2D_array(mic1, M, phi, d)
R = np.vstack((R, np.full((1, R.shape[1]), 1.5)))

# Path to samples
path = os.path.dirname(__file__)

# The first signal (of interest) is singing
rate1, signal1 = wavfile.read(os.path.join(path, "input_samples", f"singing_{Fs}.wav"))
signal1 = np.array(signal1, dtype=float)
signal1 = pra.normalize(signal1)
signal1 = pra.highpass(signal1, Fs)
delay1 = 0.0

# The second signal (interferer) is German speech
rate2, signal2 = wavfile.read(
    os.path.join(path, "input_samples", f"german_speech_{Fs}.wav")
)
signal2 = np.array(signal2, dtype=float)
signal2 = pra.normalize(signal2)
signal2 = pra.highpass(signal2, Fs)
delay2 = 1.0

# Create the 3D shoebox geometry and simulate once
room_dim = [4.0, 6.0, 3.0]
geom = pra.ShoeBoxGeometry(room_dim, materials=pra.Material(absorption))

good_source = np.array([1.0, 4.5, 1.5])  # good source
normal_interferer = np.array([2.8, 4.3, 1.5])  # interferer

result = pra.compute_rir(
    geom,
    fs=Fs,
    sources=[good_source, normal_interferer],
    mics=R.T,
    ism=pra.ISMConfig(max_order=max_order_sim),
    return_paths=True,
)
mic_signals = result.render(
    [signal1, signal2],
    delays=[delay1, delay2],
    noise=pra.WhiteNoise(rms=np.sqrt(sigma2_n)),
    seed=0,
)

# Extract direct and early-reflection SoundSource views for rake filter design
good_direct = _paths_to_sound_source(result.ism_paths[0], max_order=0)
bad_direct = _paths_to_sound_source(result.ism_paths[1], max_order=0)
good_sources = _paths_to_sound_source(result.ism_paths[0], max_order=max_order_design)
bad_sources = _paths_to_sound_source(result.ism_paths[1], max_order=max_order_design)

"""
MVDR direct path only simulation
"""
mics = pra.Beamformer(R, Fs, N=N, Lg=Lg)
mics.record(mic_signals, Fs)
mics.rake_mvdr_filters(
    good_direct,
    bad_direct,
    sigma2_n * np.eye(mics.Lg * mics.M),
    delay=delay,
)
output = mics.process()

input_mic = pra.normalize(pra.highpass(mics.signals[mics.M // 2], Fs))
wavfile.write(os.path.join(path, "output_samples", "input.wav"), Fs, input_mic)

out_DirectMVDR = pra.normalize(pra.highpass(output, Fs))
wavfile.write(
    os.path.join(path, "output_samples", "output_DirectMVDR.wav"), Fs, out_DirectMVDR
)

"""
Rake MVDR simulation
"""
mics = pra.Beamformer(R, Fs, N=N, Lg=Lg)
mics.record(mic_signals, Fs)
mics.rake_mvdr_filters(
    good_sources,
    bad_sources,
    sigma2_n * np.eye(mics.Lg * mics.M),
    delay=delay,
)
output = mics.process()

out_RakeMVDR = pra.normalize(pra.highpass(output, Fs))
wavfile.write(
    os.path.join(path, "output_samples", "output_RakeMVDR.wav"), Fs, out_RakeMVDR
)

"""
Perceptual direct path only simulation
"""
mics = pra.Beamformer(R, Fs, N=N, Lg=Lg)
mics.record(mic_signals, Fs)
mics.rake_perceptual_filters(
    good_direct,
    bad_direct,
    sigma2_n * np.eye(mics.Lg * mics.M),
    delay=delay,
)
output = mics.process()

out_DirectPerceptual = pra.normalize(pra.highpass(output, Fs))
wavfile.write(
    os.path.join(path, "output_samples", "output_DirectPerceptual.wav"),
    Fs,
    out_DirectPerceptual,
)

"""
Rake Perceptual simulation
"""
mics = pra.Beamformer(R, Fs, N=N, Lg=Lg)
mics.record(mic_signals, Fs)
mics.rake_perceptual_filters(
    good_sources,
    bad_sources,
    sigma2_n * np.eye(mics.Lg * mics.M),
    delay=delay,
)
output = mics.process()

out_RakePerceptual = pra.normalize(pra.highpass(output, Fs))
wavfile.write(
    os.path.join(path, "output_samples", "output_RakePerceptual.wav"),
    Fs,
    out_RakePerceptual,
)

"""
Plot all the spectrograms
"""
d2 = np.sum((mics.center[:, 0] - good_source) ** 2)
dSNR = pra.dB(np.mean(signal1**2) / sigma2_n / (16 * np.pi**2 * d2), power=True)
print("The direct SNR for good source is " + str(dSNR))

# Remove a bit of signal at the end
n_lim = int(np.ceil(len(input_mic) - t_cut * Fs))
input_clean = signal1[:n_lim]
input_mic = input_mic[:n_lim]
out_DirectMVDR = out_DirectMVDR[:n_lim]
out_RakeMVDR = out_RakeMVDR[:n_lim]
out_DirectPerceptual = out_DirectPerceptual[:n_lim]
out_RakePerceptual = out_RakePerceptual[:n_lim]

# Compute time-frequency planes
F0 = stft.analysis(input_clean, fft_size, fft_hop, win=analysis_window, zp_back=fft_zp)
F1 = stft.analysis(input_mic, fft_size, fft_hop, win=analysis_window, zp_back=fft_zp)
F2 = stft.analysis(
    out_DirectMVDR, fft_size, fft_hop, win=analysis_window, zp_back=fft_zp
)
F3 = stft.analysis(out_RakeMVDR, fft_size, fft_hop, win=analysis_window, zp_back=fft_zp)
F4 = stft.analysis(
    out_DirectPerceptual, fft_size, fft_hop, win=analysis_window, zp_back=fft_zp
)
F5 = stft.analysis(
    out_RakePerceptual, fft_size, fft_hop, win=analysis_window, zp_back=fft_zp
)

p_min = 7
p_max = 100
all_vals = np.concatenate(
    (
        pra.dB(F1 + pra.eps),
        pra.dB(F2 + pra.eps),
        pra.dB(F3 + pra.eps),
        pra.dB(F0 + pra.eps),
        pra.dB(F4 + pra.eps),
        pra.dB(F5 + pra.eps),
    )
).flatten()
vmin, vmax = np.percentile(all_vals, [p_min, p_max])

cmap = "afmhot"
interpolation = "none"

fig, ax = plt.subplots(figsize=figsize, nrows=2, ncols=3)


def plot_spectrogram(F, title):
    plt.imshow(
        pra.dB(F.T),
        extent=[0, 1, 0, Fs / 2],
        vmin=vmin,
        vmax=vmax,
        origin="lower",
        cmap=plt.get_cmap(cmap),
        interpolation=interpolation,
    )
    ax.set_title(title)
    ax.set_ylabel("")
    ax.set_xlabel("")
    ax.set_aspect("auto")
    ax.axis("off")


ax = plt.subplot(2, 3, 1)
plot_spectrogram(F0, "Desired Signal")

ax = plt.subplot(2, 3, 4)
plot_spectrogram(F1, "Microphone Input")

ax = plt.subplot(2, 3, 2)
plot_spectrogram(F2, "Direct MVDR")

ax = plt.subplot(2, 3, 5)
plot_spectrogram(F3, "Rake MVDR")

ax = plt.subplot(2, 3, 3)
plot_spectrogram(F4, "Direct Perceptual")

ax = plt.subplot(2, 3, 6)
plot_spectrogram(F5, "Rake Perceptual")

fig.savefig(os.path.join(path, "figures", "spectrograms.png"), dpi=150)

plt.show()
