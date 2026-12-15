"""
Randomized image method example
===============================

In this example, we show the benefits of using the randomized image method to
remove sweeping echoes in RIRs simulated with ISM.
"""

import matplotlib.pyplot as plt
import numpy as np

import pyroomacoustics as pra
from pyroomacoustics import metrics as met
from pyroomacoustics.transform import stft

# Create an example with sweeping echoes
room_size = [4.0, 4.0, 4.0]
source_loc = [1.0, 2.0, 2.0]
center_x, center_y, center_z = [s / 2.0 for s in room_size]

# Number of mics (row-major (M, 3))
M = 15
mic_loc = np.zeros((M, 3), dtype=float)
grid_spacing = 0.25

count = 0
n_mic_each_axis = int((M / 3 - 1) / 2)
for n in range(-n_mic_each_axis, n_mic_each_axis + 1):
    mic_loc[count] = [center_x + n * grid_spacing, center_y, center_z]
    mic_loc[count + 1] = [center_x, center_y + n * grid_spacing, center_z]
    mic_loc[count + 2] = [center_x, center_y, center_z + n * grid_spacing]
    count += 3

fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")
ax.scatter(source_loc[0], source_loc[1], source_loc[2], marker="+", c="k", s=40)
ax.scatter(mic_loc[:, 0], mic_loc[:, 1], mic_loc[:, 2])
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.set_title("Speaker and mic array configuration")
ax.set_xlim([0, 4])
ax.set_ylim([0, 4])

fs = 44100
geom = pra.ShoeBoxGeometry(room_size, materials=pra.Material(0.1))

fft_size = 512  # fft size for analysis
fft_hop = 128  # hop between analysis frames
fft_zp = 512  # zero padding
analysis_window = pra.hann(fft_size)


def evaluate_and_plot(result, title_suffix):
    for n in range(M):
        rir = result.rirs[n, 0, : result.lengths[n, 0]]
        if n == 0:
            S = stft.analysis(
                rir, fft_size, fft_hop, win=analysis_window, zp_back=fft_zp
            )
            _, (ax1, ax2) = plt.subplots(2, 1)
            ax1.imshow(
                pra.dB(S.T),
                extent=[0, len(rir), 0, fs / 2],
                vmin=-100,
                vmax=0,
                origin="lower",
                cmap="jet",
            )
            ax1.set_title(f"RIR for Mic location {n} {title_suffix}")
            ax1.set_ylabel("Frequency")
            ax1.set_aspect("auto")

            ax2.plot(rir)
            ax2.set_xlabel("Num samples")
            ax2.set_ylabel("Amplitude")

        # Measure of spectral flatness of sweeping echoes (higher is better)
        ssf = met.sweeping_echo_measure(rir, fs)
        print(ssf)


# Normal ISM with sweeping echoes
res_ism = pra.compute_rir(
    geom,
    fs=fs,
    sources=source_loc,
    mics=mic_loc,
    ism=pra.ISMConfig(max_order=50),
)
print("Sweeping echo measure for ISM is:")
evaluate_and_plot(res_ism, "without random ISM")

# Randomized ISM should reduce sweeping echoes (5 cm maximum displacement)
res_rand = pra.compute_rir(
    geom,
    fs=fs,
    sources=source_loc,
    mics=mic_loc,
    ism=pra.ISMConfig(max_order=50, use_rand_ism=True, max_rand_disp=0.05),
    seed=0,
)
print("Sweeping echo measure for randomized ISM is:")
evaluate_and_plot(res_rand, "with random ISM")

plt.show()
