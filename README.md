# Pulse-Doppler Radar Signal Processing and Multi-Target Tracking

**English** | [Türkçe](README.tr.md)

A simulated short-range air-defense search radar, from raw echo to confirmed target tracks:
LFM pulse → matched filter → MTI → range-Doppler map → CFAR → monopulse → EKF/IMM with GNN/JPDA.

Every stage is written from scratch in **C++17 with Eigen**, including the FFT. Plots are made in Python.

> **Status:** all results come from simulation. An input path for TI mmWave recordings exists and passes a round-trip test on a synthetic recording, but it has not been run on
> real radar data.

## Results

### Tracking

60-second scenario with 7 targets, averaged over 10 Monte Carlo runs. It includes a fighter turning at about 3.4 g, two crossing targets and a small UAV (0.05 m²):

| Tracker | OSPA [m] | Position RMSE [m] | Velocity RMSE [m/s] | Coverage | False tracks per scan | Identity switches |
|---|---|---|---|---|---|---|
| EKF + GNN | 56.4 | 12.4 | 8.85 | 0.897 | 0.12 | 5.1 |
| EKF + JPDA | 54.6 | 12.5 | 9.13 | 0.902 | 0.12 | 5.2 |
| IMM + GNN | 46.3 | 13.3 | **4.39** | 0.921 | 0.18 | 1.0 |
| IMM + JPDA | **45.8** | 13.2 | 4.92 | **0.922** | 0.18 | **0.8** |

- IMM cuts identity switches from about 5 to about 1. Its position RMSE looks slightly worse because the EKF loses the maneuvering target, so its hardest moments never enter its average.
- JPDA and GNN are close here, since the Doppler measurement already separates the crossing targets.

| | |
|---|---|
| ![Tracks on a PPI display](outputs/figures/ppi_tracks.png) | ![Range-Doppler map with CFAR threshold](outputs/figures/range_doppler_cfar.png) |
| Tracks: EKF+GNN loses the turning target, IMM+JPDA keeps one track. | Range-Doppler map before and after MTI, with the CFAR threshold. |

### Checks against theory

| Check | Result | Theory |
|---|---|---|
| Matched-filter gain (rectangular) | 23.01 dB | 23.01 dB |
| PSLR, rectangular / Taylor | −13.36 / −33.9 dB | −13.26 / ≈ −35 dB |
| Observed Pfa: CA (range), OS, CA (2D) | 1.00e-3, 1.02e-3, 0.97e-3 | 1e-3 |
| EKF consistency (NEES) | 3.8–4.1 | 4 |

For a single target, end-to-end RMS error is 0.59 m in range, 0.10 m/s in velocity and 0.018° in azimuth.

### Two problems worth reading about

The first version gave about 80 false detections per scan, where about 1 was expected:

1. A 2D CFAR window took clean Doppler rows as reference next to a narrow clutter ridge, so the threshold was too low there. Fixed with a 1D window along range and a zero-Doppler notch.
2. The AR(1) clutter model has a Lorentzian spectrum, which leaks strong clutter into every Doppler cell. Replaced by a Gaussian-spectrum model.

This brought it down to 5.4 per scan. Most of the rest comes from rain edges and sidelobes of strong targets.

### Real-time budget

Processing all 12 beams continuously needs 62.8 GFLOP/s, and this CPU version reaches 7.8, so it is **not** real time for continuous streaming (51 ms per 6.4 ms interval).
With one interval per 1-second scan the load is 5%. The benchmark ran on a throttled CPU, so absolute times are probably pessimistic.

## Radar model

S-band (3 GHz), 8 MHz LFM, 10 kHz PRF, 64 pulses per interval, 12 simultaneous receive beams covering ±30°. Swerling-1 targets, ground clutter and rain.

## Build and run

Needs a C++17 compiler, CMake 3.16+, Eigen 3.3+ and Python 3.10+ with NumPy and Matplotlib. OpenMP is optional. Tested on Windows with MSYS2 UCRT64 (g++ 14.2).

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++
cmake --build build
build/radar_tests
build/radar_sim --frames 60 --out outputs/run
build/radar_sim --frames 60 --mc 10 --out outputs/mc
py -3 python/visualize.py
```

If you link your own code to the library, build it with `-DRADAR_NATIVE=OFF` or the same `-march=native` flag; mixing them breaks Eigen alignment.

## Limitations

- 2D geometry, with no target height.
- No eclipsing, ambiguity resolution or second-time-around echoes. All targets stay inside the unambiguous limits.
- Targets flying tangentially (radial speed below about 12 m/s) fall into the MTI notch and disappear. This is the main reason detection probability is 0.87.

The [Turkish README](README.tr.md) has the full derivations, scenario and performance analysis.

## License

Code is released under the [MIT license](LICENSE). Third-party datasets and libraries keep their own licenses.
