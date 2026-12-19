# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Python implementation of the **extended adaptive Quasi-Harmonic Model (eaQHM)** speech analysis/synthesis system (Kafentzis, Rosec & Stylianou, ICASSP 2014). It decomposes a mono `.wav` speech signal into AM-FM sinusoidal components and iteratively re-adapts them until reconstruction quality (SRER) stops improving. It is a flat set of scripts, not a package: modules import each other by bare name (`from misc import ...`), so run everything from the repo root.

## Running

```bash
python main.py
```

`main.py` opens a Tk file dialog to pick a `.wav`, prompts on stdin for speaker gender (`male`/`female`/`child`/other), runs the analysis, shows matplotlib spectrogram/waveform plots (blocking `show()` calls), and writes `<name>_reconstructed.wav` next to the input. `SA19.WAV` is a sample female-speaker file. Because it needs a GUI and stdin, for non-interactive runs call the core function directly:

```bash
python -c "from functions import eaQHMAnalysisAndSynthesis as f; s, srer, det, t = f('SA19.WAV', 'female', loadingScreen=False); print(srer)"
```

There are no tests, linter, or build step.

### Dependencies

`pip install -r requirements.txt` installs `numpy`, `scipy`, `matplotlib`, and `tqdm`. NumPy is pinned `<2` because `SWIPE.py` imports `round_` and `NAN`, which NumPy 2.0 removed. `main.py` also needs `tkinter`, which is not pip-installable; on Debian/Ubuntu install the `python3-tk` system package. The local `venv/` (Python 3.12) is gitignored.

## Architecture

- **`functions.py` → `eaQHMAnalysisAndSynthesis(speechFile, gender, ...)`** is the whole pipeline; everything else supports it. Returns `(s_recon, SRER, DetComponents, endTime)`. Flow:
  1. Read wav, scale by `misc.normalize` (32768), optional elliptic high-pass (`fc`).
  2. Pitch limits from `gender` (str or `(min, max)` tuple), then f0 track via `SWIPE.swipep` (resampled to a 5 ms grid with `getLinear`). `Kmax` (number of harmonics) is derived from the minimum f0 unless `partials > 0`.
  3. `voicedUnvoicedFrames` classifies 5 ms frames as speech/voiced via energy thresholds; with `fullWaveform=False` only voiced regions are analyzed.
  4. Adaptation loop (`maxAdpt+1` iterations): adaptation 0 uses the quasi-harmonic least-squares estimator `iqhmLS_complexamps`; later adaptations use `eaqhmLS_complexamps`, which takes the previous iteration's instantaneous amplitude (`am`) and frequency (`fm`) tracks as the basis. Per-frame parameters are stored in `structs.Deterministic` objects, then interpolated to sample rate (phase via `phase_integr_interpolation`) and resynthesized.
  5. SRER (dB) is computed each adaptation; the loop stops early when SRER fails to improve, keeping the best reconstruction.
- **`misc.py`** holds MATLAB-port helpers (`end`, `arrayByIndex`, `mytranspose`, `singlelize`, `medfilt`, `ellipFilter`). The code was ported from MATLAB and relies heavily on column vectors (`transpose1dArray` makes `(n,1)` arrays), so be careful with shapes when editing.
- **`SWIPE.py`** is a third-party SWIPE' pitch estimator port (Disha Garg), lightly adapted.
- **`structs.py`** has plain data classes `Deterministic` (per-frame `a0`, `ak`, `frange`, `pk`) and `Frame`.

## Notes

- The `gender` docstring in `functions.py` lists the wrong range for `female`; the code uses 160–300 Hz (male 70–180, child 300–600, other 70–500).
- README images live in `docs/img/`. The README's "Prerequisites & Requirements" section repeats the dependency notes above (NumPy <2, `python3-tk`); keep it in sync when `requirements.txt` changes.
