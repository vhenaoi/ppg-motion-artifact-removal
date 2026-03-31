# PPG Motion Artifact Removal

A desktop GUI application for removing motion artifacts from continuous photoplethysmographic (cPPG) signals. Implements the two-stage algorithm described in Peng et al. (2014), combining **Constrained Independent Component Analysis (cICA)** with **LMS Adaptive Filtering**.

> Peng, B., Zhang, Z., Wang, Y., & Feng, Z. (2014). *Motion artifact removal from photoplethysmographic signals by combining temporally constrained independent component analysis and adaptive filter.* Physiological Measurement, 35(12), 2319.

---

## Overview

PPG signals are highly susceptible to motion artifacts (MA) that compromise signal quality and clinical interpretation. This application addresses this challenge through a two-stage pipeline:

1. **Constrained ICA (cICA)** — Separates the clean PPG component from motion artifacts using temporal constraints and a periodic rectangular reference signal. The observed dual-channel signal is modelled as a linear mixture **X = AS**, where **A** is the unknown mixing matrix and **S** contains the independent sources (clean PPG + motion artifacts).

2. **LMS Adaptive Filter** — Applies Least Mean Squares adaptive filtering to recover the clean PPG signal from the cICA output.

---

## Processing Pipeline

```
Raw cPPG (.txt)
      │
      ▼
Signal Inversion & Preprocessing
  - Optional polarity inversion
  - Low-pass FIR filter (passband: 4 Hz, stop: 8 Hz, taps: 401)
  - DC removal via IIR high-pass: H(z) = (1 - z⁻¹) / (1 - 0.992·z⁻¹)
      │
      ▼
Signal Segmentation
  - 12-hour recording → 1-minute segments
  - Sampling frequency: 200 Hz → 12,000 samples/segment
      │
      ▼
Reference Signal Generation
  - Period estimation via autocorrelation on a preprocessed channel
  - Peak detection using adaptive thresholds
  - Periodic rectangular pulse train (pulse width fraction: 0.25)
      │
      ▼
Constrained ICA (cICA)
  - Inputs: distal channel, proximal channel, reference pulse train
  - Separates clean PPG from motion artifact components
      │
      ▼
LMS Adaptive Filter
  - Recovers clean PPG from cICA output
      │
      ▼
Filtered Signal (export as .csv)
```

---

## Project Structure

```
Task/
├── README.md
├── src/
│   ├── ppg_gui.py          # Main GUI application (Tkinter)
│   ├── utils.py            # Signal processing functions (cICA, LMS, filtering)
│   └── requirements.txt    # Python dependencies
└── data/
    └── test signals.txt    # Example dual-channel cPPG test data
```

---

## Requirements

- Python 3.7+
- 4 GB RAM minimum (8 GB recommended for full 12-hour recordings)
- Multi-core processor (parallel processing supported)

Install dependencies:

```bash
pip install -r src/requirements.txt
```

Dependencies: `numpy`, `scipy`, `pandas`, `matplotlib`

---

## Usage

```bash
python src/ppg_gui.py
```

The GUI has three tabs:

### Preprocessing Tab
- **Upload Signal File**: load a `.txt` file with two space-separated columns (distal and proximal PPG channels at 200 Hz)
- Configure processing parameters (see table below)
- Click **Run Processing** to execute the full pipeline
- Click **Export Filtered Signal** to save results as `.csv`

### Visualization Tab
- Real-time interactive plots of raw and processed signals
- Compare distal, proximal, reference, cICA output, and LMS-filtered signals segment by segment

### Validation Tab
- Monte Carlo simulation framework for performance evaluation
- Computes **Relative Root Mean Square Error (RRMSE)** against synthetic ground truth
- Statistical comparison across algorithm stages

---

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| Sampling Frequency (Hz) | 200 | As specified in data acquisition |
| Segment Duration (sec) | 60 | 1-minute segments |
| Number of Segments | 40 | Segments to process from recording start |
| PPG Passband (Hz) | 4.0 | Low-pass filter cutoff |
| Filter Stop Frequency (Hz) | 8.0 | 20 dB attenuation above this frequency |
| FIR Filter Taps | 401 | Filter order |
| Pulse Width Fraction | 0.25 | Duty cycle of reference rectangular pulses |
| Use Zero-Phase Filtering | True | Uses `filtfilt()` — symmetric, no phase distortion |
| Segment Mode | True | Recommended for 12-hour recordings |
| Max Worker Processes | CPU count | Parallel processing workers |

---

## Input Data Format

Plain text file (`.txt`) with **two space-separated columns**:

```
distal_0    proximal_0
distal_1    proximal_1
...
```

- Sampling rate: **200 Hz**
- Expected length: ~8,640,000 samples for 12-hour recordings

---

## Validation

Algorithm performance is evaluated using a Monte Carlo simulation framework:

- Synthetic motion artifacts are added to clean PPG signals at configurable SNR levels
- RRMSE is computed at each pipeline stage (preprocessing → cICA → LMS)
- Statistical bounds are calculated across simulation runs for robust comparison

---

## Author

**Verónica Henao Isaza**
