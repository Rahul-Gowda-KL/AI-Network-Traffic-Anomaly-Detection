# AI-Based Network Traffic Anomaly Detection

A beginner-friendly software project connecting **Fourier analysis, machine learning and cybersecurity**.

## What it does
1. Creates synthetic minute-by-minute network request counts.
2. Adds a few artificial unusual bursts/dips.
3. Applies a 60-minute rolling window and extracts FFT (Discrete Fourier Transform) features.
4. Uses an Isolation Forest model to flag unusual windows.
5. Saves CSV results and two plots.

**Important:** This is a learning prototype using synthetic data. It does not capture live traffic, detect a specific cyberattack, or prove malicious activity. An anomaly is simply a pattern that differs from what the model considers typical.

## Mathematics connection
For a sampled signal `x[n]`, the Discrete Fourier Transform is:

`X[k] = sum(x[n] * exp(-j*2*pi*k*n/N))`, for `k = 0, ..., N-1`.

The Fast Fourier Transform (FFT) is an efficient algorithm for computing the DFT. This project uses `numpy.fft.rfft` to obtain frequency magnitudes from each traffic window.

A Fourier Series represents a periodic continuous-time function using sine and cosine terms. For sampled computer traffic, the DFT/FFT is the practical discrete counterpart used here; they are related but not identical.

## Requirements
- Python 3.9 or newer
- NumPy
- Pandas
- Matplotlib
- scikit-learn

## Run
```bash
python -m pip install -r requirements.txt
python main.py
```

The script creates an `outputs/` folder containing:
- `synthetic_network_traffic.csv`
- `detection_results.csv`
- `traffic_anomalies.png`
- `fourier_spectrum.png`

## How to explain the pipeline
Traffic counts -> rolling windows -> FFT frequency features -> Isolation Forest -> anomaly flags -> visualisation.

## Suggested presentation points
- Why traffic has repeating patterns (daily/hourly usage cycles).
- What a frequency component represents.
- Why FFT is used on sampled data.
- What Isolation Forest does: isolates observations that differ from the majority.
- Why anomaly does not automatically mean attack.
- Limitations: synthetic data, assumed contamination rate, window size, and no real-world validation.
