"""
AI-Based Network Traffic Anomaly Detection
Educational prototype using Fourier features + Isolation Forest.

This project uses SYNTHETIC traffic data. It does not capture live network traffic
or identify specific attacks. An anomaly means an unusual pattern, not proof of an attack.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42


def generate_traffic(n=24 * 60, seed=RANDOM_STATE):
    """Generate one-minute synthetic traffic with daily and shorter periodic patterns."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    daily = 90 + 35 * np.sin(2 * np.pi * t / (24 * 60) - 1.1)
    hourly = 12 * np.sin(2 * np.pi * t / 60)
    noise = rng.normal(0, 7, n)
    traffic = np.maximum(2, daily + hourly + noise)

    # Inject a few synthetic unusual bursts and dips for demonstration.
    labels = np.zeros(n, dtype=int)
    events = [(260, 18, 105), (710, 12, 125), (1120, 20, 95), (1330, 15, -65)]
    for start, duration, change in events:
        end = min(n, start + duration)
        traffic[start:end] += change
        labels[start:end] = 1

    traffic = np.maximum(1, traffic)
    return pd.DataFrame({
        "minute": t,
        "requests_per_minute": traffic.round(2),
        "synthetic_anomaly": labels
    })


def fourier_features(values, window=60):
    """
    For each rolling window, calculate selected FFT magnitude features.
    The FFT is the computational algorithm for the Discrete Fourier Transform.
    """
    x = np.asarray(values, dtype=float)
    rows = []
    for end in range(window, len(x) + 1):
        segment = x[end-window:end]
        segment = segment - segment.mean()
        spectrum = np.abs(np.fft.rfft(segment))
        # Ignore the zero-frequency (DC) component.
        spectrum = spectrum[1:]
        total = spectrum.sum() + 1e-9
        dominant = int(np.argmax(spectrum))
        top = np.sort(spectrum)[-3:]
        rows.append([
            segment.mean(),
            segment.std(),
            np.max(segment),
            np.sqrt(np.mean(segment ** 2)),
            dominant,
            spectrum[dominant],
            top[-1] / total,
            top[-2] / total if len(top) > 1 else 0,
            top[-3] / total if len(top) > 2 else 0,
        ])
    return np.asarray(rows)


def main():
    df = generate_traffic()
    df.to_csv(OUT / "synthetic_network_traffic.csv", index=False)

    window = 60
    features = fourier_features(df["requests_per_minute"], window)
    feature_names = [
        "mean", "std", "max_deviation", "rms",
        "dominant_frequency_bin", "dominant_magnitude",
        "largest_peak_share", "second_peak_share", "third_peak_share"
    ]
    X = pd.DataFrame(features, columns=feature_names)

    # Unsupervised anomaly detection. contamination is an assumed expected
    # proportion of unusual windows, not a learned attack probability.
    model = IsolationForest(
        n_estimators=200,
        contamination=0.025,
        random_state=RANDOM_STATE
    )
    predictions = model.fit_predict(X)
    X["prediction"] = np.where(predictions == -1, 1, 0)

    # Align each rolling-window prediction to the final minute of that window.
    result = df.copy()
    result["predicted_anomaly"] = 0
    result.loc[window-1:, "predicted_anomaly"] = X["prediction"].to_numpy()
    result.to_csv(OUT / "detection_results.csv", index=False)

    # Plot 1: traffic over time, highlighting model-flagged points.
    plt.figure(figsize=(13, 5))
    plt.plot(result["minute"], result["requests_per_minute"],
             linewidth=1, label="Traffic volume")
    flagged = result[result["predicted_anomaly"] == 1]
    plt.scatter(flagged["minute"], flagged["requests_per_minute"],
                s=18, label="Model-flagged anomaly")
    plt.xlabel("Time (minutes)")
    plt.ylabel("Requests per minute")
    plt.title("Synthetic Network Traffic and Detected Anomalies")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "traffic_anomalies.png", dpi=160)
    plt.close()

    # Plot 2: one example window's Fourier magnitude spectrum.
    sample = df["requests_per_minute"].to_numpy()[180:180+window]
    sample = sample - sample.mean()
    spectrum = np.abs(np.fft.rfft(sample))[1:]
    frequencies = np.fft.rfftfreq(window, d=1)[1:]
    plt.figure(figsize=(10, 4))
    plt.plot(frequencies, spectrum)
    plt.xlabel("Frequency (cycles per minute)")
    plt.ylabel("FFT magnitude")
    plt.title("Fourier Spectrum of a 60-Minute Traffic Window")
    plt.tight_layout()
    plt.savefig(OUT / "fourier_spectrum.png", dpi=160)
    plt.close()

    # Evaluation is only meaningful here because the synthetic generator
    # supplied ground-truth labels. Real data needs expert-labelled evaluation.
    y_true = result["synthetic_anomaly"].to_numpy()
    y_pred = result["predicted_anomaly"].to_numpy()
    print("\n=== Synthetic demonstration results ===")
    print("Confusion matrix [normal, anomaly]:")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, zero_division=0))
    print("\nSaved files:")
    print(f"- {OUT / 'synthetic_network_traffic.csv'}")
    print(f"- {OUT / 'detection_results.csv'}")
    print(f"- {OUT / 'traffic_anomalies.png'}")
    print(f"- {OUT / 'fourier_spectrum.png'}")
    print("\nReminder: flagged anomalies are unusual patterns, not confirmed attacks.")


if __name__ == "__main__":
    main()
