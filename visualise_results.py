# visualise_results.py
#
# Reads the rescored evaluation results and generates figures for the thesis.
# Output images are saved in the data/ folder as PNG files.

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------------------------------------------------
# 1. Load data
# ----------------------------------------------------------------------
# If you used a different filename, change it here:
CSV_PATH = "data/results_text_scored.csv"

df = pd.read_csv(CSV_PATH)

# Keep only the main numeric metrics
metrics = ["accuracy", "bleu", "rouge_l", "latency"]

print("Loaded", len(df), "rows from", CSV_PATH)
print(df[metrics].describe(), "\n")

# Make sure seaborn uses a clean style
sns.set(style="whitegrid")


# ----------------------------------------------------------------------
# 2. Bar chart: mean ± std for all metrics
# ----------------------------------------------------------------------
summary = df[metrics].agg(["mean", "std"]).T  # rows = metrics

ax = summary["mean"].plot(
    kind="bar",
    yerr=summary["std"],
    capsize=4,
    rot=45
)
ax.set_title("Mean Evaluation Metrics with Standard Deviation")
ax.set_ylabel("Score / Seconds")
plt.tight_layout()
plt.savefig("data/metrics_bar_chart.png", dpi=300)
plt.close()
print("Saved data/metrics_bar_chart.png")


# ----------------------------------------------------------------------
# 3. Boxplot: distribution of each metric
# ----------------------------------------------------------------------
plt.figure()
sns.boxplot(data=df[metrics])
plt.title("Distribution of Evaluation Metrics")
plt.ylabel("Value")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("data/metrics_boxplot.png", dpi=300)
plt.close()
print("Saved data/metrics_boxplot.png")


# ----------------------------------------------------------------------
# 4. Histogram of latency (to show spread clearly)
# ----------------------------------------------------------------------
plt.figure()
plt.hist(df["latency"], bins=15)
plt.title("Latency Distribution")
plt.xlabel("Latency (seconds)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("data/latency_histogram.png", dpi=300)
plt.close()
print("Saved data/latency_histogram.png")


# ----------------------------------------------------------------------
# 5. Correlation heatmap between metrics
# ----------------------------------------------------------------------
corr = df[metrics].corr()

plt.figure()
sns.heatmap(corr, annot=True, fmt=".2f")
plt.title("Correlation Between Evaluation Metrics")
plt.tight_layout()
plt.savefig("data/metrics_correlation_heatmap.png", dpi=300)
plt.close()
print("Saved data/metrics_correlation_heatmap.png")

print("\n✅ Visualisation complete.")
print("Figures generated in the data/ folder:")
print(" - metrics_bar_chart.png")
print(" - metrics_boxplot.png")
print(" - latency_histogram.png")
print(" - metrics_correlation_heatmap.png")
