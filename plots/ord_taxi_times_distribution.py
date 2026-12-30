import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from plots_utils import GRAY, RED, GREEN, apply_branding

GRAPH_CUTOFF = 90
BENCHMARK = 14

# Format plot
plt.style.use("style.mplstyle")

# Read all taxi time data
taxi_times = pd.read_csv("../data/cleaned_otp.csv", usecols=["taxi_in",
                                                             "long_taxi_in"])

# Set bins
max_val = int(np.ceil(taxi_times["taxi_in"].max()))
bin_edges = np.arange(0, max_val + 2, 1)

# Calculate percentages
pct_red = (taxi_times["long_taxi_in"] == True).mean() * 100
pct_hidden = (taxi_times["taxi_in"] > GRAPH_CUTOFF).mean() * 100

# Build plot
fig, ax = plt.subplots(num="ORD Taxi Times Distribution")

N, bins, patches = ax.hist(
    taxi_times["taxi_in"],
    bins=bin_edges,
    align="left",
    density=True,
)

# Color each bar
for patch in patches:
    if isinstance(patch, Rectangle):
        minute = round(patch.get_x() + patch.get_width() / 2)
        patch.set_facecolor(RED if minute > BENCHMARK else GREEN)

# Set plot axes
ax.set(xlabel = "Taxi-In Time (minutes)",
       ylabel = "Percentage of Arrivals",
       xlim = (0, GRAPH_CUTOFF),
       xticks = range(0, GRAPH_CUTOFF + 1, 5))

# Format y-axis as percentages
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))

# Add MCT lines and labels
ax.axvline(x=35, color=GRAY, linestyle="--", linewidth=1, zorder=0)
ax.axvline(x=40, color=GRAY, linestyle="--", linewidth=1, zorder=0)
ax.text(29, 0.035, f"AA D-D\nMCT\n(35 min)", color=GRAY, fontsize=10, va="center")
ax.text(41, 0.025, f"UA D-D\nMCT\n(40 min)", color=GRAY, fontsize=10, va="center")

# Add titles
apply_branding(
    ax,
    title=f"{pct_red:.2f}% of 2025 ORD arrivals exceeded {BENCHMARK} minutes of taxi-in time",
    subtitle=(
        f"n = {len(taxi_times):,}. 0–{GRAPH_CUTOFF} minutes shown. "
        f"{pct_hidden:.2f}% exceeded {GRAPH_CUTOFF} minutes."
    )
)

plt.show()