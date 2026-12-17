import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

# Read all taxi time data
taxi_times = pd.read_csv("../data/cleaned_otp.csv", usecols=["taxi_in",
                                                             "long_taxi_in"])

# Create colors
colors = ["#ee352e" if flight == True else "#00933c" for flight in
            taxi_times["long_taxi_in"]]

# Set bins
max_val = int(np.ceil(taxi_times["taxi_in"].max()))
bin_edges = np.arange(0, max_val + 2, 1)

# Initialize figure
fig, ax = plt.subplots()

# Create plot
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
        if minute > 14:
            patch.set_facecolor("#ee252e")
        else:
            patch.set_facecolor("#00933c")

# Set plot axes
ax.set(title = "2025 ORD Taxi-In Times",
       xlabel = "Taxi-In Time (minutes)",
       ylabel = "Percentage of Flights",
       xlim = (0, max_val),
       xticks = range(0, max_val, 20))

# Format y-axis as percentages
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))

# Remove top and right spines
ax.spines[['top', 'right']].set_visible(False)

plt.show()