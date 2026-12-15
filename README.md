
## Workflow

### 1. Estimate Energy (`e`) and Time-Gap (`dt`) Thresholds

Run the threshold-estimation script first to inspect the distribution of hit energies (`energy` > 0) and consecutive hit time differences (`dt = np.diff(t)`) for Head A (`x == 75`) on the `8x8` grid (`xi`, `yi` in `1..8`). Use the printed percentiles and fractions to pick appropriate values for `e_min` and `dt_max` before generating the flood map.

Save the snippet below as `estimate_thresholds.py`:

```python
import os
import numpy as np
import uproot

root_file = os.path.expanduser(
    "~/Documents/Flood Analysis/plots/So22NaVertical+1000Hit09_single.root"
)
tree = uproot.open(root_file)["data"]

energies = []
dts = []

for batch in tree.iterate(["time", "xi", "yi", "x", "y", "energy"], step_size=2_000_000, library="np"):
    mask = (
        (batch["x"] == 75) &
        np.isfinite(batch["time"]) & np.isfinite(batch["xi"]) &
        np.isfinite(batch["yi"]) & np.isfinite(batch["energy"]) &
        (batch["xi"] >= 1) & (batch["xi"] <= 8) &
        (batch["yi"] >= 1) & (batch["yi"] <= 8) &
        (batch["energy"] > 0)
    )
    e = batch["energy"][mask]
    t = np.sort(batch["time"][mask].astype(np.int64), kind="mergesort")
    if len(e) > 0:
        energies.append(e)
    if len(t) > 1:
        dts.append(np.diff(t))

e_all = np.concatenate(energies)
dt_all = np.concatenate(dts)

print("Energy percentiles [1, 5, 10, 25, 50, 75, 90]:", np.percentile(e_all, [1, 5, 10, 25, 50, 75, 90]))
print("Fraction with energy > 10.0:", np.mean(e_all > 10.0))
print("dt percentiles [1, 5, 10, 25, 50, 75, 90, 99]:", np.percentile(dt_all, [1, 5, 10, 25, 50, 75, 90, 99]))
print("Fraction with dt <= 500:", np.mean(dt_all <= 500))



# Single-Ended Power-Weighted COG Flood Map Generator

Generates a 2D Center-of-Gravity (COG) flood map for an 8×8 (64-channel) detector grid from ROOT simulation or detector data using time clustering and power-weighted hit coordinates.

## Overview

The script reads hit-level data (`time`, `xi`, `yi`, `x`, `y`, `energy`) in chunks via `uproot` for a selected detector head filter (currently configured for **Head A** at `x = 75`), groups time-ordered hits within a coincidence window (`dt_max`), computes the power-weighted centroid `(COG_x, COG_y)` per cluster, and renders a smoothed `hot` colormap flood map to PNG.

### Processing Pipeline

1. **Streaming & Filtering (`compute_single_ended_cog`)**: Iterates over the `data` tree in batches of `2,000,000` events, applies head position (`head_filter_fn`), coordinate range (`1..8`), minimum energy (`e_min`), and optional active grid coordinate filters.
2. **Time Clustering**: Sorts valid hits chronologically (`mergesort`) and assigns cluster IDs whenever consecutive hit timestamps differ by more than `dt_max`.
3. **Power-Weighted COG**: Computes weights $w_i = E_i^n$ (`n_power`) and calculates cluster centroids:
   $$\text{COG}_x = \frac{\sum w_i \, x_{i,\text{grid}}}{\sum w_i}, \qquad \text{COG}_y = \frac{\sum w_i \, y_{i,\text{grid}}}{\sum w_i}$$
4. **Flood Map Rendering (`plot_cog_flood`)**: Bins `(COG_x, COG_y)` onto a `256 × 256` grid over `[0.5, 8.5]`, applies Gaussian smoothing (`spot_sigma`), suppresses background below `bg_cutoff_frac` of the peak, clips intensity at the 99.5th percentile of non-zero bins, and saves a `300 DPI` PNG.

## Requirements

- Python 3.9+
- `numpy`
- `matplotlib`
- `scipy`
- `uproot`

Install dependencies with:

```bash
pip install numpy matplotlib scipy uproot
