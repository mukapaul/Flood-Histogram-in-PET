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
