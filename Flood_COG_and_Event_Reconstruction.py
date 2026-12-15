import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from scipy.ndimage import gaussian_filter
import uproot

# ============================================================
# 1. ROOT FILE & OUTPUT SETUP
# ============================================================

root_file = os.path.expanduser(
    "~/Documents/Flood Analysis/plots/So22NaVertical+1000Hit09_single.root"
)

tree_name = "data"

output_folder = os.path.join(
    os.path.dirname(root_file),
    "Flood_COG_Single"
)

os.makedirs(output_folder, exist_ok=True)

dt_max = 500
e_min = 10.0
n_power = 1.0

bins_n = 256
spot_sigma = 1.5
bg_cutoff_frac = 0.10

# Full 8x8 (64) SiPM/crystal grid coordinates (1..8)
sipm_coords = {
    (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8),
    (2, 1), (2, 2), (2, 3), (2, 4), (2, 5), (2, 6), (2, 7), (2, 8),
    (3, 1), (3, 2), (3, 3), (3, 4), (3, 5), (3, 6), (3, 7), (3, 8),
    (4, 1), (4, 2), (4, 3), (4, 4), (4, 5), (4, 6), (4, 7), (4, 8),
    (5, 1), (5, 2), (5, 3), (5, 4), (5, 5), (5, 6), (5, 7), (5, 8),
    (6, 1), (6, 2), (6, 3), (6, 4), (6, 5), (6, 6), (6, 7), (6, 8),
    (7, 1), (7, 2), (7, 3), (7, 4), (7, 5), (7, 6), (7, 7), (7, 8),
    (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 6), (8, 7), (8, 8),
}


# ============================================================
# 2. COMPUTE SINGLE-ENDED POWER-WEIGHTED COG
# ============================================================

def compute_single_ended_cog(
    root_path,
    tree_name,
    head_filter_fn,
    dt_thresh=500,
    e_thresh=10.0,
    n_pow=1.0,
    active_coords=None
):

    tree = uproot.open(root_path)[tree_name]

    cog_x_parts = []
    cog_y_parts = []

    for batch in tree.iterate(
        ["time", "xi", "yi", "x", "y", "energy"],
        step_size=2_000_000,
        library="np"
    ):

        t = batch["time"]
        xi = batch["xi"]
        yi = batch["yi"]
        x = batch["x"]
        y = batch["y"]
        s = batch["energy"]

        mask = (
            head_filter_fn(x, y) &
            np.isfinite(t) &
            np.isfinite(xi) &
            np.isfinite(yi) &
            np.isfinite(s) &
            (xi >= 1) & (xi <= 8) &
            (yi >= 1) & (yi <= 8) &
            (s > e_thresh)
        )

        if active_coords is not None:

            xi_i = np.rint(xi).astype(np.int64)
            yi_i = np.rint(yi).astype(np.int64)

            coord_mask = np.zeros_like(mask, dtype=bool)

            for cx_i, cy_i in active_coords:
                coord_mask |= (
                    (xi_i == cx_i) &
                    (yi_i == cy_i)
                )

            mask &= coord_mask

        t = t[mask].astype(np.int64)
        xi = xi[mask].astype(np.float64)
        yi = yi[mask].astype(np.float64)
        s = s[mask].astype(np.float64)

        if len(t) == 0:
            continue

        # Sort hits according to time
        order = np.argsort(t, kind="mergesort")

        t = t[order]
        xi = xi[order]
        yi = yi[order]
        s = s[order]

        # Identify clusters
        new_cluster = np.empty(len(t), dtype=bool)

        new_cluster[0] = True

        new_cluster[1:] = (
            (t[1:] - t[:-1]) > dt_thresh
        )

        cluster_ids = np.cumsum(new_cluster) - 1

        n_clusters = cluster_ids[-1] + 1

        # Power-weighted COG
        w = np.power(s, n_pow)

        sum_w = np.bincount(
            cluster_ids,
            weights=w,
            minlength=n_clusters
        )

        sum_wx = np.bincount(
            cluster_ids,
            weights=w * xi,
            minlength=n_clusters
        )

        sum_wy = np.bincount(
            cluster_ids,
            weights=w * yi,
            minlength=n_clusters
        )

        valid = sum_w > 0

        cog_x_parts.append(
            sum_wx[valid] / sum_w[valid]
        )

        cog_y_parts.append(
            sum_wy[valid] / sum_w[valid]
        )

    if not cog_x_parts:
        return np.array([]), np.array([])

    return (
        np.concatenate(cog_x_parts),
        np.concatenate(cog_y_parts)
    )


# ============================================================
# 3. GENERATE ONE COG FLOOD MAP
# ============================================================

def plot_cog_flood(
    cx,
    cy,
    png_path,
    bins_n=256,
    sigma=1.4,
    bg_frac=0.10,
    cbar_label="Smoothed Counts"
):

    edges = np.linspace(
        0.5, 8.5, bins_n + 1
    )

    H, _, _ = np.histogram2d(
        cx,
        cy,
        bins=[edges, edges]
    )

    counts = H.T.astype(np.float64)

    # Gaussian smoothing
    if sigma > 0:

        counts = gaussian_filter(
            counts,
            sigma=sigma
        )

    # Background suppression
    if counts.max() > 0:

        threshold = counts.max() * bg_frac

        counts[counts < threshold] = 0.0

    # Normalize intensity
    norm_vals = np.zeros_like(counts)

    nonzero = counts > 0
    vmax = 1.0

    if np.any(nonzero):

        vmax = max(
            float(np.percentile(counts[nonzero], 99.5)),
            1e-9
        )

        norm_vals[nonzero] = np.clip(
            counts[nonzero] / vmax,
            0.0,
            1.0
        )

    # HOT colormap
    cmap = plt.get_cmap("inferno")
    rgba = cmap(norm_vals)

    # Black background
    rgba[~nonzero] = [
        0.0, 0.0, 0.0, 1.0
    ]

    fig, ax = plt.subplots(
        figsize=(2.5, 2.0)
    )

    # White outer edge/figure face; black plot background
    fig.patch.set_facecolor("white")
    fig.patch.set_edgecolor("white")
    ax.set_facecolor("black")

    ax.imshow(
        rgba,
        origin="lower",
        extent=[0.5, 8.5, 0.5, 8.5],
        interpolation="bilinear",
        aspect="equal"
    )

    ax.axis("off")

    sm = ScalarMappable(
        norm=Normalize(vmin=0.0, vmax=vmax),
        cmap=cmap
    )
    sm.set_array([])

    cbar = fig.colorbar(
        sm,
        ax=ax,
        fraction=0.046,
        pad=0.04
    )
    cbar.set_label(cbar_label, fontsize=7)
    cbar.ax.tick_params(labelsize=6)

    plt.subplots_adjust(
        left=0.04,
        right=0.92,
        bottom=0.04,
        top=0.96
    )

    plt.savefig(
        png_path,
        format="png",
        dpi=300,
        facecolor="white",
        edgecolor="white",
        bbox_inches="tight",
        pad_inches=0.04
    )

    plt.show()

    plt.close(fig)


# ============================================================
# 4. COMPUTE & PLOT HEAD A (x=75)
# ============================================================

head_label = "Head A (x=75)"
head_filter = lambda x, y: x == 75

print("\nProcessing:", head_label)

cx, cy = compute_single_ended_cog(
    root_file,
    tree_name,
    head_filter,
    dt_thresh=dt_max,
    e_thresh=e_min,
    n_pow=n_power,
    active_coords=sipm_coords
)

if len(cx) == 0:
    raise RuntimeError(f"No valid COG clusters found in {head_label}.")

print(
    f"{head_label}: "
    f"{len(cx):,} COG clusters | "
    f"Mean COG: ({np.mean(cx):.4f}, {np.mean(cy):.4f})"
)

output_path = os.path.join(
    output_folder,
    f"Head_A_x75_COG_Flood_n{n_power}.png"
)

plot_cog_flood(
    cx,
    cy,
    output_path,
    bins_n=bins_n,
    sigma=spot_sigma,
    bg_frac=bg_cutoff_frac,
    cbar_label="Counts"
)


# ============================================================
# 5. FINAL OUTPUT
# ============================================================

print("\n==========================================")
print("HEAD A COG FLOOD MAPPING COMPLETED")
print("==========================================")

print("Saved flood map:")
print(output_path)

print("\nOutput directory:")
print(output_folder)
