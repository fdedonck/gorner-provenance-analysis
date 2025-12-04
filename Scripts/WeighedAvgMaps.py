#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 16 17:38:02 2025

@author: fiendedoncker
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 16 13:13:03 2025
Updated: deterministic, robust weighting + plotting
@author: fiendedoncker (updated)
"""

import os
import re
from glob import glob
from datetime import datetime

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib.colors as colors
import seaborn as sns

import geopandas as gpd
import rasterio

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KernelDensity

from sklearn.cluster import KMeans
from scipy.stats import gaussian_kde

# ----------------------------
# User paths (edit if needed)
# ----------------------------
INPUT_FOLDER = '.INPUT/Map_Data' 
hillshade_path = f'{INPUT_FOLDER}/hillshade_clipped.tif'
glacier_shp_path = f'{INPUT_FOLDER}/Gornergletscher_2018.shp'

INPUT_FOLDER = './INPUT/Other_data'
INPUT_PATH = './INPUT/Inversion_results'
output_folder = os.path.join('./', 'Median_pattern_variations')
os.makedirs(output_folder, exist_ok=True)

years = [2018, 2019, 2020]

# ----------------------------
# Helpers
# ----------------------------
def weighted_median_1d(values, weights):
    """Robust weighted median for 1D arrays. Returns np.nan if no valid data."""
    finite = np.isfinite(values) & (weights > 0)
    if not np.any(finite):
        return np.nan
    v = values[finite]
    w = weights[finite]
    order = np.argsort(v)
    v_s = v[order]
    w_s = w[order]
    c = np.cumsum(w_s)
    cutoff = w_s.sum() / 2.0
    idx = np.searchsorted(c, cutoff)
    # ensure idx is within bounds
    idx = min(max(idx, 0), len(v_s) - 1)
    return v_s[idx]

def save_geotiff(array, transform, crs, out_path, nodata=np.nan):
    height, width = array.shape  # rows, cols
    with rasterio.open(
        out_path, 'w',
        driver='GTiff',
        height=height, width=width,
        count=1,
        dtype=array.dtype,
        crs=crs,
        transform=transform,
        nodata=nodata
    ) as dst:
        dst.write(array, 1)

def kde_median_1d(values):
    kde = gaussian_kde(values)
    x_grid = np.linspace(values.min(), values.max(), 500)
    pdf = kde(x_grid)
    cdf = np.cumsum(pdf)
    cdf /= cdf[-1]
    return np.interp(0.5, cdf, x_grid)


# ----------------------------
# 1) Read rasters (deterministic order)
# ----------------------------
tif_files_e = sorted([f for f in glob(os.path.join(INPUT_PATH, '*.tif')) if os.path.basename(f).startswith("e_dot")])
tif_files_r = sorted([f for f in glob(os.path.join(INPUT_PATH, '*.tif')) if os.path.basename(f).startswith("ratio")])

if len(tif_files_e) != len(tif_files_r):
    raise RuntimeError(f"Mismatch between e_dot ({len(tif_files_e)}) and ratio ({len(tif_files_r)}) files.")

erosion_list = []
ratio_list = []
dates = []
ny = nx = None

for i, (fe, fr) in enumerate(zip(tif_files_e, tif_files_r)):
    # read erosion
    with rasterio.open(fe) as s:
        d_e = s.read(1)
        if i == 0:
            ny, nx = d_e.shape
            transform = s.transform
            crs = s.crs
            domain_mask = ~np.isnan(d_e)  # True where data exists
        if d_e.size == ny * nx:
            erosion_list.append(d_e.flatten())

    # read ratio
    with rasterio.open(fr) as s:
        d_r = s.read(1)
        if d_r.size == ny * nx:
            ratio_list.append(d_r.flatten())

    # parse date from filename
    m = re.search(r'e_dot_(\d{8}_\d{4})\.tif$', os.path.basename(fe))
    if not m:
        raise RuntimeError(f"Could not parse date from filename: {fe}")
    if d_e.size == ny * nx:
        dates.append(datetime.strptime(m.group(1), "%Y%m%d_%H%M"))

# Convert stacks to arrays
erosion_stack = np.array(erosion_list)   # (n_maps, n_pixels)
ratio_stack = np.array(ratio_list)       # (n_maps, n_pixels)
dates = pd.to_datetime(dates)
extent = [transform.c, transform.c + transform.a * nx, transform.f + transform.e * ny, transform.f]

print(f"Loaded {erosion_stack.shape[0]} maps, each with {erosion_stack.shape[1]} pixels.")
print(f"Domain mask has {domain_mask.sum()} valid pixels and {np.size(domain_mask) - domain_mask.sum()} NaN pixels.")

# ----------------------------
# 2) Build sample dataframe from raster-derived dates (these are the 'true' datetimes for maps)
# ----------------------------
sample_dates_from_rasters = pd.DataFrame({"date": dates})

# ----------------------------
# 3) Gather full-season T,P,Qw and sample feature vectors
# ----------------------------
all_data_list = []   # per-year full time series
samples_list = []    # per-year records for the raster dates

for year in years:
    # load hydrometeorological data for the year
    discharge = pd.read_csv(f"{INPUT_FOLDER}/{year}_discharge.csv", 
                            parse_dates=["date"],date_format="%d.%m.%Y %H:%M").set_index("date")
    temperature = pd.read_csv(f"{INPUT_FOLDER}/{year}_temperature.csv", parse_dates=["date"],
                              date_format="%d.%m.%Y").set_index("date")
    precip = pd.read_csv(f"{INPUT_FOLDER}/{year}_precipitation.csv", parse_dates=["date"],
                         date_format="%d.%m.%Y").set_index("date")

    # Shift T and P to noon for clarity
    temperature.index = temperature.index + pd.Timedelta(hours=12)
    precip.index = precip.index + pd.Timedelta(hours=12)
    
    # Broadcast daily T and P to 15-min resolution (align with discharge)
    temperature = temperature.reindex(discharge.index, method="ffill")
    precip = precip.reindex(discharge.index, method="ffill")
    
    # Merge into one dataframe
    # Merge into one dataframe
    df_full = discharge[["value"]].rename(columns={"value": "Qw"}).join(
        temperature.rename(columns={"mean": "T", "max": "Tmax", "min": "Tmin"}), how="left"
    ).join(
        precip.rename(columns={"value": "P"}), how="left"
    )
    
    df_full["year"] = year
    df_full = df_full.reset_index().rename(columns={"index": "date"})

    all_data_list.append(df_full)

    # select raster-derived sample datetimes that belong to this year
    sample_dates_this_year = sample_dates_from_rasters[sample_dates_from_rasters["date"].dt.year == year].copy()
    # for each raster-derived date, find nearest T,P,Qw in the full series and collect
    recs = []
    for t in sample_dates_this_year["date"]:
        # discharge (15min) - nearest
        idx_dis = discharge.index.get_indexer([t], method="nearest")[0]
        Qw = discharge.iloc[idx_dis]["value"]
        # temp (daily centred at noon) - nearest
        idx_T = temperature.index.get_indexer([t], method="nearest")[0]
        T = temperature.iloc[idx_T]["mean"]
        Tmax = temperature.iloc[idx_T]["max"]
        Tmin = temperature.iloc[idx_T]["min"]
        # precip (daily centred) - nearest
        idx_P = precip.index.get_indexer([t], method="nearest")[0]
        P = precip.iloc[idx_P]["value"]
        recs.append({"date": t, "Qw": Qw, "T": T, "Tmax": Tmax, "Tmin": Tmin, "P": P, "year": year})
    if recs:
        samples_list.append(pd.DataFrame(recs))

# combine across years
df_all = pd.concat(all_data_list).dropna().reset_index(drop=True)
if samples_list:
    df_samples = pd.concat(samples_list).dropna().reset_index(drop=True)
else:
    df_samples = pd.DataFrame(columns=["date", "Qw", "T", "Tmax", "Tmin", "P", "year"])

# ----------------------------
# Add 3-day Tmin/Tmax around each sample date
# ----------------------------
# Reload the daily temperature series per year (before you shifted to noon)
all_temp_daily = []
for year in years:
    temp_daily = pd.read_csv(f"{INPUT_FOLDER}/{year}_temperature.csv", 
                             parse_dates=["date"], date_format="%d.%m.%Y").set_index("date")
    all_temp_daily.append(temp_daily)
temp_daily_full = pd.concat(all_temp_daily).sort_index()

# Compute 3-day rolling window stats (including the current day and 2 days before)
temp_daily_full["Tmax_3d"] = temp_daily_full["max"].rolling(window=3, min_periods=1).max()
temp_daily_full["Tmin_3d"] = temp_daily_full["min"].rolling(window=3, min_periods=1).min()

# Map these values to df_samples dates (nearest daily record)
df_samples["Tmax_3d"] = [
    temp_daily_full["Tmax_3d"].iloc[temp_daily_full.index.get_indexer([t], method="nearest")[0]]
    for t in df_samples["date"]
]
df_samples["Tmin_3d"] = [
    temp_daily_full["Tmin_3d"].iloc[temp_daily_full.index.get_indexer([t], method="nearest")[0]]
    for t in df_samples["date"]
]

# ----------------------------
# 4) KDE fit and sample-level probabilities
# ----------------------------
# Use a deterministic approach and an explicit bandwidth; don't do randomized CV here.
np.random.seed(0)

if df_all.empty or df_samples.empty:
    raise RuntimeError("df_all or df_samples is empty. Check your input data and raster-sample alignment.")

X_all = df_all[["T", "P", "Qw"]].values
X_samples = df_samples[["T", "P", "Qw"]].values

scaler = StandardScaler()
X_all_s = scaler.fit_transform(X_all)
X_samples_s = scaler.transform(X_samples)

kde = KernelDensity(kernel="gaussian", bandwidth=0.5)  # adjust bandwidth if desired
kde.fit(X_all_s)

log_probs = kde.score_samples(X_samples_s)
probs = np.exp(log_probs)

df_samples = df_samples.copy()
df_samples["kde_p"] = probs

# Aggregate any duplicate datetimes in df_samples (sum their KDE probs)
df_samples_agg = (df_samples.groupby("date", as_index=False, sort=True)
                  .agg({"kde_p": "sum"}))

# ----------------------------
# 5) Map aggregated KDE probs to raster dates and normalize
# ----------------------------
df_rasters = pd.DataFrame({"date": dates})
# left join so every raster date is present
df_rasters = df_rasters.merge(df_samples_agg[['date', 'kde_p']], on='date', how='left')
# fill raster dates that have no sample-like row with zero probability
df_rasters['kde_p'] = df_rasters['kde_p'].fillna(0.0)

sum_before = df_rasters['kde_p'].sum()
if sum_before <= 0:
    raise RuntimeError("Sum of KDE probabilities on raster dates is zero. Check alignment / data.")
# Normalize to sum=1
df_rasters['kde_p_norm'] = df_rasters['kde_p'] / df_rasters['kde_p'].sum()
w_global = df_rasters['kde_p_norm'].values  # length n_maps

print(f"KDE probs mapped to rasters: sum={df_rasters['kde_p_norm'].sum():.6f}, min={df_rasters['kde_p_norm'].min():.3e}, max={df_rasters['kde_p_norm'].max():.3e}")
df_rasters.to_csv(os.path.join(output_folder, "df_rasters_kde.csv"), index=False)
# Also save sample-level weights for inspection
df_samples_agg.to_csv(os.path.join(output_folder, "sample_weights_agg.csv"), index=False)

# ----------------------------
# 6) Combine with per-pixel reliability from ratio stacks
# ----------------------------
# Convert ratio -> reliability (lower ratio => higher reliability). Clip tiny/negative values
ratio_stack_clipped = np.where(np.isfinite(ratio_stack), ratio_stack, np.nan)
ratio_stack_clipped = np.clip(ratio_stack_clipped, 1e-8, None)  # avoid zero or negative
reliability = 1.0 / ratio_stack_clipped  # larger = more reliable

# replace nan reliability with 0 (maps with missing ratio contribute nothing)
reliability = np.where(np.isfinite(reliability), reliability, 0.0)

# Broadcast global weights to pixel columns and multiply
combined_weights = reliability * w_global[:, None]  # (n_maps, n_pixels)

# Guard: make sure combined_weights is finite and non-negative
combined_weights = np.where(np.isfinite(combined_weights), combined_weights, 0.0)
combined_weights[combined_weights < 0] = 0.0

# ----------------------------
# 7) Compute weighted mean safely
# ----------------------------
num = np.nansum(combined_weights * erosion_stack, axis=0)   # numerator per pixel
den = np.nansum(combined_weights, axis=0)                  # denom per pixel

weighted_mean_flat = np.full_like(num, np.nan, dtype=float)
mask_valid = den > 0
weighted_mean_flat[mask_valid] = num[mask_valid] / den[mask_valid]

weighted_mean_2d = weighted_mean_flat.reshape((ny, nx))
# apply domain mask from original raster
weighted_mean_2d[~domain_mask] = np.nan

# ----------------------------
# 8) Compute weighted median per pixel
# ----------------------------
n_pixels = erosion_stack.shape[1]
weighted_median_flat = np.full(n_pixels, np.nan, dtype=float)
for pix in range(n_pixels):
    vals = erosion_stack[:, pix]
    wts = combined_weights[:, pix]
    weighted_median_flat[pix] = weighted_median_1d(vals, wts)

weighted_median_2d = weighted_median_flat.reshape((ny, nx))
weighted_median_2d[~domain_mask] = np.nan

# ----------------------------
# 9) Compute unweighted mean/median (apply domain mask)
# ----------------------------
mean_unw = np.nanmean(erosion_stack, axis=0).reshape((ny, nx))
median_unw = np.nanmedian(erosion_stack, axis=0).reshape((ny, nx))
mean_unw[~domain_mask] = np.nan
median_unw[~domain_mask] = np.nan

# ----------------------------
# 10) Plotting: 4-panel comparison
# ----------------------------
# load hillshade and glacier outline
with rasterio.open(hillshade_path) as src:
    hillshade = src.read(1)
    hillshade[hillshade < 0] = np.nan
    hs_extent = [src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top]

glacier = gpd.read_file(glacier_shp_path)

vmin = np.nanpercentile(erosion_stack, 5)
vmax = np.nanpercentile(erosion_stack, 95)
norm_used = colors.Normalize(vmin=vmin, vmax=vmax)

fig, axes = plt.subplots(2, 2, figsize=(14, 12), constrained_layout=True)
titles = [
    "Weighted Mean (KDE × Ratio)",
    "Unweighted Mean",
    "Weighted Median (KDE × Ratio)",
    "Unweighted Median"
]
maps = [weighted_mean_2d, mean_unw, weighted_median_2d, median_unw]

for ax, title, e_map in zip(axes.flat, titles, maps):
    im = ax.imshow(e_map, extent=extent, cmap=plt.cm.viridis, norm=norm_used)
    ax.imshow(hillshade, extent=hs_extent, cmap="gray", alpha=0.5)
    glacier.boundary.plot(ax=ax, edgecolor="black", linewidth=0.8)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])

cbar = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05, pad=0.08)
cbar.set_label("Erosion rate")
plt.savefig(f"{output_folder}/WeightedAvg.pdf", bbox_inches='tight')
plt.show()

# ----------------------------
# 11) Save outputs (optional)
# ----------------------------
# Save as geotiffs
save_geotiff(weighted_mean_2d, transform, crs, os.path.join(output_folder, "weighted_mean.tif"))
save_geotiff(weighted_median_2d, transform, crs, os.path.join(output_folder, "weighted_median.tif"))

# Also save the raster->weight mapping
df_rasters.to_csv(os.path.join(output_folder, "raster_weights_mapped.csv"), index=False)

# ----------------------------
# 11b) Weighted median ratio map
# ----------------------------
# Preallocate
n_pixels = ratio_stack.shape[1]
weighted_ratio_flat = np.full([len(w_global),n_pixels], np.nan, dtype=float)

for day_i in range(len(w_global)):
    weighted_ratio_flat[day_i,:] = ratio_stack_clipped[day_i,:] * w_global[day_i]

weighted_median_ratio_flat = np.nansum(weighted_ratio_flat,axis=0)

# Reshape to map
weighted_median_ratio_2d = weighted_median_ratio_flat.reshape((ny, nx))
weighted_median_ratio_2d[~domain_mask] = np.nan

# Save GeoTIFF
out_path_res = os.path.join(output_folder, "weighted_median_ratio.tif")
save_geotiff(weighted_median_ratio_2d, transform, crs, out_path_res)

# ----------------------------
# Plot for inspection
# ----------------------------
with rasterio.open(hillshade_path) as src:
    hillshade = src.read(1)
    hillshade[hillshade < 0] = np.nan
    hs_extent = [src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top]

glacier = gpd.read_file(glacier_shp_path)

vmin = np.nanpercentile(weighted_median_ratio_2d, 5)
vmax = np.nanpercentile(weighted_median_ratio_2d, 95)

plt.figure(figsize=(8, 6))
im = plt.imshow(weighted_median_ratio_2d, extent=extent, cmap="inferno", vmin=vmin, vmax=vmax)
plt.imshow(hillshade, extent=hs_extent, cmap="gray", alpha=0.4)
glacier.boundary.plot(ax=plt.gca(), color="cyan", linewidth=0.8)
plt.title("Weighted Ratio")
plt.colorbar(im, label="Ratio post_cov/cov_prior")
plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "WeightedMedianRatioMap.pdf"), bbox_inches="tight")
plt.show()

# for i in range(len(w_global)):
#     to_plot = ratio_stack_clipped[i,:].reshape((ny, nx))
#     vmin = np.nanpercentile(to_plot, 5)
#     vmax = np.nanpercentile(to_plot, 95)
#     plt.figure(figsize=(8, 6))
#     im = plt.imshow(to_plot, extent=extent, cmap="inferno", vmin=vmin, vmax=vmax)
#     plt.imshow(hillshade, extent=hs_extent, cmap="gray", alpha=0.4)
#     glacier.boundary.plot(ax=plt.gca(), color="cyan", linewidth=0.8)
#     plt.title(f"map {i}: vmin {np.round(vmin,3)}, vmax {np.round(vmax,3)}")
#     plt.colorbar(im, label="Ratio post_cov/cov_prior")
#     plt.axis("off")
#     plt.tight_layout()
#     plt.show()

# ----------------------------
# 12) Deviation maps (map / weighted median)
# ----------------------------
weighted_median_safe = np.where(weighted_median_flat > 0, weighted_median_flat, np.nan)
deviation_stack = erosion_stack / weighted_median_safe[None, :]

# Normalize each map (z-score across pixels)
deviation_stack_norm = (deviation_stack - np.nanmean(deviation_stack, axis=1)[:, None]) / np.nanstd(deviation_stack, axis=1)[:, None]

# ----------------------------
# 13) Clustering maps (not pixels)
# ----------------------------
n_clusters = 4
kmeans = KMeans(n_clusters=n_clusters, random_state=0)

# Each map = one sample in clustering
valid_mask = ~np.isnan(deviation_stack_norm).all(axis=0)
X_cluster = deviation_stack_norm[:,valid_mask]  # (n_maps, n_pixels)

labels = np.full(deviation_stack_norm.shape[0], -1, dtype=int)
labels = kmeans.fit_predict(X_cluster)

# Store cluster label per map
df_rasters["cluster"] = labels

# ----------------------------
# 14) Representative cluster maps
# ----------------------------
cluster_means = []
for c in range(n_clusters):
    mean_map = np.nanmean(deviation_stack_norm[labels == c, :], axis=0)
    mean_map = np.nanmean(deviation_stack[labels == c, :], axis=0)
    cluster_means.append(mean_map.reshape((ny, nx)))

# Plot the cluster mean maps
fig, axes = plt.subplots(1, n_clusters, figsize=(16, 5), constrained_layout=True)
for ax, c, m in zip(axes, range(n_clusters), cluster_means):
    im = ax.imshow(m, extent=extent, cmap="coolwarm", vmin=0, vmax=2)
    ax.imshow(hillshade, extent=hs_extent, cmap="gray", alpha=0.5)
    glacier.boundary.plot(ax=ax, edgecolor="black", linewidth=0.8)
    ax.set_title(f"Cluster {c} mean deviation")
    ax.set_xticks([])
    ax.set_yticks([])
fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05, pad=0.08)
plt.savefig(f"{output_folder}/ClusterDeviation.pdf", bbox_inches='tight')
plt.show()

# ----------------------------
# 15) Add 'day of year' (absolute, independent of year)
# ----------------------------
df_all["daynum"] = df_all["date"].dt.dayofyear
df_samples["daynum"] = df_samples["date"].dt.dayofyear

# Merge cluster info into df_samples
df_samples_clustered = df_samples.merge(df_rasters[["date", "cluster"]], on="date", how="left")

# Map 3-day Tmax/Tmin to both df_samples and df_all
for df in [df_samples, df_all]:
    df["Tmax_3d"] = [
        temp_daily_full["Tmax_3d"].iloc[temp_daily_full.index.get_indexer([t], method="nearest")[0]]
        for t in df["date"]
    ]
    df["Tmin_3d"] = [
        temp_daily_full["Tmin_3d"].iloc[temp_daily_full.index.get_indexer([t], method="nearest")[0]]
        for t in df["date"]
    ]

# ----------------------------
# 16) KDE plots per cluster
# ----------------------------
variables = ["T", "Tmax", "Tmin", "P", "Qw", "daynum", "Tmax_3d", "Tmin_3d"]

palette = sns.color_palette("tab10", n_clusters)  # or any seaborn palette

for var in variables:
    plt.figure(figsize=(8, 6))
    
    # KDE for all data
    sns.kdeplot(df_all[var], color="black", lw=2, label="All melt-season")
    median_all = kde_median_1d(df_all[var].dropna().values)
    plt.axvline(median_all, color="black", linestyle="--", lw=1.5, label="All median")
    
    # KDE per cluster
    for c in range(n_clusters):
        subset = df_samples_clustered[df_samples_clustered["cluster"] == c]
        n_samples = len(subset)
        if not subset.empty:
            vals = subset[var].dropna().values
            sns.kdeplot(vals, color=palette[c], label=f"Cluster {c} (n={n_samples})")
            
            # Median line for cluster (same color as KDE)
            median_cluster = kde_median_1d(vals)
            plt.axvline(median_cluster, color=palette[c], linestyle="--", lw=1.5)
    
    plt.title(f"KDE of {var} per cluster vs all data")
    plt.xlabel(var)
    plt.ylabel("Density")
    plt.legend()
    plt.savefig(f"{output_folder}/KDE_{var}_Clusters.pdf", bbox_inches='tight')
    plt.show()

