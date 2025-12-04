#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Oct 29 14:58:48 2025

@author: fiendedoncker
"""

import rasterio
import rasterio.mask
import richdem as rd

import geopandas as gpd
import pandas as pd

import numpy as np

import matplotlib.pyplot as plt
import matplotlib.colors as colors
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm


import os

from scipy.optimize import curve_fit


import numpy as np
import numpy as np
from sklearn.metrics import r2_score
from scipy.cluster.vq import kmeans, vq
import matplotlib.pyplot as plt


plt.rcParams['svg.fonttype'] = 'none'

# -------------------------------
# USER PARAMETERS
# -------------------------------
Kg = 1e-3   # erosion coefficient (adjust units so output is in mm/y)
l = 1.2     # exponent for velocity dependence

x_snout = 624173
y_snout = 91430

ELA = 3500
pixel_area_km2 = 0.3 * 0.3  # 300m x 300m -> km²


Qs_observed_kg_per_y = 100e6        # observed exported sediment mass (kg/yr)

# Choose sediment bulk density for conversion (pick one or compare both)
rho_sed_low = 1600.0   # kg/m3 (typical wet bulk density for sediment; adjustable)
rho_sed_high = 2650.0  # kg/m3 (grain density / bedrock — upper bound)


# -------------------------------
# INPUT FILES
# -------------------------------
INPUT_PATH = '. /INPUT/INPUT_comparison_sliding'
OUTPUT_PATH = ‘./OUTPUT’

dem_path = f"{INPUT_PATH}/DEM_lowres.tif"
mask_path = f"{INPUT_PATH}/glacier_mask.tif"
glacier_shp = f"{INPUT_PATH}/gornergletscher_2018.shp"
parts_shp = f"{INPUT_PATH}/gorner_parts.shp"
hillshade_path = f"{INPUT_PATH}/hillshade_clipped.tif"  # not directly used, but could be for background
vel_path = f"{INPUT_PATH}/USurf_lowres.tif"
prov_path = f"{INPUT_PATH}/weighted_median.tif"
bed_dem_path = f"{INPUT_PATH}/bed_DEM_lowres.tif"
ratio_path = f"{INPUT_PATH}/weighted_median_ratio.tif"
parts_path = f"{INPUT_PATH}/gorner_parts.tif"
flow_slope_path = f"{INPUT_PATH}/flow_slope.tif"

output_folder = os.path.join(OUTPUT_PATH, 'Sliding_Comparison')
os.makedirs(output_folder, exist_ok=True)

# -------------------------------
# HELPER FUNCTIONS
# -------------------------------
def read_raster(path):
    with rasterio.open(path) as src:
        data = src.read(1)
        profile = src.profile
    return data, profile

def logistic(x, x0, k):
    return 1 / (1 + np.exp(-k*(x-x0)))

def storage_simple(z_rel, c_low, A1, mu1, sigma1, A2, mu2, sigma2):
    peak1 = A1 * np.exp(-0.5*((z_rel - mu1)/sigma1)**2)
    peak2 = A2 * np.exp(-0.5*((z_rel - mu2)/sigma2)**2)
    return c_low + peak1 + peak2

def weighted_median_1d(values, weights):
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

# -------------------------------
# LOAD RASTERS
# -------------------------------
DEM, dem_prof = read_raster(dem_path)
mask, _ = read_raster(mask_path)
Usurf, _ = read_raster(vel_path)
prov, _ = read_raster(prov_path)
bed_DEM, _ = read_raster(bed_dem_path)
ratio, _ = read_raster(ratio_path)
glacier_parts,_ = read_raster(parts_path)
flow_slope,_ = read_raster(flow_slope_path); flow_slope[flow_slope<0] = np.nan

weight = 1 - ratio

# -------------------------------
# MASK TO GLACIER AREA
# -------------------------------
parts_shp = gpd.read_file(parts_shp)
glacier = gpd.read_file(glacier_shp)
with rasterio.open(dem_path) as src:
    glacier_mask_geom = [feature["geometry"] for feature in glacier.__geo_interface__["features"]]
    glacier_masked, _ = rasterio.mask.mask(src, glacier_mask_geom, crop=False)
glacier_masked = glacier_masked[0]

# combine masks (both raster and shapefile)
combined_mask = (mask == 1) & np.isfinite(glacier_masked)

# replace bed dem -9999 pixels by DEM pixels
bed_filled = np.where(bed_DEM<0, DEM, bed_DEM)

# -------------------------------
# PARAMETERS TO TEST
# -------------------------------
sliding_factors = [0.4, 0.5, 0.6]
Kg_values = [1e-4, 5e-4, 1e-3]
l_values = [1.0, 1.2, 1.5]

# -------------------------------
# HILLSHADE FOR PLOTTING
# -------------------------------
with rasterio.open(hillshade_path) as src:
    hillshade = src.read(1)
    hillshade[hillshade < 0] = np.nan
    hs_extent = [src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top]
 
print('Data loaded')
# -------------------------------
# FLOW PATH DISTANCE TO SINK
# -------------------------------

print('Calculcating flow distance')
# Convert sink coordinates to raster row/col
with rasterio.open(dem_path) as src:
    sink_row, sink_col = src.index(x_snout, y_snout)

# Build DEM and fill sinks
rdem = rd.rdarray(bed_filled, no_data=np.nan)
rdem.projection = dem_prof['crs']
rd.FillDepressions(rdem, epsilon=True, in_place=True)

# Compute D8 flow directions
fd = rd.FlowAccumulation(rdem, method='D8')  # this returns upstream count

# Compute distance to sink manually using a mask
# Initialize distances with NaN
flow_distance = np.full(DEM.shape, np.nan)
flow_distance[sink_row, sink_col] = 0

# Simple propagation: every downstream neighbor gets parent's distance + cellsize
queue = [(sink_row, sink_col)]

# neighbor offsets for D8
neighbors = [(-1,0), (-1,1), (0,1), (1,1), (1,0), (1,-1), (0,-1), (-1,-1)]

while queue:
    r, c = queue.pop(0)
    for dr, dc in neighbors:
        rr, cc = r+dr, c+dc
        if 0 <= rr < DEM.shape[0] and 0 <= cc < DEM.shape[1]:
            # If neighbor flows *toward* current cell
            # Simple heuristic: neighbor must be higher than current cell
            if np.isnan(flow_distance[rr, cc]) and DEM[rr, cc] >= DEM[r, c]:
                flow_distance[rr, cc] = flow_distance[r, c] + np.hypot(dr, dc)*dem_prof['transform'][0]
                queue.append((rr, cc))

# Mask to glacier area
dist = flow_distance[combined_mask]

print('Flow distance computed')

# -------------------------------
# LOOP OVER PARAMETER COMBINATIONS
# -------------------------------           
# Known Kg-l combos
scenarios = [
    {"Kg_min": 1e-4, "Kg_max": 1.6e-4, "l_min": 1, "l_max": 1},               # scenario 1
    {"Kg_min": 5.2e-8, "Kg_max": 5.3e-9, "l_min": 2.34, "l_max": 2.64},       # scenario 2
    {"Kg_min": 2.7e-7, "Kg_max": 2.7e-7, "l_min": 2.02, "l_max": 2.02},       # scenario 3
]

all_results = []
diff_stack = []
diff_w_stack = []
erosion_stack = []
fractional_stack = []

for f in sliding_factors:
    for scen in scenarios:
        # Choose Kg and l (could sample randomly in the range or just take midpoint)
        Kg = (scen["Kg_min"] + scen["Kg_max"]) / 2
        l = (scen["l_min"] + scen["l_max"]) / 2

        print(f"Running scenario: f={f}, Kg={Kg:.2e}, l={l}")

        # --- Compute erosion
        Uslid = f * Usurf
        Erosion = Kg * (Uslid ** l) * 1000 # *1000 to put it in mm/y

        # --- Compute difference (provenance - erosion)
        diff = (prov - Erosion)
        diff_weight = weight * (prov - Erosion)
        diff_masked = np.where(combined_mask, diff, np.nan)
        diff_w_masked = np.where(combined_mask, diff_weight, np.nan)
        erosion_masked = np.where(combined_mask, Erosion, np.nan)

        # --- Scatter plot: difference vs altitude
        alt = DEM[combined_mask]
        diff_valid = diff[combined_mask]
        diff_w_valid = diff_weight[combined_mask]

        # --- Compute fractional agreement
        frac = 1 - (np.abs(Erosion - prov) / (np.abs(Erosion) + np.abs(prov)))
        frac = np.clip(frac, 0, 1)
        frac_masked = np.where(combined_mask, frac, np.nan)
        frac_valid = frac_masked[combined_mask]
        fractional_stack.append(frac_masked)

        # Store in list
        df = pd.DataFrame({
            "altitude": alt,
            "distance": dist,
            "difference": diff_valid,
            "difference_weight": diff_w_valid,
            "fract_agreement": frac_valid,
            "prov": prov[combined_mask],
            "weight": weight[combined_mask],
            "sliding_factor": f,
            "Kg": Kg,
            "l": l
        })
        all_results.append(df)

        diff_stack.append(diff_masked)
        diff_w_stack.append(diff_w_masked)
        erosion_stack.append(erosion_masked)


# -------------------------------
# PLOT DIFF MAP & SPREAD
# -------------------------------
# Set colours etc
parts = glacier_parts[combined_mask]
unique_parts = np.unique(parts); unique_parts = unique_parts[unique_parts!=0]
colors = ['#332288',"#117733", "#88CCEE", "#DDCC77", "#CC6677",'#882255','#464646']
color_map = dict(zip(unique_parts, colors))

# Convert diff_stack to array
diff_stack = np.array(diff_stack)
diff_w_stack = np.array(diff_w_stack)
erosion_stack = np.array(erosion_stack)

# Compute median and spread of difference
median_diff = np.nanmedian(diff_stack, axis=0)

spread_diff = np.nanstd(diff_stack, axis=0)

median_erosion = np.nanmedian(erosion_stack,axis = 0)

# Weighted difference
weight_stretched = (weight - np.nanmin(weight)) / (np.nanmax(weight) - np.nanmin(weight))
weight_stretched = weight_stretched + 1  # range now [1,2]
median_w_diff = median_diff * weight_stretched


# Define color normalization for difference map
vmin, vmax = np.nanpercentile(median_diff, [5, 95])
absmax = max(abs(vmin), abs(vmax))
norm = TwoSlopeNorm(vmin=-absmax, vcenter=0, vmax=absmax)

# Create figure with three subplots
fig, axes = plt.subplots(1, 4, figsize=(18, 6), constrained_layout=True)

# --- Left: Median difference map
im1 = axes[0].imshow(median_diff, extent=hs_extent, cmap="RdBu_r", norm=norm)
axes[0].imshow(hillshade, extent=hs_extent, cmap="gray", alpha=0.4)
glacier.boundary.plot(ax=axes[0], edgecolor="black", linewidth=0.8)
for _, row in parts_shp.iterrows():
    pid = float(row["id"])
    color = color_map.get(pid, "black") #fallback to black in case of problem
    geom = row.geometry.boundary
    x, y = geom.xy
    axes[0].plot(x, y, color=color, linewidth=3)

axes[0].set_xlim(hs_extent[0], hs_extent[1])
axes[0].set_ylim(hs_extent[2], hs_extent[3])

axes[0].set_title("Median difference (provenance - erosion)", fontsize=11)
axes[0].set_xticks([]); axes[0].set_yticks([])
cbar1 = plt.colorbar(im1, ax=axes[0], orientation="horizontal", fraction=0.046, shrink=0.5, pad=0.07)
cbar1.set_label("Difference (mm/y)")

# --- Middle: weighted difference (w = 1 -  cov_post / cov)
im2 = axes[1].imshow(median_w_diff, extent=hs_extent, cmap="RdBu_r", norm=norm)
axes[1].imshow(hillshade, extent=hs_extent, cmap="gray", alpha=0.4)
glacier.boundary.plot(ax=axes[1], edgecolor="black", linewidth=0.8)
axes[1].set_title("Median weighted difference (provenance - erosion)", fontsize=11)
axes[1].set_xticks([]); axes[1].set_yticks([])
cbar2 = plt.colorbar(im2, ax=axes[1], orientation="horizontal", fraction=0.046, shrink=0.5, pad=0.07)
cbar2.set_label("Difference (mm/y)")


# --- Right: median prov map
prov_to_plot = prov
prov_to_plot[~combined_mask] = np.nan
vmin, vmax = np.nanpercentile(prov, [1, 99])
im3 = axes[2].imshow(prov_to_plot, extent=hs_extent, cmap="viridis",vmin=vmin,vmax=vmax)
axes[2].imshow(hillshade, extent=hs_extent, cmap="gray", alpha=0.4)
glacier.boundary.plot(ax=axes[2], edgecolor="black", linewidth=0.8)
axes[2].set_title("Provenance signal", fontsize=11)
axes[2].set_xticks([]); axes[2].set_yticks([])
cbar3 = plt.colorbar(im3, ax=axes[2], orientation="horizontal", fraction=0.046, shrink=0.5, pad=0.07)
cbar3.set_label("Provenance (mm/y)")

# Right most: median sliding related erosoin
im3 = axes[3].imshow(median_erosion, extent=hs_extent, cmap="viridis",vmin=vmin,vmax=vmax)
axes[3].imshow(hillshade, extent=hs_extent, cmap="gray", alpha=0.4)
glacier.boundary.plot(ax=axes[3], edgecolor="black", linewidth=0.8)
axes[3].set_title("Median ice-sliding-based bedrock erosion rates", fontsize=11)
axes[3].set_xticks([]); axes[3].set_yticks([])
cbar4 = plt.colorbar(im3, ax=axes[3], orientation="horizontal", fraction=0.046, shrink=0.5, pad=0.07)
cbar4.set_label("Erosion rate (mm/y)")

# Save and show
plt.savefig(os.path.join(output_folder, "Difference_maps.svg"))
plt.show()


# -------------------------------
# PLOT SCATTERPLOT OF DIFF-ALT
# -------------------------------
# Combine all into one DataFrame
df_all = pd.concat(all_results, ignore_index=True)

# Add glacier parts to df
df_all["part"] = np.tile(parts, len(all_results))
df_all['weighted_median'] = np.tile(median_w_diff[combined_mask], len(all_results))

# Drop NaNs for either difference or distance
df_plot = df_all.dropna(subset=["difference", "difference_weight","altitude", "distance"])

# Bin distance (e.g., every 200 m)
df_plot["dist_bin"] = (df_plot["distance"] // 250) * 250
trend_dist = df_plot.groupby("dist_bin").apply(
    lambda g: pd.Series({
        "median": np.nanmedian(g["difference"]),
        "weighted_median": np.nanmedian(g["weighted_median"]),
        "p05": np.nanpercentile(g["difference"], 5),
        "p95": np.nanpercentile(g["difference"], 95),
        'median_altitude':np.nanmedian(g['altitude'])
    })
).reset_index()
df_dist = (
    pd.DataFrame({
        'dist': list(flow_distance[combined_mask]),
        'bed_altitude': list(bed_filled[combined_mask]),
        'diff_w_median':list(median_w_diff[combined_mask]),
        'part': list(glacier_parts[combined_mask])
    })
    .sort_values('dist')
)

x = df_dist["dist"].values
y = df_dist["bed_altitude"].values
s = df_dist["diff_w_median"].values 
s = np.asarray(s)
s = np.nan_to_num(s, nan=0.0)
s[s < 0] = 0
parts = df_dist["part"].values 


# ------------------------------------------
# GridSpec with layout: 
# row1 tall, row2 short; col1 narrow, col2 wide
# ------------------------------------------
x_min, x_max = np.nanmin(x), np.nanmax(x)
y_min, y_max = np.nanmin(y), np.nanmax(y)

x_range = x_max - x_min
y_range = y_max - y_min

ratio = x_range / y_range   # ~5.33

fig = plt.figure(figsize=(20, (20/ratio)*2))

gs = fig.add_gridspec(
    3, 2,
    height_ratios=[ratio, 1, ratio],    # top row tall, bottom row thin
    width_ratios=[1/(ratio), ratio],     # left column thin, right column wide
    wspace=0.15,
    hspace=0.15)


# Axes
ax_hist_y = fig.add_subplot(gs[0, 0])   # altitude histogram (vertical, flipped)
ax_scatter = fig.add_subplot(gs[0, 1])  # main scatter
ax_empty = fig.add_subplot(gs[1, 0])    # empty
ax_hist_x = fig.add_subplot(gs[1, 1])   # flow-distance histogram
ax_dist = fig.add_subplot(gs[2,1])

# ------------------------------------------
# 1. Main scatter
# ------------------------------------------
slopes_parts = {}
for p in unique_parts:
    mask = (parts == p)

    # --- Scatter ---
    ax_scatter.scatter(
        x[mask], 
        y[mask], 
        s=s[mask]*30, 
        color=color_map[p], 
        label=str(p),
        alpha=0.7
    )

    # --- Linear regression ---
    if np.sum(mask) > 2:
        try:
            # Only attempt if x and y both have some spread
            if np.ptp(x[mask]) > 1e-6 and np.ptp(y[mask]) > 1e-6:
                a, b = np.polyfit(x[mask], y[mask], 1)

                xx = np.linspace(x[mask].min(), x[mask].max(), 200)
                yy = a * xx + b

                ax_scatter.plot(
                    xx, yy,
                    color=color_map[p],
                    linewidth=2,
                    alpha=0.9
                )

                slopes_parts[str(p)] = a
        except np.linalg.LinAlgError:
            # Skip this part if polyfit fails
            print(f"Skipping regression for part {p} due to ill-conditioned data.")



ax_scatter.set_xlabel("Flow distance")
ax_scatter.set_ylabel("Altitude")

# Set the bounds so histograms align automatically
ax_scatter.set_xlim(np.nanmin(x), np.nanmax(x))
ax_scatter.set_ylim(np.nanmin(y), np.nanmax(y))
ax_scatter.grid(True, alpha=0.3)

# --- Legend for parts
leg1 = ax_scatter.legend(title="Glacier parts", loc="upper right")
ax_scatter.add_artist(leg1)

# --- Legend for circle sizes
positive_vals = median_w_diff[combined_mask]; positive_vals = positive_vals[(positive_vals > 0) & (~np.isnan(positive_vals))]
vmin, vmid, vmax = np.percentile(positive_vals, [25, 75, 99])
sizes = [max(vmin*30,0), max(vmid*30,0), max(vmax*30,0)]  # choose any rep sizes
positive_vals = median_diff[combined_mask]; positive_vals = positive_vals[(positive_vals > 0) & (~np.isnan(positive_vals))]
vmin, vmid, vmax = np.percentile(positive_vals, [5, 50, 99])
size_labels = [f"{round(vmin,2)} mm/y", f"{round(vmid,2)} mm/y", f"{round(vmax,2)} mm/y"]

size_handles = [
    ax_scatter.scatter([-1], [-1], s=s_i, color="gray", alpha=0.6, label=l)
    for s_i, l in zip(sizes, size_labels)
]

leg2 = ax_scatter.legend(handles=size_handles, title="Circle size = |Prov − ė|", loc="lower right")


# ------------------------------------------
# 2. Altitude histogram (flipped 90°)
# ------------------------------------------
alt_hist, alt_bins = np.histogram(df_plot["altitude"], bins=np.arange(DEM[combined_mask].min(),
                                                                     DEM[combined_mask].max()+40, 40))
alt_hist_area = alt_hist * pixel_area_km2

# Horizontal bars
ax_hist_y.barh(
    alt_bins[:-1],  # y
    alt_hist_area,  # width along x
    height=40,      # bar thickness along y
    color="gray",
    alpha=0.6
)

# Flip so bars grow leftwards
ax_hist_y.invert_xaxis()

# Align y-limits with scatter
ax_hist_y.set_ylim(ax_scatter.get_ylim())
ax_hist_y.set_yticks([])
ax_hist_y.set_xticks([])
ax_hist_y.set_xlabel("Area (km²)")
ax_hist_y.grid(True, alpha=0.3)

# ------------------------------------------
# 3. Flow-distance histogram (horizontal)
# ------------------------------------------
dist_hist, dist_bins = np.histogram(df_plot["distance"], bins=np.arange(0, np.nanmax(df_plot["distance"])+200, 200))
dist_hist_area = dist_hist * pixel_area_km2

ax_hist_x.bar(dist_bins[:-1], dist_hist_area, width=200, color="gray", alpha=0.6)

# Align x-limits with scatter
ax_hist_x.set_xlim(ax_scatter.get_xlim())
ax_hist_x.set_ylabel("Area (km²)")
ax_hist_x.set_xticks([])
ax_hist_x.grid(True, alpha=0.3)

# ------------------------------------------
# 4. Distance - difference plot
# ------------------------------------------

ax_dist.fill_between(trend_dist["dist_bin"], trend_dist["p05"], trend_dist["p95"],
                     color="lightgrey", alpha=0.25, label="5–95% percentiles")
ax_dist.plot(trend_dist["dist_bin"], trend_dist["weighted_median"], c="black", lw=2, 
             label="Median corrected for prior")
ax_dist.legend(ncol=2)
# loop over glacier parts (difference vs distance)
for pid, col in zip(unique_parts, colors):
    subset = df_plot[df_plot["part"] == pid]
    ax_dist.scatter(subset["distance"], subset["difference"],
                    s=5, color=col, alpha=1, edgecolor="none",
                    label=f"Part {pid}")

ax_dist.grid(True, alpha=0.3)
    
ax_dist.set_xlabel("Flow-path distance (m)")
ax_dist.set_ylabel("Erosion − Provenance (mm/y)")
ax_dist.set_xlim(ax_scatter.get_xlim())
ax_dist.set_ylim([-5,5])

# ------------------------------------------
# 5. Empty lower-left cell
# ------------------------------------------
ax_empty.axis("off")

plt.savefig(os.path.join(output_folder, "Knickpoints_Difference.svg"))
plt.show()

# --------------------
# CORRECT Qs
# --------------------
# ---- Observed difference ---
delta_sum = np.nansum(prov) - np.nansum(median_erosion)
v_obs_storage_m3 = delta_sum * (pixel_area_km2 * 1000000.0) * 1e-3

M_storage_obs_kg_yr_high = v_obs_storage_m3 * rho_sed_high
M_storage_obs_kg_yr_low = v_obs_storage_m3 * rho_sed_low

delta_Q_s_obs_high = Qs_observed_kg_per_y - M_storage_obs_kg_yr_high
delta_Q_s_obs_low = Qs_observed_kg_per_y - M_storage_obs_kg_yr_low
# --- Print results ---
print("=== Storage correction results ===")
print(f"Observed total storage (m^3/yr) (prov-edot): {v_obs_storage_m3:,.1f} ")
print(f"Storage mass obs (kg/yr) at rho={rho_sed_low:.0f} kg/m3: {M_storage_obs_kg_yr_low:,.0f}")
print(f"Storage mass obs (kg/yr) at rho={rho_sed_high:.0f} kg/m3: {M_storage_obs_kg_yr_high:,.0f}")
print()
print(f"Observed exported sediment Qs (kg/yr): {Qs_observed_kg_per_y:,.0f}")
print(f"Qs corrected (subtract prov-edot) at rho={rho_sed_low:.0f}: {delta_Q_s_obs_low:,.0f}")
print(f"Qs corrected (subtract prov-edot) at rho={rho_sed_high:.0f}: {delta_Q_s_obs_high:,.0f}")
print()


# ---------------------------
# DAMKOHLER NUMBER
# ---------------------------
# Arrays: shape (ny, nx)
prov_mm = prov        # provenance observed (mm/yr per pixel)
erosion_mm = median_erosion   # predicted bedrock erosion (mm/yr per pixel)
bed = bed_filled            # bed elevation (m)
surf = DEM            # surface elevation (m)
vel = Usurf                 # surface velocity (m/yr)
pixel_size = 300.0            # m
total_Qs_tpy = 78000.0        # observed exported sediment in tonnes / yr (use 78k or 100k)
rho_sed = 2650              # kg/m3 (or 1500-1700). 1 t = 1000 kg

# ---------------------------
# UNIT CONVERSIONS
# ---------------------------
pixel_area = pixel_size**2    # m^2

# provenance in m^3/yr per pixel
prov_m_per_yr = prov_mm / 1000.0                 # m/yr
prov_vol = prov_m_per_yr * pixel_area            # m^3/yr per pixel (observed exported per pixel proxy)

# erosion in m^3/yr per pixel (predicted bedrock erosion)
eros_m_per_yr = erosion_mm / 1000.0
erosion_vol = eros_m_per_yr * pixel_area         # m^3/yr per pixel

# total Qs observed: convert tonnes/yr -> m^3/yr using density
total_Qs_m3py = (total_Qs_tpy * 1000.0) / rho_sed   # t->kg divide by rho -> m^3

# ice thickness
H = surf - bed
H[H < 0] = 0.0   # safety

# ---------------------------
# STORAGE PROXY: S_raw = (1 - norm_slope) * norm_H * pixel_area
# compute local bed slope magnitude (simple finite difference)
# ---------------------------
# compute approximate slope in degrees or gradient (rise/run). We'll use absolute gradient.
# For simplicity use numpy gradient over the raster (assuming regular grid)
dy, dx = np.gradient(bed, pixel_size, pixel_size)   # derivatives in m/m
slope = np.hypot(dx, dy)    # unitless (rise/run)
# normalize slope and H
slope_valid = slope.copy()
slope_valid[np.isnan(slope_valid)] = 0.0

# clip or remove degenerate ranges
slope_min, slope_max = np.nanpercentile(slope_valid, [1, 99])
slope_norm = (slope_valid - slope_min) / (slope_max - slope_min + 1e-12)
slope_norm = np.clip(slope_norm, 0.0, 1.0)   # 0..1

H_valid = H.copy()
H_min, H_max = np.nanpercentile(H_valid, [1, 99])
H_norm = (H_valid - H_min) / (H_max - H_min + 1e-12)
H_norm = np.clip(H_norm, 0.0, 1.0)

S_raw = (1.0 - slope_norm) * H_norm * pixel_area   # proxy (units: m^2 * nondim ~ m^2) --> will scale to volume

# ---------------------------
# Q_s per pixel proxy: use velocity-weighting
# w_pixel = vel * pixel_area (m^3/yr capacity proxy)
# distribute observed total_Qs_m3py proportionally to w_pixel
# ---------------------------
w = np.abs(vel) * pixel_area  # m^3/yr-like proxy (m/yr * m^2 -> m^3/yr)
w_sum = np.nansum(w)
w_sum = max(w_sum, 1e-12)
Qs_pixel = total_Qs_m3py * (w / w_sum)  # m^3/yr per pixel (proxy)

# ---------------------------
# Define Pe_sed(E, V_storage, Qs) with scaling alpha for V_storage
# ---------------------------
alpha = 1
V_storage = alpha * S_raw   # m^3 (if alpha in m)
V_storage[V_storage <= 0] = 0.0
# Compute Pe per pixel (dimensionless)
# Use erosion_vol (m^3/yr per pixel) and Qs_pixel (m^3/yr)
# handle zero Qs_pixel by small epsilon
eps = 1e-12
Pe = np.full_like(erosion_vol, np.nan, dtype=float)
valid = (Qs_pixel > 0) & (~np.isnan(V_storage))

Pe[valid] = (erosion_vol[valid] * V_storage[valid]) / (Qs_pixel[valid] + eps)

Pe[~valid] = np.nan
Pe_map = Pe
Pe_map[~combined_mask] = np.nan
# ---------------------------
# Relate Pe_sed to prov-edot
# ---------------------------
prov_flat = prov[combined_mask]
E_flat = erosion_mm[combined_mask]
Pe_flat = Pe_map[combined_mask]

# Only keep finite values
mask = np.isfinite(prov_flat) & np.isfinite(E_flat) & np.isfinite(Pe_flat)
prov_flat = prov_flat[mask]
E_flat = E_flat[mask]
Pe_flat = Pe_flat[mask]

# Compute the ratio of provenance to erosion (prov/E)
ratio = prov_flat - E_flat

# Identify pixels where storage is dominant
# i.e., where prov << E, ratio below some small value (say 0.5 or 0.7)
storage_mask = ratio < 0  # you can tune this threshold

# Corresponding Pe values
Pe_storage = Pe_flat[storage_mask]
Pe_release = Pe_flat[~storage_mask]

# Pick a “threshold” Pe separating storage vs release
# For example, median of the release Pe
Pe_valid = Pe_flat[np.isfinite(Pe_flat)]
Pe_log = np.log10(Pe_valid[Pe_valid > 0])
# k-means with k=2
centroids, _ = kmeans(Pe_log, 2)
labels, _ = vq(Pe_log, centroids)

# threshold is midpoint between the two means
centroids_sorted = np.sort(centroids)
Pe_thresh_log = np.mean(centroids_sorted)

Pe_thresh = 10**Pe_thresh_log


# Pe_thresh = np.median(Pe_release)

print("Da threshold (storage vs release):", Pe_thresh)


# Create figure with three subplots
fig, axes = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)

# --- Left: Median difference map
im1 = axes[0].imshow(Pe_map, extent=hs_extent, cmap="viridis")
axes[0].imshow(hillshade, extent=hs_extent, cmap="gray", alpha=0.4)
glacier.boundary.plot(ax=axes[0], edgecolor="black", linewidth=0.8)
axes[0].set_xlim(hs_extent[0], hs_extent[1])
axes[0].set_ylim(hs_extent[2], hs_extent[3])
axes[0].set_title("Pe_sed", fontsize=11)
axes[0].set_xticks([]); axes[0].set_yticks([])
cbar1 = plt.colorbar(im1, ax=axes[0], orientation="horizontal", fraction=0.046, shrink=0.5, pad=0.07)
cbar1.set_label("Da_sed (dimensionless)")

# --- Middle: Pe threshold
axes[1].hist(np.log10(Pe_flat), bins=50, alpha=0.5, label='All Pe')
axes[1].hist(np.log10(Pe_storage), bins=50, alpha=0.5, label='Storage')
axes[1].hist(np.log10(Pe_release), bins=50, alpha=0.5, label='Release')
axes[1].axvline(np.log10(Pe_thresh), color='red', linestyle='--', label='Pe threshold')
axes[1].set_xlabel("log10(Pe + 1)")
axes[1].set_ylabel("Pixel count")
axes[1].legend()

# --- Right: Storage vs Release
Pe_to_plot = Pe_map*0
Pe_to_plot[Pe_map<Pe_thresh] = 1
Pe_to_plot[Pe_map>Pe_thresh] = 2
Pe_to_plot[~combined_mask] = np.nan
im3 = axes[2].imshow(Pe_to_plot, extent=hs_extent, cmap="magma")
axes[2].imshow(hillshade, extent=hs_extent, cmap="gray", alpha=0.4)
glacier.boundary.plot(ax=axes[2], edgecolor="black", linewidth=0.8)
axes[2].set_title("Sediment production versus storage release", fontsize=11)
axes[2].set_xticks([]); axes[2].set_yticks([])
cbar3 = plt.colorbar(im3, ax=axes[2], orientation="horizontal", fraction=0.046, shrink=0.5, pad=0.07)
cbar3.set_label("Production or release")

plt.savefig(os.path.join(output_folder, "Da_experiments.svg"))
plt.show()




