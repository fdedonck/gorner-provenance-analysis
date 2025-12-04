# Overview
This repository contains tools for analysing and comparing glacier-scale provenance patterns derived from a non-linear inversion. 
The workflow combines:
* Geospatial datasets (glacier outlines, hillshade, DEM-derived products)
* Hydrometeorological data (temperature, discharge, precipitation)
* Inversion outputs (GeoTIFF stacks of erosion rates and posterior/prior ratio maps)

Two main analysis scripts are provided:
* `WeighedAvgMaps.py`: computes weighted provenance maps, clusters deviations, and generates map-based visualisations.
* `SlidingComparison.py`: compares provenance patterns with expected bedrock erosion (from sliding velocities), computes cell-to-outlet flow distances, and evaluates sediment transport regimes.

# Repository Structure
```
INPUT/
│
├── Map_data/
│   ├── hillshade_clipped.tif
│   ├── Gornergletscher_2018.shp
│   └── (... other geospatial layers ...)
│
├── Other_data/
│   ├── 2018_discharge.csv
│   ├── 2018_temperature.csv
│   ├── 2018_precipitation.csv
│   ├── (... same for 2019, 2020 ...)
│
├── Inversion_results/
│   ├── e_dot_YYYYMMDD_HHMM.tif
│   ├── ratio_YYYYMMDD_HHMM.tif
│   └── (... all inversion outputs ...)
│
└── INPUT_comparison_sliding/
    ├── sliding velocity maps
    ├── flow routing results
    └── other auxiliary files
```

# Scripts:
* `WeighedAvgMaps.py`
* `SlidingComparison.py`

Outputs are written to automatically created folders (e.g. Median_pattern_variations/).

# Script Descriptions
##  1. WeighedAvgMaps.py
### Purpose:
Construct a robust, weighted “median provenance pattern” from many inversion maps and quantify how individual maps deviate from this pattern.
### Key steps:
* Load all erosion-rate (e_dot) and ratio maps in deterministic order.
* Extract true sampling timestamps from filenames.
* Build hydro-meteorological feature vectors for each sampling time (T, P, Qw + 3-day T extremes).
* Fit a KDE in hydro-meteo space to compute sampling-probabilities (weights).
* Combine KDE weights with per-pixel reliability (1/ratio) to obtain final map weights.
### Computes:
* Weighted mean and weighted median provenance maps.
* Unweighted mean and unweighted median maps (for comparison).
* Weighted median ratio map (posterior/prior covariance).
* Deviation maps: each inversion map divided by the weighted median pattern.
* Normalised deviation maps (Z-scores).
* Clustering: k-means (k=4) on deviation signatures → groups maps with similar anomaly patterns.
* Representative cluster maps (mean deviation per cluster).
### Outputs include:
* GeoTIFFs (weighted mean, weighted median, weighted ratio)
* PDFs with hillshade-overlaid maps
* Cluster assignments per map
* CSVs containing KDE weights and raster weights

## 2. SlidingComparison.py
### Purpose:
Compare the median provenance pattern to expected bedrock erosion rates derived from sliding velocities, and evaluate sediment storage versus evacuation dynamics.
### Key steps:
* Take the median provenance pattern as reference.
* Load sliding-velocity-derived erosion estimates.
* Compute difference maps: provenance-derived erosion minus sliding-based erosion.
* Compute flow distance from each grid cell to the pump sampling location
(note: this may take substantial time depending on resolution).
* Generate flow-distance vs altitude diagrams, coloured by erosion mismatch.
* Compute the sediment Damköhler number (Da_sed) per grid cell.
* Perform 2-class clustering on Da_sed to distinguish:
    * dominant storage/release regime
    * dominant bedrock-erosion regime
* Produce maps of regime classification.
### Outputs include:
* Difference maps (GeoTIFF + figures)
* Flow-distance profiles
* Da_sed maps and binary regime classification

# Requirements
* `Python 3.x`
* `numpy, pandas, matplotlib, seaborn`
* `rasterio, geopandas`
* `scikit-learn, scipy`