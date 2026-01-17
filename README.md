# spectral-data-analysis-tools

## Overview of the `Hubble` Folder

The `Hubble` folder contains Python scripts and utilities designed for analyzing spectral data, particularly from the Hubble Space Telescope (HST). Below is a brief description of each file:

### Files in the `Hubble` Folder:

1. **`full_script.py`**
   - Implements a complete pipeline for processing HST data using IRAF (Image Reduction and Analysis Facility).
   - Includes steps for converting FITS files to GEIS format, calibrating the data, and converting back to FITS.
   - Handles intermediate files and organizes outputs.

2. **`R_dist.py`**
   - Calculates the physical distance between the Hubble Space Telescope and Saturn, based on FITS header data.
   - Uses JPL Horizons to retrieve ephemeris data and computes offsets in Saturn radii.

3. **`show_graph.py`**
   - Visualizes spectral data by plotting the observed spectrum, the solar spectrum, and their differences.
   - Includes functionality for smoothing data and converting flux to radiance.

4. **`utils.py`**
   - Contains utility functions for spectral data analysis, such as interpolation, flux integration, and unit conversions.
   - Supports other scripts in the `Hubble` folder.

If you need further details about any specific file, refer to the inline comments and docstrings within the scripts.

---

## Overview of the `JWST` Folder

The `JWST` folder contains Python scripts and utilities for analyzing spectral data from the James Webb Space Telescope (JWST). These scripts focus on processing and visualizing spectral cubes, as well as comparing observed data with reference spectra. Below is a description of each file:

### Files in the `JWST` Folder:

1. **`first_test_diff.py`**
   - Visualise the spectrum of each pixel. 
   - Includes functionality for aligning datasets, smoothing, and visualizing the differences.

2. **`integration_heatmap.py`**
   - Generates a heatmap of integrated flux for a specific spectral line (e.g., H2O emission).
   - Processes spectral cubes, subtracts continuum levels, and integrates flux over a defined wavelength range.
   - Outputs a heatmap showing the spatial distribution of the integrated flux.

3. **`second_heatmap.py`**
   - Similar to `integration_heatmap.py`, but focuses on scaling observed spectra to match a reference spectrum.
   - Calculates scaling factors and visualizes the results as a heatmap.

4. **`spect.py`**
   - Processes and visualizes spectral data from JWST observations.
   - Includes functionality for extracting spectra, smoothing, and comparing with reference spectra.

5. **`utils.py`**
   - Provides utility functions for JWST spectral data analysis, such as polynomial fitting, flux integration, and unit conversions.
   - Supports the other scripts in the `JWST` folder.

For more details, refer to the inline comments and docstrings within each script.



