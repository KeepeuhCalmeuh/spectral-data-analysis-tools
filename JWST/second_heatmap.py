import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
import JWST.utils as utils
from scipy.ndimage import gaussian_filter

# --- File Configuration ---
filename = 'JWST/data/jw04320-o001_t001_nirspec_g235h-f170lp_s3d.fits'

# --- Load Data ---
with fits.open(filename) as hdul:
    data = hdul['SCI'].data
    header = hdul['SCI'].header

# --- Load Reference Spectrum ---
spect_ref = np.loadtxt("JWST/Enceladus/spec/psg_rad_h2o.txt")  # H2O emission spectrum reference file
wavelength_ref = spect_ref[:, 0]  # µm
radiance_ref = spect_ref[:, 1]  # Jy (Total)

# --- Create Wavelength Axis ---
wcs_val = header['CRVAL3']
wcs_pix = header['CRPIX3']
wcs_delt = header['CDELT3']
n_wave = header['NAXIS3']
pixel_area_sr = header['PIXAR_SR']
indices = np.arange(n_wave)
wavelengths = wcs_val + (indices - (wcs_pix - 1)) * wcs_delt

# --- Cube Dimensions ---
N_wave, N_y, N_x = data.shape

# --- Continuum Fit Ranges ---
fit_ranges_micron = [
    (2.5400, 2.6296),
    (2.6313, 2.645), 
    (2.6470, 2.659),
    (2.6600, 2.6665),
    (2.6680, 2.678),
    (2.6806, 2.692),
    (2.6973, 2.71),
    (2.7124, 2.729)
]

poly_degree = 4

# --- Integration Range ---
lambda_start = 2.62
lambda_end = 2.72
mask_h2o = (wavelengths >= lambda_start) & (wavelengths <= lambda_end)
h2o_wave_region = wavelengths[mask_h2o]

# --- Initialize Result Map ---
map_integrated_flux = np.zeros((N_y, N_x))

# --- Load Solar Spectrum ---
wavelengths_flux_base, flux_solar_base = utils.get_reference_spectrum()
flux_solar_base = gaussian_filter(flux_solar_base, sigma=15)

print(f"Processing {N_x}x{N_y} pixels...")

# --- Main Loop Over Pixels ---
for y in range(N_y):
    for x in range(N_x):
        spectre_flux = data[:, y, x]

        # Skip pixels with missing data (NaN)
        if np.all(np.isnan(spectre_flux)):
            map_integrated_flux[y, x] = np.nan
            continue

        # --- 1. Extract Continuum Points ---
        continuum_waves = []
        continuum_fluxes = []

        for start, end in fit_ranges_micron:
            mask = (wavelengths >= start) & (wavelengths <= end)
            valid_indices = mask & ~np.isnan(spectre_flux)

            continuum_waves.extend(wavelengths[valid_indices])
            continuum_fluxes.extend(spectre_flux[valid_indices])

        continuum_waves = np.array(continuum_waves)
        continuum_fluxes = np.array(continuum_fluxes)

        # Ensure enough points for polynomial fit
        if len(continuum_waves) < poly_degree + 1:
            map_integrated_flux[y, x] = np.nan
            continue

        # --- 2. Polynomial Fit and Residuals ---
        wavelengths_flux = np.copy(wavelengths_flux_base)
        flux_solar = np.copy(flux_solar_base)

        A_lambda_full, S_solaire_interp_full = utils.get_solar_scaling_coefficient_poly(
            spectre_flux, wavelengths, 
            flux_solar, wavelengths_flux,
            fit_ranges_micron, n=4, delta_lambda_shift=0
        )

        solar_spectrum_flux_interpolated = A_lambda_full * S_solaire_interp_full
        residuals = spectre_flux - solar_spectrum_flux_interpolated

        # --- 3. Calculate Scale Factor ---
        scale_factor_ref = utils.scale_factor(wavelengths, residuals, wavelength_ref, radiance_ref)
        map_integrated_flux[y, x] = scale_factor_ref

print("Processing complete.")

# --- Normalize Image by Background ---
background_mean = np.nanmean(map_integrated_flux)

if not np.isnan(background_mean) and background_mean != 0:
    map_integrated_flux /= background_mean
    print(f"Image normalized by background mean: {background_mean}")
else:
    print("Background mean is invalid or zero. Normalization skipped.")

# --- Display Final Heatmap ---
fig, ax = plt.subplots(1, 1, figsize=(8, 8))

im = ax.imshow(map_integrated_flux, origin='lower', cmap='magma')

ax.set_title("Scale Factor Between Simulation and Observation")
ax.set_xlabel("Pixel X")
ax.set_ylabel("Pixel Y")

label_unit = r"Scale Factor (arbitrary units)"
plt.colorbar(im, ax=ax, label=label_unit)

plt.plot(26, 26, 'gx', markersize=10, markeredgewidth=3)  # Mark approximate center of Enceladus

plt.tight_layout()
plt.show()
