import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
import JWST.utils as utils 
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter

# --- File and Pixel Configuration ---
filename = 'JWST/data/jw04320-o001_t001_nirspec_g235h-f170lp_s3d.fits'
PIXEL = (24, 25)  # Coordinates of the pixel to analyze

# --- Step 1: Load Data and Create 2D Image ---
with fits.open(filename) as hdul:
    data = hdul['SCI'].data
    header = hdul['SCI'].header

# Create a 2D image by summing along the spectral axis, ignoring NaN values
image_2d = np.nansum(data, axis=0)

# Extract the brightest pixel coordinates (manually set here)
x_max = PIXEL[0]
y_max = PIXEL[1]
print(f"Pointed pixel: X={x_max}, Y={y_max}")

# --- Step 2: Extract Spectrum from the Bright Pixel ---
spectre_flux = data[:, y_max, x_max]

# Create the wavelength axis using WCS information from the header
wcs_val = header['CRVAL3']
wcs_pix = header['CRPIX3']
wcs_delt = header['CDELT3']
n_wave = header['NAXIS3']
indices = np.arange(n_wave)
wavelengths = wcs_val + (indices - (wcs_pix - 1)) * wcs_delt

# --- Step 3: Solar Spectrum Scaling ---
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

# Load the reference solar spectrum
wavelengths_flux, flux_solar = utils.get_reference_spectrum()
flux_solar = gaussian_filter(flux_solar, sigma=10)

# Calculate the polynomial scaling factor for the solar spectrum
A_lambda_full, S_solaire_interp_full = utils.get_solar_scaling_coefficient_poly(
    spectre_flux, wavelengths, 
    flux_solar, wavelengths_flux,
    fit_ranges_micron, n=4, delta_lambda_shift=-0.0001
)

# Interpolate the solar spectrum using the scaling factor
solar_spectrum_flux_interpolated = A_lambda_full * S_solaire_interp_full

# Calculate residuals (observed - solar model)
residuals = spectre_flux - solar_spectrum_flux_interpolated

# --- Step 4: Visualization ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Plot 1: 2D Image of the Object
im = ax1.imshow(image_2d, origin='lower', cmap='inferno')
ax1.plot(x_max, y_max, 'gx', markersize=10, markeredgewidth=3)  # Mark the brightest pixel
ax1.set_title("Integrated Image (Total Flux)")
ax1.set_xlabel("Pixel X")
ax1.set_ylabel("Pixel Y")
plt.colorbar(im, ax=ax1, label='Integrated Flux')

# Plot 2: Spectrum at the Bright Pixel
ax2.plot(wavelengths, spectre_flux, linewidth=0.8, color='black')
ax2.plot(wavelengths, solar_spectrum_flux_interpolated, linewidth=0.8, color='red')
ax2.plot(wavelengths, residuals, linewidth=0.8, color='green')
ax2.set_xlabel(f"Wavelength [{header['CUNIT3']}]")
ax2.set_ylabel(f"Flux [{header['BUNIT']}]")
ax2.set_title(f"Spectrum at Pixel ({x_max}, {y_max})")
ax2.set_xlim(2.615, 2.725)
ax2.set_ylim(-1000, 1.1e4)
ax2.grid(True, alpha=0.3)
ax2.legend(['Observed Spectrum', 'Solar Model', 'Residuals'], loc='upper right')

# Highlight the fit ranges
for point in fit_ranges_micron:
    ax2.axvspan(point[0], point[1], color='yellow', alpha=0.3)

plt.tight_layout()
plt.show()

# --- Step 5: Integration of H2O Line ---
lambda_start = 2.63168  # µm
lambda_end = 2.63312    # µm

# Create a mask for the H2O region
mask_h2o = (wavelengths >= lambda_start) & (wavelengths <= lambda_end)

# Extract data within the integration range
h2o_flux_region = residuals[mask_h2o]
h2o_wave_region = wavelengths[mask_h2o]

# Perform trapezoidal integration
integrated_flux = np.trapezoid(h2o_flux_region, h2o_wave_region)
print(f"Integrated H2O flux between {lambda_start} µm and {lambda_end} µm: {integrated_flux} [{header['BUNIT']}·µm]")