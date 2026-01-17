import numpy as np
from astropy.io import fits
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

# Import utility functions from the Hubble module
from Hubble.utils import (
    get_solar_spectrum, 
    get_solar_scaling_coefficient, 
    integrate_flux, 
    flux_to_rayleigh_per_angstrom
)

# EXEMPLE USAGE OF THE MODULE FUNCTIONS
# List of FITS files containing the observed data
# Each file corresponds to a different observation
DATA_FILE_LIST = [
    "HST/12-10-1996/y3hka102t_c1f_recal.fits",
    "HST/12-10-1996/y3hka103t_c1f_recal.fits",
    "HST/12-10-1996/y3hka104t_c1f_recal.fits",
    "HST/12-10-1996/y3hka105t_c1f_recal.fits",
    "HST/12-10-1996/y3hka106t_c1f_recal.fits",
]

# EXEMPLE
# Load the wavelength values from the first FITS file
WAVELENGTH_FILE = "HST/12-10-1996/y3hka102t_c0f_recal.fits"
wavelength_values = fits.getdata(WAVELENGTH_FILE)[0]

# Initialize a data table to store the mean spectrum from each file
data_table = np.zeros((len(DATA_FILE_LIST), len(wavelength_values)))

# Process each FITS file to compute the mean spectrum
for i, file in enumerate(DATA_FILE_LIST):
    data = fits.getdata(file)
    data_mean = np.mean(data, axis=0)  # Average over all observations in the file
    data_table[i, :] = data_mean

# Compute the average spectrum across all files
data_spectrum = np.mean(data_table, axis=0).flatten()

# Load the reference solar spectrum
wavelength_solar, solar_spectrum = get_solar_spectrum()

# Apply Gaussian smoothing to both the observed and solar spectra
solar_spectrum = gaussian_filter1d(solar_spectrum, sigma=10)
data_spectrum = gaussian_filter1d(data_spectrum, sigma=1)

# Calculate the scaling coefficient to match the solar spectrum to the observed spectrum
alpha, solar_spectrum_interp = get_solar_scaling_coefficient(
    data_spectrum, 
    wavelength_values, 
    solar_spectrum, 
    wavelength_solar
)

# Aperture dimensions in arcseconds (used for flux conversion)
theta1_arcsec = 3.66
theta2_arcsec = 3.71

# Convert the observed spectrum to radiance in Rayleigh/Angstrom
data_rayleigh = flux_to_rayleigh_per_angstrom(
    data_spectrum, 
    wavelength_values, 
    theta1_arcsec, 
    theta2_arcsec
).reshape(-1)

# Integrate the flux of the emission line without subtracting the solar spectrum
line_start, line_end = 3070, 3110
integrated_flux_no_diff = integrate_flux(wavelength_values, data_rayleigh, line_start, line_end)
print("Integrated flux (Rayleigh) without subtraction:", integrated_flux_no_diff)

# Calculate the difference spectrum (observed - scaled solar spectrum)
diff_spectrum = flux_to_rayleigh_per_angstrom(
    data_spectrum - alpha * solar_spectrum_interp, 
    wavelength_values, 
    theta1_arcsec, 
    theta2_arcsec
).reshape(-1)

# Integrate the flux of the emission line after subtracting the solar spectrum
integrated_flux_with_diff = integrate_flux(wavelength_values, diff_spectrum, line_start, line_end)
print("Integrated flux (Rayleigh) with subtraction:", integrated_flux_with_diff)

# Plot the results
plt.step(wavelength_values, data_rayleigh, label="Observed Spectrum")
plt.step(
    wavelength_values, 
    flux_to_rayleigh_per_angstrom(
        alpha * solar_spectrum_interp, 
        wavelength_values, 
        theta1_arcsec, 
        theta2_arcsec
    ).reshape(-1), 
    label="Solar Spectrum"
)
plt.step(wavelength_values, diff_spectrum, label="Difference Spectrum")

plt.legend()
plt.grid(True)
plt.xlabel("Wavelength (Angstrom)")
plt.ylabel("Radiance (Rayleigh/Angstrom)")
plt.xlim(3000, 3150)
plt.title("Observed vs Solar Spectrum")
plt.show()