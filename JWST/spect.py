import matplotlib.pyplot as plt
from astropy.io import fits
import JWST.utils as utils
import numpy as np

# --- Load Data ---
hdul = fits.open('JWST/data/jw04320-o001_t001_nirspec_g235h-f170lp_x1d.fits')
data = hdul['EXTRACT1D'].data

# --- Load Reference Spectrum ---
spect_ref = np.loadtxt("JWST/Enceladus/spec/psg_rad_h2o.txt")  # Columns: wavelength, radiance
wavelength_ref = spect_ref[:, 0]  # µm
radiance_ref = spect_ref[:, 1]  # Jy (Total)

# --- Extract Observed Spectrum ---
wavelength = data['WAVELENGTH']
flux = data['FLUX']

# --- Load Solar Reference Spectrum ---
solar_wavelength, solar_flux = utils.get_reference_spectrum()

# --- Define Continuum Bands ---
continuum_bands = [
    (2.5400, 2.6296),
    (2.6313, 2.645), 
    (2.6470, 2.659),
    (2.6600, 2.6665),
    (2.6680, 2.678),
    (2.6806, 2.692),
    (2.6973, 2.71),
    (2.7124, 2.72)
]

# --- Scale Solar Spectrum ---
A_lambda, solar_flux_interp = utils.get_solar_scaling_coefficient_poly(
    flux, wavelength, 
    solar_flux, solar_wavelength,
    continuum_bands, n=4, delta_lambda_shift=0
)

# --- Calculate Residuals ---
solar_model = solar_flux_interp * A_lambda
residuals = flux - solar_model

# --- Scale Reference Spectrum ---
scale_factor_ref = utils.scale_factor(wavelength_ref, radiance_ref, wavelength, residuals)
print("Scaling factor applied to reference spectrum:", scale_factor_ref)
radiance_ref_scaled = radiance_ref * scale_factor_ref

# --- Plot Results ---
plt.figure(figsize=(10, 6))
plt.plot(wavelength, flux, label='Observed Spectrum', color='blue')
plt.plot(wavelength, solar_model, label='Solar Model', color='orange')
plt.plot(wavelength, residuals, label='Residuals', color='green')
plt.plot(wavelength_ref, radiance_ref_scaled, label='Reference H2O Emission Spectrum', color='red')

plt.xlabel('Wavelength [micron]')
plt.ylabel('Flux (arbitrary units)')
plt.title('NIRSpec G235H/F170LP Extracted Spectrum')
plt.grid()
plt.legend()
plt.ylim(-0.03, 0.04)
plt.xlim(2.62, 2.72)
plt.show()

# --- Close FITS File ---
hdul.close()