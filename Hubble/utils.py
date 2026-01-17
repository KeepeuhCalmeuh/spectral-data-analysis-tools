import numpy as np
from scipy.interpolate import interp1d

# Reference file for the solar spectrum
REF_SOLAR_SPECTRUM_FILE = "HST/sol_hires_for_2004112.dat"


def read_wavelength_flux(filename):
    """
    Reads wavelength and flux data from a file.

    Args:
        filename (str): Path to the file containing the solar spectrum data.

    Returns:
        list: A list of tuples containing wavelength (in Angstroms) and flux.
    """
    result = []
    with open(filename, 'r') as f:
        for line in f:
            if line.strip() == '' or line.startswith(';') or line.startswith('FORMAT'):
                continue
            try:
                # Format: F8.3,E11.3,F8.4
                # Read wavelength (nm) and flux
                wavelength = float(line[0:8])    # F8.3
                flux = float(line[8:19])         # E11.3
                # Convert nm to Angstroms
                wavelength *= 10  # nm -> Angstrom
                result.append((wavelength, flux))
            except (ValueError, IndexError):
                continue
    return result


def get_solar_spectrum():
    """
    Returns the solar spectrum in Angstroms and erg/cm²/s/Angstrom.

    The spectrum is read from the file `sol_hires_for_2004112.dat`, which contains
    a high-resolution solar spectrum from UARS SOLSTICE.

    Returns:
        tuple: Arrays of wavelengths and fluxes.
    """
    data_list = read_wavelength_flux(REF_SOLAR_SPECTRUM_FILE)
    
    wavelength_sol = np.array([d[0] for d in data_list])  # Already in Angstroms
    flux_sol = np.array([d[1] for d in data_list])

    return wavelength_sol, flux_sol


def get_solar_scaling_coefficient(observed_flux, observed_wavelength, 
                                  solar_flux_ref, solar_wavelength_ref,
                                  fit_range_angstroms=None):
    """
    Calculates the scaling coefficient (alpha) to adjust the reference solar spectrum
    to the observed spectrum, optionally limiting the calculation to a specified range.

    Args:
        observed_flux (np.ndarray): Measured flux (e.g., HST spectrum).
        observed_wavelength (np.ndarray): Corresponding wavelengths.
        solar_flux_ref (np.ndarray): Reference solar spectrum flux (SOLSTICE).
        solar_wavelength_ref (np.ndarray): Reference solar spectrum wavelengths.
        fit_range_angstroms (tuple, optional): Wavelength range (lambda_min, lambda_max)
                                               for the fit calculation. Default is None.

    Returns:
        float: Scaling coefficient alpha.
        np.ndarray: Interpolated reference solar spectrum over all observed wavelengths.
    """
    # Interpolate the solar spectrum over the observed wavelength grid
    f_interp = interp1d(solar_wavelength_ref, solar_flux_ref, 
                        kind='linear', bounds_error=False, fill_value=0)
    S_solar_interp = f_interp(observed_wavelength)

    # Determine the data to use for alpha calculation
    S_obs_calc = observed_flux
    S_solar_calc = S_solar_interp

    if fit_range_angstroms is not None:
        lambda_min, lambda_max = fit_range_angstroms
        mask_calc = (observed_wavelength >= lambda_min) & (observed_wavelength <= lambda_max)
        S_obs_calc = observed_flux[mask_calc]
        S_solar_calc = S_solar_interp[mask_calc]

    if len(S_obs_calc) == 0:
        print("Warning: Fit range is empty. Returning alpha = 0.")
        return 0.0, S_solar_interp 

    # Calculate alpha using least squares
    numerator = np.sum(S_obs_calc * S_solar_calc)
    denominator = np.sum(S_solar_calc**2)

    if denominator == 0:
        print("Warning: Least squares denominator is zero. Returning alpha = 0.")
        alpha = 0.0
    else:
        alpha = numerator / denominator

    return alpha, S_solar_interp


def integrate_flux(wavelengths, flux, line_start, line_end, continuum_windows=None):
    """
    Integrates the flux of an emission line, subtracting the continuum level.

    Args:
        wavelengths (np.ndarray): Wavelengths in Angstroms.
        flux (np.ndarray): Flux values.
        line_start (float): Start of the emission line range.
        line_end (float): End of the emission line range.
        continuum_windows (list, optional): List of tuples specifying continuum regions.

    Returns:
        float: Integrated flux of the emission line.
    """
    # Calculate the continuum level
    if continuum_windows and len(continuum_windows) > 0:
        continuum_fluxes = []
        for start, end in continuum_windows:
            mask = (wavelengths >= start) & (wavelengths <= end)
            if np.any(mask):
                continuum_fluxes.extend(flux[mask])
        continuum_level = np.mean(continuum_fluxes) if len(continuum_fluxes) > 0 else 0.0
    else:
        continuum_level = 0.0

    # Isolate the emission line
    line_mask = (wavelengths >= line_start) & (wavelengths <= line_end)
    line_wavelengths = wavelengths[line_mask]
    line_flux = flux[line_mask]

    if len(line_wavelengths) < 2:
        print("Not enough points in the line range for integration.")
        return 0.0

    # Subtract the continuum and integrate the flux
    flux_corrected = line_flux - continuum_level
    integrated_flux = np.trapz(np.flip(flux_corrected), np.flip(line_wavelengths))

    return integrated_flux


def flux_to_rayleigh_per_angstrom(flux_in_erg_cm2_s_A, wavelengths_in_angstrom, theta1_arcsec, theta2_arcsec):
    """
    Converts spectral flux (erg/cm²/s/Å) to spectral radiance (Rayleigh/Å).

    Args:
        flux_in_erg_cm2_s_A (np.ndarray): Observed spectral flux (erg/cm²/s/Å).
        wavelengths_in_angstrom (np.ndarray): Corresponding wavelengths (Å).
        theta1_arcsec (float): Aperture dimension 1 (arcsec).
        theta2_arcsec (float): Aperture dimension 2 (arcsec).

    Returns:
        np.ndarray: Spectral radiance (Rayleigh/Å).
    """
    h = 6.62607015e-27    # Planck's constant (erg*s)
    c = 2.99792458e10     # Speed of light (cm/s)
    RAYLEIGH_FACTOR = (4.0 * np.pi) / 1e6

    rad_per_arcsec = (np.pi / 180.0) / 3600.0 
    theta1_rad = theta1_arcsec * rad_per_arcsec
    theta2_rad = theta2_arcsec * rad_per_arcsec
    Omega_in_sr = theta1_rad * theta2_rad 

    wavelengths_in_cm = wavelengths_in_angstrom * 1e-8
    energy_photon_per_A = h * c / wavelengths_in_cm
    photon_flux_per_angstrom = flux_in_erg_cm2_s_A / energy_photon_per_A

    radiance_in_rayleigh_per_angstrom = RAYLEIGH_FACTOR * (photon_flux_per_angstrom / Omega_in_sr)

    return radiance_in_rayleigh_per_angstrom


def get_solar_scaling_coefficient_poly(observed_flux, observed_wavelength, 
                                       solar_flux_ref, solar_wavelength_ref,
                                       fit_ranges_angstroms, n=1, delta_lambda_shift=0):
    """
    Calculates the polynomial scaling factor A_lambda using least squares.

    Args:
        fit_ranges_angstroms (list): List of tuples [(min1, max1), (min2, max2), ...] for fitting.
        n (int): Degree of the polynomial for A_lambda (n=1 for linear, n=2 for quadratic).
        delta_lambda_shift (float): Wavelength shift to apply to the solar spectrum.

    Returns:
        tuple: (A_lambda_full, S_solar_interp) - the scaling factor A_lambda for all observed wavelengths
               and the interpolated solar spectrum.
    """
    lambda_0 = 2990.0 # Reference wavelength

    solar_wavelength_ref_shifted = solar_wavelength_ref + delta_lambda_shift
    f_interp = interp1d(solar_wavelength_ref_shifted, solar_flux_ref, 
                        kind='linear', bounds_error=False, fill_value=0)
    S_solar_interp_full = f_interp(observed_wavelength)

    mask_calc = np.zeros_like(observed_wavelength, dtype=bool)
    for l_min, l_max in fit_ranges_angstroms:
        mask_calc |= (observed_wavelength >= l_min) & (observed_wavelength <= l_max)

    S_obs_calc = observed_flux[mask_calc]
    S_solar_calc = S_solar_interp_full[mask_calc]
    lambda_calc = observed_wavelength[mask_calc] - lambda_0

    if len(S_obs_calc) < (n + 1):
        print("Warning: Not enough points for polynomial fitting of this degree.")
        return np.ones_like(observed_flux), S_solar_interp_full

    X = np.zeros((len(S_obs_calc), n + 1))
    for k in range(n + 1):
        X_k = (lambda_calc ** k) * S_solar_calc
        X[:, k] = X_k

    coefficients, residuals, rank, singular_values = np.linalg.lstsq(X, S_obs_calc, rcond=None)

    lambda_full = observed_wavelength - lambda_0
    A_lambda_full = np.polynomial.polynomial.polyval(lambda_full, coefficients)

    print(f"Polynomial coefficients for A_lambda (a0, a1, ...): {coefficients}")
    if n >= 1:
        slope = coefficients[1] / coefficients[0] * 100 * (100) # % per 100 Angstroms
        print(f"Normalized slope: {slope:.2f} % per 100 Å (compare with -9.5 to -7.5 %)")

    return A_lambda_full, S_solar_interp_full
    