import numpy as np
from scipy.interpolate import interp1d
import matplotlib.patches as patches

# --- Constants ---
REF_SOLAR_SPECTRUM_FILE = "HST/sol_hires_for_2004112.dat"  # Reference file for the solar spectrum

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
                # Parse wavelength (nm) and flux, convert nm to Angstroms
                wavelength = float(line[0:8]) * 10  # nm -> Angstrom
                flux = float(line[8:19])
                result.append((wavelength, flux))
            except (ValueError, IndexError):
                continue
    return result

def get_solar_spectrum():
    """
    Returns the solar spectrum in Angstroms and erg/cm²/s/Angstrom.

    Returns:
        tuple: Arrays of wavelengths and fluxes.
    """
    data_list = read_wavelength_flux(REF_SOLAR_SPECTRUM_FILE)
    wavelength_sol = np.array([d[0] for d in data_list])
    flux_sol = np.array([d[1] for d in data_list])
    return wavelength_sol, flux_sol

def get_solar_scaling_coefficient(observed_flux, observed_wavelength, 
                                  solar_flux_ref, solar_wavelength_ref,
                                  fit_range_angstroms=None):
    """
    Calculates the scaling coefficient (alpha) to adjust the reference solar spectrum
    to the observed spectrum.

    Args:
        observed_flux (np.ndarray): Measured flux.
        observed_wavelength (np.ndarray): Corresponding wavelengths.
        solar_flux_ref (np.ndarray): Reference solar spectrum flux.
        solar_wavelength_ref (np.ndarray): Reference solar spectrum wavelengths.
        fit_range_angstroms (tuple, optional): Wavelength range for the fit calculation.

    Returns:
        float: Scaling coefficient alpha.
        np.ndarray: Interpolated reference solar spectrum.
    """
    f_interp = interp1d(solar_wavelength_ref, solar_flux_ref, kind='linear', bounds_error=False, fill_value=0)
    S_solar_interp = f_interp(observed_wavelength)

    if fit_range_angstroms is not None:
        lambda_min, lambda_max = fit_range_angstroms
        mask_calc = (observed_wavelength >= lambda_min) & (observed_wavelength <= lambda_max)
        S_obs_calc = observed_flux[mask_calc]
        S_solar_calc = S_solar_interp[mask_calc]
    else:
        S_obs_calc = observed_flux
        S_solar_calc = S_solar_interp

    if len(S_obs_calc) == 0:
        print("Warning: Fit range is empty. Returning alpha = 0.")
        return 0.0, S_solar_interp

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
    if continuum_windows:
        continuum_fluxes = [flux[(wavelengths >= start) & (wavelengths <= end)] for start, end in continuum_windows]
        continuum_level = np.mean([np.mean(c) for c in continuum_fluxes if len(c) > 0]) if continuum_fluxes else 0.0
    else:
        continuum_level = 0.0

    line_mask = (wavelengths >= line_start) & (wavelengths <= line_end)
    line_flux = flux[line_mask] - continuum_level
    line_wavelengths = wavelengths[line_mask]

    if len(line_wavelengths) < 2:
        print("Not enough points in the line range for integration.")
        return 0.0

    return np.trapz(line_flux, line_wavelengths)

def flux_to_rayleigh_per_angstrom(flux_in_erg_cm2_s_A, wavelengths_in_angstrom, theta1_arcsec, theta2_arcsec):
    """
    Converts spectral flux (erg/cm²/s/Å) to spectral radiance (Rayleigh/Å).

    Args:
        flux_in_erg_cm2_s_A (np.ndarray): Observed spectral flux.
        wavelengths_in_angstrom (np.ndarray): Corresponding wavelengths.
        theta1_arcsec (float): Aperture dimension 1 (arcsec).
        theta2_arcsec (float): Aperture dimension 2 (arcsec).

    Returns:
        np.ndarray: Spectral radiance (Rayleigh/Å).
    """
    h = 6.62607015e-27  # Planck's constant (erg*s)
    c = 2.99792458e10  # Speed of light (cm/s)
    RAYLEIGH_FACTOR = (4.0 * np.pi) / 1e6

    rad_per_arcsec = (np.pi / 180.0) / 3600.0
    Omega_in_sr = (theta1_arcsec * rad_per_arcsec) * (theta2_arcsec * rad_per_arcsec)

    wavelengths_in_cm = wavelengths_in_angstrom * 1e-8
    energy_photon_per_A = h * c / wavelengths_in_cm
    photon_flux_per_angstrom = flux_in_erg_cm2_s_A / energy_photon_per_A

    return RAYLEIGH_FACTOR * (photon_flux_per_angstrom / Omega_in_sr)

def get_solar_scaling_coefficient_poly(observed_flux, observed_wavelength, 
                                       solar_flux_ref, solar_wavelength_ref,
                                       fit_ranges_angstroms, n=1, delta_lambda_shift=0):
    """
    Calculates the polynomial scaling factor A_lambda using least squares.

    Args:
        fit_ranges_angstroms (list): List of tuples [(min1, max1), (min2, max2), ...] for fitting.
        n (int): Degree of the polynomial for A_lambda.
        delta_lambda_shift (float): Wavelength shift to apply to the solar spectrum.

    Returns:
        tuple: (A_lambda_full, S_solar_interp) - the scaling factor A_lambda for all observed wavelengths
               and the interpolated solar spectrum.
    """
    lambda_0 = 2990.0
    solar_wavelength_ref_shifted = solar_wavelength_ref + delta_lambda_shift
    f_interp = interp1d(solar_wavelength_ref_shifted, solar_flux_ref, kind='linear', bounds_error=False, fill_value=0)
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

    X = np.vstack([(lambda_calc ** k) * S_solar_calc for k in range(n + 1)]).T
    coefficients, *_ = np.linalg.lstsq(X, S_obs_calc, rcond=None)

    lambda_full = observed_wavelength - lambda_0
    A_lambda_full = np.polynomial.polynomial.polyval(lambda_full, coefficients)

    return A_lambda_full, S_solar_interp_full

def process_region(ax, data, x_range, y_range, color, label_name=None, label_show=True):
    """
    Processes a rectangular region in the data and annotates it on the plot.

    Args:
        ax (matplotlib.axes.Axes): The plot axis.
        data (np.ndarray): 2D data array.
        x_range (tuple): X-coordinate range (min, max).
        y_range (tuple): Y-coordinate range (min, max).
        color (str): Color for the rectangle and label.
        label_name (str, optional): Label for the region.
        label_show (bool, optional): Whether to display the label.

    Returns:
        float: Mean value of the region.
    """
    x1, x2 = min(x_range), max(x_range)
    y1, y2 = min(y_range), max(y_range)
    region_data = data[y1:y2+1, x1:x2+1]
    mean_val = np.mean(region_data)

    rect = patches.Rectangle((x1 - 0.5, y1 - 0.5), x2 - x1 + 1, y2 - y1 + 1, 
                              linewidth=1.5, edgecolor=color, facecolor='none')
    ax.add_patch(rect)

    if label_name and label_show:
        ax.text(x1, y2 + 1, f"{label_name}: {mean_val:.3e}", 
                color=color, fontsize=9, fontweight='bold',
                bbox=dict(facecolor='black', alpha=0.5, edgecolor='none', pad=1))

    return mean_val

def scale_factor(x1, y1, x2, y2, kind="linear"):
    """
    Calculates the scaling factor between two similar spectra.

    Args:
        x1, y1 (array-like): Reference spectrum axis and values.
        x2, y2 (array-like): Comparison spectrum axis and values.
        kind (str): Interpolation type (e.g., 'linear', 'cubic').

    Returns:
        float: Scaling factor such that y2 ≈ a * y1.
    """
    xmin, xmax = max(np.min(x1), np.min(x2)), min(np.max(x1), np.max(x2))
    mask1, mask2 = (x1 >= xmin) & (x1 <= xmax), (x2 >= xmin) & (x2 <= xmax)
    x1c, y1c = x1[mask1], y1[mask1]
    x2c, y2c = x2[mask2], y2[mask2]

    interp = interp1d(x2c, y2c, kind=kind, bounds_error=False, fill_value=np.nan)
    y2_interp = interp(x1c)

    valid = ~np.isnan(y2_interp)
    y1c, y2_interp = y1c[valid], y2_interp[valid]

    return np.dot(y1c, y2_interp) / np.dot(y1c, y1c)
