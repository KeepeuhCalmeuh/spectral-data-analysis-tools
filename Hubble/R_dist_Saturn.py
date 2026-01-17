import sys
import numpy as np
from astropy.io import fits
from astropy.time import Time
import astropy.units as u
from astroquery.jplhorizons import Horizons

# --- Global Constants ---
# Equatorial radius of Saturn (Rs) for conversion
RADIUS_SATURN = 60268.0 * u.km
# Central body ID (Saturn) for JPL Horizons
SATURN_ID = '699'
# Observer ID (Hubble Space Telescope) for JPL Horizons
HST_OBSERVER_ID = '500@399'  # Hubble from Earth's barycenter

def read_fits_header_data(fits_file_path):
    """
    Reads the FITS header to extract necessary keywords for calculations.

    Args:
        fits_file_path (str): Path to the FITS file.

    Returns:
        dict: Dictionary containing extracted header data.
    """
    try:
        with fits.open(fits_file_path) as hdul:
            header = hdul[0].header
            data = {
                'EXPSTART': header['EXPSTART'],  # Modified Julian Date (MJD)
                'X_OFFSET': header['X_OFFSET'],  # X offset in arcseconds
                'Y_OFFSET': header['Y_OFFSET'],  # Y offset in arcseconds
                'TARGNAME': header.get('TARGNAME', 'UNKNOWN')  # Target name
            }
            return data
    except FileNotFoundError:
        print(f"Error: FITS file '{fits_file_path}' not found.")
        sys.exit(1)
    except KeyError as e:
        print(f"Error: Missing FITS header keyword: {e}. The file may be corrupted or incomplete.")
        sys.exit(1)

def get_target_distance_to_planet(mjd_time, target_id=SATURN_ID, observer_id=HST_OBSERVER_ID):
    """
    Queries JPL Horizons to get the distance from the observer to the central body.

    Args:
        mjd_time (float): Observation time in Modified Julian Date (MJD).
        target_id (str): Target body ID (default: Saturn).
        observer_id (str): Observer ID (default: Hubble).

    Returns:
        astropy.units.Quantity: Distance in kilometers.
    """
    try:
        print("-> Querying JPL Horizons for Hubble-Saturn distance...")
        time_jd = Time(mjd_time, format='mjd').jd
        horizons = Horizons(id=target_id, location=observer_id, epochs=time_jd)
        eph = horizons.ephemerides(quantities='r')
        dist_saturn_au = eph['r'][0] * u.au
        dist_saturn_km = dist_saturn_au.to(u.km)
        print(f"-> HST-Saturn distance (D): {dist_saturn_km:.2e}")
        return dist_saturn_km
    except Exception as e:
        print(f"❌ Error querying JPL Horizons: {e}")
        print("-> Using fallback average value (1.27e9 km).")
        return 1.27e9 * u.km

def calculate_physical_distance(offsets, distance_D):
    """
    Calculates the projected physical distance (d) from angular offsets and distance D.

    Args:
        offsets (dict): Dictionary with 'X_OFFSET' and 'Y_OFFSET' in arcseconds.
        distance_D (astropy.units.Quantity): Distance to the central body in kilometers.

    Returns:
        tuple: Physical distance in kilometers and in Saturn radii (Rs).
    """
    x_offset = offsets['X_OFFSET'] * u.arcsec
    y_offset = offsets['Y_OFFSET'] * u.arcsec
    delta_alpha = np.sqrt(x_offset**2 + y_offset**2)
    print(f"-> Total Angular Offset (Δα): {delta_alpha.to(u.arcsec):.4f}")
    distance_physique_km = distance_D * np.tan(delta_alpha.to(u.rad))
    distance_rs = distance_physique_km / RADIUS_SATURN
    return distance_physique_km, distance_rs

def main():
    fits_file = "HST/04-10-1996/y3hka201t_c1f_recal.fits"
    print(f"--- Analyzing FITS file: {fits_file} ---")
    header_data = read_fits_header_data(fits_file)
    mjd_time = header_data['EXPSTART']
    offsets = {'X_OFFSET': header_data['X_OFFSET'], 'Y_OFFSET': header_data['Y_OFFSET']}
    print(f"Target: {header_data['TARGNAME'].strip()}")
    print(f"Observation Time (MJD): {mjd_time}")
    print(f"Telescope Offsets (arcsec): X={offsets['X_OFFSET']}, Y={offsets['Y_OFFSET']}")
    distance_D = get_target_distance_to_planet(mjd_time)
    distance_km, distance_rs = calculate_physical_distance(offsets, distance_D)
    print("\n--- FINAL RESULTS ---")
    print(f"**Physical distance to Saturn's center:** {distance_km:.0f} km")
    print(f"**Distance in Saturn Radii (Rs):** {distance_rs:.2f}")
    if distance_rs.value > 1.0:
        print("\nThe target is outside Saturn, consistent with a region near Enceladus (~4 Rs).")
    else:
        print("\nThe target is within Saturn's atmosphere. Check the offset interpretation.")

if __name__ == "__main__":
    main()