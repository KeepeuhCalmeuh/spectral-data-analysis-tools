# -*- coding: utf-8 -*-
import os
import shutil
from pyraf import iraf

# ============================================================== #
#                      ENVIRONMENT SETUP                        #
# ============================================================== #
def setup_iraf(uparm_path="~/iraf27/uparm"):
    """
    Initializes the IRAF environment.

    Args:
        uparm_path (str): Path to the IRAF parameter directory.
    """
    print("Initializing IRAF ...\n")
    try:
        iraf.set(yref='')
        iraf.set(ytab='') 
        iraf.set(mtab='')
        iraf.set(uparm=uparm_path)
        iraf.stsdas()
        iraf.hst_calib()
        iraf.fos()
        iraf.graphics.stplot()
        iraf.tools()
        print("IRAF ready.\n")
    except Exception as e:
        print(f"Error during IRAF setup: {e}")

# ============================================================== #
#                        FILE UTILITIES                         #
# ============================================================== #
def move_intermediate_files(output_dir="temp_iraf"):
    """
    Moves all generated intermediate files (except *_recal.fits) to a separate directory.

    Args:
        output_dir (str): Directory to store intermediate files.
    """
    os.makedirs(output_dir, exist_ok=True)
    for f in os.listdir("."):
        if (not f.endswith("_recal.fits") and not f.endswith(".py")) and os.path.isfile(f):
            shutil.move(f, os.path.join(output_dir, f))
    print(f"Intermediate files moved to '{output_dir}/'")

# ============================================================== #
#                     FITS → GEIS CONVERSION                    #
# ============================================================== #
def fits_to_geis(file_list, output_prefix):
    """
    Converts FITS files to GEIS format.

    Args:
        file_list (list): List of FITS files to convert.
        output_prefix (str): Prefix for the output GEIS files.
    """
    print("\nConverting FITS → GEIS\n")
    for f in file_list:
        try:
            print(f"Converting {f}")
            iraf.strfits(f, output_prefix, xdim="yes", oldiraf="yes")
        except Exception as e:
            print(f"Error converting {f}: {e}")

# ============================================================== #
#                           CALIBRATION                         #
# ============================================================== #
def calibrate_fos(dataset_name):
    """
    Performs FOS calibration on the dataset.

    Args:
        dataset_name (str): Name of the dataset to calibrate.
    """
    print("\nCalibrating FOS\n")
    switches = {
        "CNT_CORR": "PERFORM",
        "OFF_CORR": "PERFORM",
        "PPC_CORR": "PERFORM",
        "BAC_CORR": "PERFORM",
        "GMF_CORR": "PERFORM",
        "SCT_CORR": "PERFORM",
        "FLT_CORR": "PERFORM",
        "SKY_CORR": "PERFORM",
        "WAV_CORR": "PERFORM",
        "FLX_CORR": "PERFORM",
        "APR_CORR": "PERFORM",
        "AIS_CORR": "PERFORM",
        "TIM_CORR": "PERFORM",
        "ERR_CORR": "PERFORM",
        "MOD_CORR": "OMIT",
    }
    try:
        header_file = f"{dataset_name}.d0h"
        for key, value in switches.items():
            iraf.hedit(images=header_file, fields=key, value=value,
                       add="yes", verify="no", show="no")
        iraf.calfos(dataset_name)
        print(f"Calibration successful for {dataset_name}")
    except Exception as e:
        print(f"Error calibrating {dataset_name}: {e}")

# ============================================================== #
#                     GEIS → FITS CONVERSION                    #
# ============================================================== #
def geis_to_fits(dataset_name, extensions=("c0h", "c1h")):
    """
    Converts GEIS files to FITS format.

    Args:
        dataset_name (str): Name of the dataset to convert.
        extensions (tuple): GEIS file extensions to convert.
    """
    print("\nConverting GEIS → FITS\n")
    for ext in extensions:
        geis_file = f"{dataset_name}.{ext}"
        fits_file = f"{dataset_name}_{ext.replace('h','f')}_recal.fits"
        try:
            print(f"Converting {geis_file} → {fits_file}")
            iraf.stwfits(geis_file, fits_file)
        except Exception as e:
            print(f"Error converting {geis_file}: {e}")

# ============================================================== #
#                      COMPLETE PIPELINE                        #
# ============================================================== #
def full_iraf_pipeline(dataset_name, fits_files):
    """
    Executes the complete IRAF pipeline: FITS → GEIS, calibration, GEIS → FITS.

    Args:
        dataset_name (str): Name of the dataset.
        fits_files (list): List of FITS files to process.
    """
    print("\n=== COMPLETE IRAF PIPELINE ===\n")
    setup_iraf()
    fits_to_geis(fits_files, dataset_name)
    calibrate_fos(dataset_name)
    geis_to_fits(dataset_name)
    move_intermediate_files()
    print("\n=== PIPELINE COMPLETED ===\n")

# ============================================================== #
#                     USAGE EXAMPLE                             #
# ============================================================== #
if __name__ == "__main__":
    #Example usage
    dataset_name = "y3hka106t"
    fits_list = [
        "Y3HKA106T/y3hka106t_d0f.fits", 
        "Y3HKA106T/y3hka106t_q0f.fits", 
        "Y3HKA106T/y3hka106t_shf.fits", 
        "Y3HKA102T/gc40945gy_r4f.fits", 
        "Y3HKA102T/ba910502y_cy7.fits", 
        "Y3HKA102T/a3d1145ly_cmg.fits", 
        "Y3HKA102T/b3m1128fy_r0f.fits", 
        "Y3HKA102T/ba31407ly_cy8.fits", 
        "Y3HKA102T/e3i09491y_cy9.fits", 
        "Y3HKA102T/i1k1312ry_r1f.fits", 
        "Y3HKA102T/e5v11576y_cy6.fits", 
        "Y3HKA102T/i1k14326y_r8f.fits", 
        "Y3HKA102T/aaj0732ay_cy1.fits", 
        "Y3HKA102T/fad1554cy_cya.fits", 
        "Y3HKA102T/i1n1816ey_cyb.fits", 
        "Y3HKA102T/i1n1816fy_cyc.fits", 
        "Y3HKA102T/i1n1816dy_cyd.fits", 
        "Y3HKA102T/b2f1259ry_r5f.fits"
    ]
    full_iraf_pipeline(dataset_name, fits_list)
