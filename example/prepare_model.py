import numpy as np
from astropy.io import fits
from func.make_model import make_model

def read_txt(path:str):
    """
        Read wavelength grid from text file.
        - Parameters:
            - path: the path to the text file
        - Returns:
            out: the data 
    """
    out = np.loadtxt(path)
    return out

def read_fits(path:str):
    hdu = fits.open(path)
    return hdu[0].data
if __name__ == "__main__":

    make_model(
        file_func=read_fits,
        mdl_wavelength_path="/Volumes/X9 Pro/Spectrum_grid/WAVE_PHOENIX-ACES-AGSS-COND-2011.fits", 
        mdl_flux_folder="/Volumes/X9 Pro/Spectrum_grid/grid", 
        output_path="/Users/kai/Desktop/mdl_phoenix.fits",
        param_name=["Teff", "logg", "FeH"],
        param_loc=[[4, 8], [10, 13], [14, 17]],
        # param_code=[['M', '-'], ['P', '+'], ['S', '0.0'], ['A', '0.4']],
        wavelength_range=[4000, 10000], 
        resample_spacing=0.1, 
        convol_kernel=0.5, 
        normalize_degree=None
    )
    
    # make_model(
    #     file_func=read_txt,
    #     mdl_wavelength_path="/Users/kai/Desktop/munari_10A/disp10A/LAMBDA_D10.DAT", 
    #     mdl_flux_folder="/Users/kai/Desktop/munari_10A/disp10A/tidy", 
    #     output_path="/Users/kai/Desktop/munari_10A/disp10A/mdl_normalize_new.fits",
    #     param_name=["Teff", "logg", "metal", "vrot", "alpha"],
    #     param_loc=[[2, 6], [8, 9], [10, 12], [14, 16], [19, 19]],
    #     param_code=[['M', '-'], ['P', '+'], ['S', '0.0'], ['A', '0.4']],
    #     wavelength_range=[3000, 9000], 
    #     resample_spacing=None, 
    #     convol_kernel=None, 
    #     normalize_degree=5
    # )