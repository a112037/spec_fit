import os
import warnings

import numpy as np
from astropy.convolution import convolve, Gaussian1DKernel
from astropy.io import fits
from astropy.table import Table, unique
from collections.abc import Callable
from scipy.interpolate import RegularGridInterpolator



# ============ Notes ============
# All wavelength units are in Angstrom
# ====================================


warnings.filterwarnings("ignore")

# ====================================
#           Make Model
# ====================================

def read_model_param(name:str, pos:list[list]):
    """
        Read model parameters from the file name.
        - Parameters:
            - name: file name
            - pos: the location (digit) of each col (1-based)
        - Returns:
            - param: the read parameters
        - Example:
            file "XXXYYYZZZ.txt", 
            cols = [X, Y, Z]
            pos = [[1:3], [4:6], [7:9]]
    """
    param = []
    for i in range(len(pos)):
        param.append(name[pos[i][0]-1 : pos[i][1]])
    return param

def modify_param(param:list, code:list[list]):
    new_param = param.copy()
    for c in code:
        for i in range(len(new_param)):
            if c[0] in new_param[i]:
                new_param[i] = new_param[i].replace(c[0], c[-1])
    return new_param
    
def build_table(param_names:list):
    """
        Build reference table.
        - Parameters:
            - param_name: name of parameters, used for column names
        - Return:
            tab: an astropy.Table
    """
    name = ["id", *param_names]
    dtype = [float for _ in range(len(name))]
    dtype[0] = int
    tab = Table(names=name, dtype=dtype)
    return tab

def slice_wavelength(w, f, w_range):
    """
        Cut out the model spectrum within the desired range.
        - Parameters:
            - w: wavelength grid
            - f: flux
            - w_range: cutted wavelength range
        - Returns:
            - new_x: cutted wavelength grid
            - new_f: cutted flux
    """
    idx = np.where((w >= w_range[0]) & (w <= w_range[-1]))
    new_w = w[idx]
    new_f = f[idx]
    return np.array(new_w), np.array(new_f)

def convolve_model(w, f, kernel_std:float=1):
    """
        Convolve the model spectrum.
        - Parameters:
            - w: wavelength grid
            - f: flux
            - kernel_std: kernel size (standard deviation) in Angstrom
        - Returns:
            - new_f: convolved flux
    """
    w_std = np.median(np.diff(w)) / ( 2*np.sqrt(2*np.log(2)) )
    ratio = kernel_std / w_std
    new_f = convolve(f, Gaussian1DKernel(stddev=ratio), boundary="extend", nan_treatment="interpolate")

    return new_f

def normalize_model(w, f, deg:int=5):
    """
        Normalize the model, by fitting a polynomial and divide.
        - Parameters:
            - w: wavelength grid
            - f: flux
            - degree: degree of polynomial
        - Returns:
            - new_f: normalized model
    """
    param = np.polyfit(w, f, deg)
    poly = np.poly1d(param)
    new_f = f / poly(w)
    return new_f

def resample_wavelength(w, w_spacing):
    """
        Resample the wavelength grid given the desired wavelength spacing.
        - Parameters:
            - w: wavelength
            - w_spacing: wavelength spacing
        - Returns:
            new_w: respamled wavelength
            idx: the location of new_w in w, used for resample models
    """
    dis = np.median(np.diff(w))
    if dis >= w_spacing:
        new_w =  w
        idx = [i for i in range(len(w))]
    else:
        rate = int(np.floor(w_spacing/dis))
        idx = [i for i in range(0, len(w), rate)]
        new_w = w[idx]
    return new_w, idx
    
def resample_model(f, idx):
    """
        Resample the model to as the wavelength grid.
        - Parameters:
            - f: model flux 
            - idx: indices obtained in `resample_wavelength()`
        - Returns:
            new_f: respamled model flux
    """
    new_f = f[idx]
    return new_f

def write_fits_file(path:str, img, tab:Table, 
    resample_spacing:None|float=None, convol_kernel:None|float=None,normalize_degree:None|int=None):

    hdu = fits.HDUList([fits.PrimaryHDU(img), fits.BinTableHDU(tab)])

    hdr = hdu[0].header
    hdr["wav_spac"] = (resample_spacing, "model resampled with wavelength spacing of AA")
    hdr["conv_ker"] = (convol_kernel, "convolution kernel (std) in AA")      # std = FWHM/2.355 = (wave/R)/2.355
    hdr["norm_deg"] = (normalize_degree, "degree of polynomial for normalization")
    hdu[0].header = hdr
        
    hdu.writeto(path, overwrite=True)
    return

def make_model(
    file_func:Callable,
    mdl_wavelength_path:str, 
    mdl_flux_folder:str,
    output_path:str,
    param_name:list[str],
    param_loc:list[list[int]],
    param_code:None|list[list[str]]=None,
    wavelength_range:None|list=None, 
    resample_spacing:None|float=None, 
    convol_kernel:None|float=None,
    normalize_degree:None|int=None):
    """
        - Parameters:
            - file_func: The function used to open the model files (for both wavelength and flux). It has to be defined like:

                ```
                    def file_func(path:str): -> ArrayLike(data)
                ```
                
            - mdl_wavelength_path: The path where the model wavelength file is.
            - mdl_flux_folder: The folder that contain the model flux files.
            - output_path: The path where the model file will be written to.
            - param_name: A list containing names of parameters.
            - param_loc: The location of each parameters in the file name (1-based), corresponding to `param_name`.
            - param_code: If the parameter is encoded to strings, use this to map strings to numbers.
            - wavelength_range: To slice out the model spectra (in AA).
            - resample_spacing: To resample the spectra (in AA). Not interpolating, but omit some values for saving storage.
            - convol_kernel: The Gaussian kernel size (std) for convolving the spectra (in AA). 
            - normalize_degree: The degrees of polynomials for normalizing spectra (non-negative integer).
            
        - Example: 
            
            Suppose the filename of model flux is "_TTTTT_gg.txt", where `T` and `g` are values of parameters. 
            And we want to map strings 'M' and 'P' in the filename into `-` and `+`.
            
            The function will be like: 
                
            ```
            make_model(file_func, 
                mdl_wavelength_path, mdl_flux_folder, output_path, 
                ["Teff", "logg"], [[2, 6], [8, 9]], [['M', '-'], ['P', '+']], 
                [3000, 9000], 1, 3, 5)
            ```
            
            The last sentence means that the final spectra only contain wavelength between 3000--9000 AA, 
            with wavelength spacing = 1 AA, 
            convolved by a kernel of 3 AA, 
            and normalized with 5-th polynomials.
    """
    
    output_img = []
    output_tab = build_table(param_name)
    
    raw_w = file_func(mdl_wavelength_path)
    w = raw_w.copy()
    if wavelength_range != None:
        w, _ = slice_wavelength(w, w, wavelength_range)
    if resample_spacing != None:
        w, resample_idx = resample_wavelength(w, resample_spacing)
    output_img.append(w)
   
    num = 1
    files = os.listdir(mdl_flux_folder)
    for mdl_file in files:
        try:
            # ===== make new wave and flux =====
            raw_f = file_func(os.path.join(mdl_flux_folder, mdl_file))
            w = raw_w.copy()
            f = raw_f.copy()
            # ====================

            
            # ===== process =====
            w, f = slice_wavelength(w, f, wavelength_range)
            if convol_kernel != None:
                f = convolve_model(w, f, convol_kernel)
            if normalize_degree != None:
                f = normalize_model(w, f, normalize_degree)
            if resample_spacing != None:
                f = resample_model(f, resample_idx)
            # ====================

            # ===== collect =====
            params = read_model_param(mdl_file, param_loc)
            if param_code != None:
                params = modify_param(params, param_code)
            output_img.append(f)
            output_tab.add_row([num, *params])
            num += 1
            # ====================

        except Exception as e:
            print(e)
            
    write_fits_file(output_path, output_img, output_tab, 
        resample_spacing, convol_kernel, normalize_degree)
    return


# ====================================
#           Read Model
# ====================================

def read_model(path:str):
    """
        Read models from `.fits` file.
        - Parameters:
            - path: the path to model file
        - Returns:
            - mdl: the first row is wavelength, others are model flux
            - ref_tab: the reference table containing information of models
    """
    hdu = fits.open(path)
    mdl = hdu[0].data
    ref_tab = Table(hdu[1].data)
    return mdl, ref_tab

def build_all_grid(mdl, ref:Table):
    """
        Build a grid and corresponging model fluxes given the model and its reference table.
        The grid and model fluxes are used for `scipy.interpolate.RegularGridInterpolator()`.
        
        - Parameters:
            - mdl: the first row is wavelength, others are model flux
            - ref_tab: the reference table containing information of models

        - Returns:
            - mdl_wave: the wavelength grid of the model.
            - grid_interpolator: `RegularGridInterpolator` object.
    """
    # extract unique values
    param = []
    for col in ref.colnames[1:]:
        temp = unique(ref, keys=col)[col]
        temp.sort()
        param.append(list(temp))

    # make parameter grid
    mesh = np.array(np.meshgrid(*param, indexing="ij"))
    shape_orig = list(mesh.shape)
    mesh = np.transpose(mesh, axes=[i for i in range(1, len(param)+1)] + [0])
    mesh = mesh.reshape(-1, len(param))
    flux = np.empty(shape=(mesh.shape[0], mdl.shape[-1]))

    # obtain flux for each parameter set
    for m in range(len(mesh)):
        mask = True
        for col, value in zip(ref.colnames[1:], mesh[m]):
            mask &= (ref[col] == value)
        id = ref[mask]["id"]
        try:
            flux[m] = mdl[id]
        except:
            # usually the model is not a complete grid, i.e., it contains holes.
            pass

    mdl_wave = mdl[0]
    flux = flux.reshape([*shape_orig[1:], mdl.shape[-1]])
    grid = param
    grid_interpolator = RegularGridInterpolator(grid, flux, method="linear", bounds_error=False)
    
    return mdl_wave, grid_interpolator

if __name__ == "__main__":
    pass