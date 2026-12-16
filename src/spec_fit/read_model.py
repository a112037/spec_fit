import numpy as np
from astropy.io import fits
from astropy.table import Table, unique
from scipy.interpolate import RegularGridInterpolator

def read_model(path:str):
    """
        Read models from `.fits` file.
        - Parameters:
            - path: the path to model file
        - Returns:
            - model: the first row is wavelength, others are model flux
            - ref: the reference table containing information of models
    """
    hdu = fits.open(path)
    mdl = hdu[0].data
    ref = Table(hdu[1].data)
    return mdl, ref

def build_all_grid(mdl, ref:Table):
    """
        Build a grid and corresponging model fluxes given the model and its reference table.
        The grid and model fluxes are used for `scipy.interpolate.RegularGridInterpolator()`.
        - Returns:
            - wavelength: the wavelength grid of the model
            - flux: the values, used as "values" in `RegularGridInterpolator()`
            - grid: the grid, used as "points" in `RegularGridInterpolator()`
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

    wave = mdl[0]
    flux = flux.reshape([*shape_orig[1:], mdl.shape[-1]])
    grid = param

    return wave, flux, grid


if __name__ == "__main__":
    pass