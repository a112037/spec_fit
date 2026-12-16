import os
import numpy as np
from astropy.io import fits
from astropy.table import Table, unique
import matplotlib.pyplot as plt

from func.read_model import read_model, build_all_grid
from func.process import fit_continuum, run_mcmc

def _build_min_grid(mdl, ref:Table, param:list):

    tab = Table(ref.copy())
    grid = np.empty(shape=(len(param), 2))
    flux = np.empty(shape=(2**len(param), mdl.shape[-1]))
    outside = False

    for p in range(len(param)):
        col = tab.colnames[p+1]
        try:
            lo = tab[col][tab[col] <= param[p]]
            lo = lo[np.argmin(np.abs(lo - param[p]))]
        except:
            outside = True

        try:
            hi = tab[col][tab[col] >= param[p]]
            hi = hi[np.argmin(np.abs(hi - param[p]))]
        except:
            outside = True

        if outside:
            return grid, flux, outside
        grid[p] = [lo, hi]
        tab = tab[(tab[col] == lo) | (tab[col] == hi)]


    mesh = np.array(np.meshgrid(*grid))
    mesh = mesh.T
    shape_orig = list(mesh.shape)
    mesh = mesh.reshape(2**len(param), len(param))
    for m in range(len(mesh)):
        temp = Table(tab.copy())
        uu = Table(tab.copy())
        for p in range(len(mesh[m])):
            col = temp.colnames[p+1]
            temp = temp[(temp[col] == mesh[m][p])]
        try:
            flux[m] = mdl[temp["id"]]   # usually the model is not a complete grid, i.e., it contains holes.
        except:
            pass

    grid = mesh.reshape(shape_orig)
    shape_orig[-1] = mdl.shape[-1]
    flux = flux.reshape(shape_orig)
    return grid, flux, outside


def read_obs_spec(path:str):
    data = np.loadtxt(path)
    return data[:, 0], data[:, 1], data[:, 2]

if __name__ == "__main__":
    
    mdl, ref_tab = read_model("/Users/kai/Desktop/mdl_phoenix.fits")
    mdl_wave, mdl_flux, mdl_grid = build_all_grid(mdl, ref_tab)
    mdls = (mdl_wave, mdl_flux, mdl_grid)

    spec_folder = "/Users/kai/Desktop/spec_fit/MUSE_Library_Ivanov_etal_2019/MuseSpecLibTxt_Margin_10pixels_deleted"
    spec_list = os.listdir(spec_folder)
    
    for spec in spec_list:
        if spec[0] == '.':
            continue
            
        obs_wave, obs_flux, obs_flux_err = read_obs_spec(os.path.join(spec_folder, spec))
        obss = (obs_wave, obs_flux, obs_flux_err)
        
        continuum = fit_continuum(obss, poly_deg=5)
        param, err, fit, fig, info = run_mcmc(
        obss, mdls, continuum, 
        plot=True, param_names=None, 
        mcmc_args={"max_iter": 5000},
        # likelihood_func=None, *fix_param
        )
        fig.savefig(f"fig/{spec.rsplit('.')[0]}_corner.pdf", dpi=500)

        plt.figure(figsize=(10, 6))
        plt.style.use(["science", "nature"])
        plt.plot(obss[0], obss[1], label="obs.")
        plt.plot(obss[0], fit, label="fit")
        plt.savefig(f"fig/{spec.rsplit('.')[0]}_fit.pdf", dpi=500)
        print(spec, info["convergence"])
        

"""
test fitting methods:
    1. gridInterp -> fit continuum = (obs/mdl) -> mdl*continuum
    
===========================
    implement:
        fix parameter, change likelihood funcion.
===========================
"""

