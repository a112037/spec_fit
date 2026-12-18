import os
import numpy as np
from astropy.io import fits
from astropy.table import Table, unique
import matplotlib.pyplot as plt

from spec_fit.model import read_model, build_all_grid 
from spec_fit.fitting import fit_continuum, prepare_mcmc, run_mcmc


def read_obs_spec(path:str):
    data = np.loadtxt(path)
    return data[:, 0], data[:, 1], data[:, 2]

if __name__ == "__main__":

    os.makedirs("fig", exist_ok=True)
    mdl, ref_tab = read_model("/Users/kai/Desktop/package/spec_fit/example/mdl_phoenix_normalized.fits")
    mdl_wave, grid_interpolator = build_all_grid(mdl, ref_tab)
    mdls = (mdl_wave, grid_interpolator)

    mcmc_param, init_param, lower, upper = prepare_mcmc(grid_interpolator, mcmc_args={"max_iter": 5000})
    mcmcs = (mcmc_param, init_param, lower, upper)
    
    spec_folder = "/Users/kai/Desktop/package/spec_fit/example/MUSE_Library_Ivanov2019/MuseSpecLibTxt_Margin_10pixels_deleted"
    spec_list = os.listdir(spec_folder)
    
    for spec in spec_list:
        if spec[0] == '.':
            continue
            
        obs_wave, obs_flux, obs_flux_err = read_obs_spec(os.path.join(spec_folder, spec))
        obss = (obs_wave, obs_flux, obs_flux_err)
        
        continuum = fit_continuum(obss, poly_deg=5)

        param, err, fit, fig, info = run_mcmc(
        obss, continuum, *mdls, *mcmcs,
        plot=True, param_names=None
        )
        
        fig.savefig(f"fig/{spec.rsplit('.')[0]}_corner.pdf", dpi=500) 

        plt.figure(figsize=(10, 6))
        plt.style.use(["science", "nature"])
        plt.plot(obss[0], obss[1], label="obs.")
        plt.plot(obss[0], fit, label="fit")
        plt.savefig(f"fig/{spec.rsplit('.')[0]}_fit.pdf", dpi=500)
        plt.close("all")

        print(spec, info["convergence"])
        

"""
test fitting methods:
    1. gridInterp -> fit continuum = (obs/mdl) -> mdl*continuum
    
===========================
    implement:
        fix parameter, change likelihood funcion.
===========================
"""

