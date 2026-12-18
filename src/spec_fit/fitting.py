import corner
import emcee
import numpy as np
import scienceplots
import matplotlib.pyplot as plt

import astropy.constants as const
from scipy.interpolate import RegularGridInterpolator, interp1d

from .utils import vrad_to_z



# ========== calculations ==========
def _log_likelihood(y, y_err, y_hat):   
    return -0.5 * np.nansum( ((y - y_hat)/y_err) ** 2 + np.log(2 * np.pi * y_err **2) )

def _chi_square(y, y_hat):
    return np.nansum( (y-y_hat)**2 / y_hat )
# ===================================


# ========== visualization ==========
def _corner_plot(samples, ndim:int, param_names:None|list[str]=None):

    if param_names == None:
        param_names = [f"param {i+1}" for i in range(ndim)]
        param_names[-1] = r"$v_\text{rad}$"
        
    #------------ plot data ------------    
    plt.style.use(["science", "nature"])
    fig = corner.corner(samples, 
        color="tab:blue",
        plot_datapoints=False, 
        fill_contours=True, 
        smooth=1, 
        # levels= [.3, .6, .9],
        show_titles=False, 
        labels=param_names,
       hist_kwargs={"histtype": "bar",
           "edgecolor": 'black', 
           "linewidth": .5},
       contour_kwargs={"colors": "none"}, 
    )
    #------------------------------------------------
    
    #------------ adjust axis ticks ------------
    for ax in fig.get_axes():
        ax.tick_params(axis="both", labelsize=5)
        # ax.tick_params(axis="y", labelrotation=0)
        
        ax.tick_params(pad=1)
        ax.xaxis.labelpad=10  # default ~4–10
        ax.yaxis.labelpad=10
        try:
            ax.get_xaxis().get_major_formatter().set_useOffset(False)
        except:
            pass
        try:
            ax.get_yaxis().get_major_formatter().set_useOffset(False)
        except:
            pass
    #------------------------------------------------
    
    #------------- final adjust -------------
    fig.set_size_inches(ndim, ndim) 
    plt.tight_layout()    
    plt.subplots_adjust(wspace=0.2, hspace = 0.2) 
    #---------------------------------------
    
    return fig
# ==================================================

# ========== fitting ==========
def prepare_mcmc(grid_interpolator:RegularGridInterpolator, mcmc_args:None|dict=None):
    """
        - Parameters:
            - grid_interpolator = ``RegularGridInterpolator`` object.
            - mcmc_args: parameters for MCMC, default is 
                        `{"tau":50, "nwalker":10, "nburnin":1000, "max_iter":5000}`.
            
        - Recommendations for `mcmc_args`:
            - tau: 50 -- 100
            - nwalker: number_of_parameter * 2 -- 10
            - nburnin: 1000 -- 5000
            - max_iter: 5000 -- 20000

        - Returns:
            - mcmc_param: {"tau", "ndim", "nwalker", "nburnin", "max_iter"}
            - init_param: initial parameters for the model sampler.
            - lower: lower bounds of parameters.
            - upper: upper bounds of parameters.
    """
    
    # set up mcmc sampler
    mcmc_param = {"tau": 50, "ndim": len(grid_interpolator.grid)+1, # len(mdl[2])+1
        "nwalker": 4*(len(grid_interpolator.grid)+1), "nburnin":1000, "max_iter":5000}
    if mcmc_args != None:
        for key in mcmc_args:
            mcmc_param[key] = mcmc_args[key]

    # propose initial param
    zpoint = np.hstack( ([np.median(g) for g in grid_interpolator.grid], [0]) )   # param + v_rad
    intvl = [max(g)-min(g) for g in grid_interpolator.grid]
    init_param = np.zeros(shape=(mcmc_param["nwalker"], mcmc_param["ndim"]))
    for i in range(mcmc_param["nwalker"]):
        random = np.hstack( (0.01 * np.random.randn(len(intvl)) * intvl, [10 * np.random.randn()]) )
        init_param[i] = zpoint + random

    # upper and lower bounds
    lower = np.array([np.min(g) for g in grid_interpolator.grid])
    upper = np.array([np.max(g) for g in grid_interpolator.grid])

    return mcmc_param, init_param, lower, upper

def fit_continuum(obss, poly_deg:int=5):
    """
        Fit continuum of the observed spectrum.
        - Parameters:
            - obss = (obs_wave, obs_flux, obs_flux_err)
            - poly_deg: The degree of the polynomial fit.
        - Returns:
            - continuum
    """
    c =  np.polyfit(obss[0], obss[1], deg=poly_deg, w=1/obss[2])
    poly = np.poly1d(c)
    return poly(obss[0])

def model_interp(theta, obss:tuple, mdl_wave, grid_interpolator:RegularGridInterpolator, continuum:list|np.ndarray):
    """
        Interpolate model spectrum of the given parameters from the model grid and the observed spectrum.
        - Parameters:
            - theta: sampled parameters, model parameters + radial velocity
            - obss = (obs_wave, obs_flux, obs_flux_err)
            - mdls = (mdl_wave, mdl_flux, mdl_grid)
            - continuum: fitted polynomial of obss
        - Returns:
            - mdl_interp_flux: the interpolated model spectrum flux.
    """
    
    param, vrad = theta[:-1], theta[-1]
    mdl_interp_flux = grid_interpolator(param)[0]
    # if not good: return -np.inf
    
    # redshift the model by the vrad
    mdl_wave_shift = mdl_wave * (1 + vrad_to_z(vrad))
    
    interp = interp1d(mdl_wave_shift, mdl_interp_flux, kind='linear', bounds_error=False)
    mdl_interp_flux = interp(obss[0])
    
    # match continuum
    mdl_interp_flux *= continuum
    
    return mdl_interp_flux

def _ln_prob(theta, obss:tuple, mdl_wave, grid_interpolator:RegularGridInterpolator, 
            continuum:list|np.ndarray, bounds:list):
    """
        - Parameters:
            - theta: sampled parameters
            - obss = (obs_wave, obs_flux, obs_flux_err)
            - mdl_wave: wavelength grid of model. 
            - grid_interpolator: ``RegularGridInterpolator`` object.
            - continuum: fitted polynomial of obss
            - bounds: boundaries for parameters (exclude v_rad). 
                    `bounds=([lowers], [uppers])`
        - Returns:
            - log_likelihood: the likelihood of the given parameters (theta)
    """

    if np.any((theta[:-1] < bounds[0]) | (theta[:-1] > bounds[1])) | (np.abs(theta[-1]) >= const.c.to_value("km/s")):
        return -np.inf
        
    mdl_interp_flux = model_interp(theta, obss, mdl_wave, grid_interpolator, continuum)
    
    if np.any(mdl_interp_flux == -np.inf):
        return -np.inf
        
    return _log_likelihood(obss[1], obss[2], mdl_interp_flux)

def run_mcmc(obss, continuum, 
    mdl_wave, grid_interpolator:RegularGridInterpolator, 
    mcmc_param, init_param, lower, upper, 
    plot:bool=False, param_names:list[str]|None=None):
    """
        Run MCMC sampling given the observed spectrum and a model grid. \\
        In addition to the model parameters, 
        this function also sample the radial velocity as the last-returned parameter. 
        - Parameters:
            - obss = (obs_wave, obs_flux, obs_flux_err)
            - continuum: fitted polynomial of obss
            - mdl_wave: wavelength grid of model.
            - grid_interpolator: ``RegularGridInterpolator`` object.
            - plot: plot corner plot or not.
            - param_names: the parameter names used in the corner plot, one may use LaTeX syntax. 
                            Default is `["param 1", "param 2", ...]`
            
        - Returns:
            - param: the parameters with highest probability
            - err: the standard deviation of samples
            - best_fit: the spectrum of the highest-probablity parameters
            - fig: `matplotlib.pyplot.figure`, if required, otherwise `None`
            - info: `dict`. information containing `{"chi2", "dof", "convergence"}`
    """

    sampler = emcee.EnsembleSampler(mcmc_param["nwalker"], mcmc_param["ndim"], _ln_prob, 
        args=(obss, mdl_wave, grid_interpolator, continuum, (lower, upper)))

    # ========== Burn-in stage ==========
    init_param, _, _ = sampler.run_mcmc(init_param, mcmc_param["nburnin"])
    sampler.reset()
    # ===================================

    # ========== Main stage ==========
    index = 0
    tau = 0
    converged = False
    autocorr = np.empty(mcmc_param["max_iter"])
    old_tau = np.inf

    for sample in sampler.sample(init_param, iterations=mcmc_param["max_iter"]):
        if sampler.iteration % 100:
            continue

        tau = sampler.get_autocorr_time(tol=0)
        autocorr[index] = np.mean(tau)
        index += 1

        # Check convergence
        converged = np.all(tau * mcmc_param["tau"] < sampler.iteration)
        converged &= np.all(np.abs(old_tau - tau) / tau < 0.05)
        old_tau = tau
        if converged:
            break
    # ===================================


    # ========== collect data ==========
    samples = sampler.flatchain
    theta_max  = samples[np.argmax(sampler.flatlnprobability)]
    param = theta_max.copy()
    err = np.std(samples, axis=0)
    best_fit = model_interp(param, obss, mdl_wave, grid_interpolator, continuum)

    info = {"chi2":0, "dof": 0, "convergence": False}
    info.update(mcmc_param)
    if converged:
        info["convergence"] = True
    info["chi2"] = _chi_square(obss[1], best_fit)
    info["dof"] = len(obss[1]) - (len(grid_interpolator.grid) + 1)

    fig = None
    if plot:
        fig = _corner_plot(samples, len(grid_interpolator.grid)+1, param_names)
    # ==================================================
    
    return param, err, best_fit, fig, info

# ========================================

"""
    mdls = (mdl_wave, mdl_flux, mdl_grid)
    obss = (obs_wave, obs_flux, obs_flux_err)
    ============================
    to do:
        allow adjust likelihood function.
        allow fixed parameters.
"""
if __name__ == "__main__":
    pass