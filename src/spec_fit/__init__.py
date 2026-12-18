"""spec_fit — stellar spectrum fitting utilities.

Build interpolated model grids from spectral model files and fit observed
spectra with an MCMC sampler (continuum matching + radial velocity).

Modules
-------
- ``utils``   : small helpers (redshift from radial velocity).
- ``model``   : build a model-grid FITS from per-model flux files, read a
  model-grid FITS and build an interpolable grid.
- ``fitting`` : continuum fitting and MCMC spectral fitting.

The public names are re-exported here for convenience, but each submodule can
also be imported directly, e.g. ``from spec_fit.fitting import run_mcmc``.
"""

from .utils import vrad_to_z
from .model import make_model, read_model, build_all_grid
from .fitting import fit_continuum, model_interp, run_mcmc

__all__ = [
    "vrad_to_z",
    "make_model",
    "read_model",
    "build_all_grid",
    "fit_continuum",
    "model_interp",
    "run_mcmc",
]

__version__ = "0.1.0"