"""spec_fit — stellar spectrum fitting utilities.

Build interpolated model grids from spectral model files and fit observed
spectra with an MCMC sampler (continuum matching + radial velocity).

Modules
-------
- ``utils``       : small helpers (redshift from radial velocity).
- ``make_model``  : assemble a model grid FITS from per-model flux files.
- ``read_model``  : read a model-grid FITS and build an interpolable grid.
- ``process``     : continuum fitting and MCMC spectral fitting.

The public names are re-exported here for convenience, but each submodule can
also be imported directly, e.g. ``from process import run_mcmc``.
"""

from .utils import vrad_to_z
from .read_model import read_model, build_all_grid
from .make_model import make_model
from .process import fit_continuum, run_mcmc, model_interp

__all__ = [
    "vrad_to_z",
    "read_model",
    "build_all_grid",
    "make_model",
    "fit_continuum",
    "run_mcmc",
    "model_interp",
]

__version__ = "0.1.0"