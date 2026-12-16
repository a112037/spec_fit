import numpy as np
import astropy.constants as const


def vrad_to_z(v):
    """ Calculate redshift from radial velocity """
    C = const.c.to_value("km/s")
    return np.sqrt( (1 + v/C) / (1 - v/C) ) - 1