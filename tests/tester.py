import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import corner
from spec_fit.model import read_model, build_all_grid
from spec_fit.fitting import _log_likelihood

if __name__ == "__main__":
    samples = np.array([np.random.randn(10000) for _ in range(3)]).T
    fig = corner.corner(samples, color = "tab:blue",
        plot_datapoints = False, 
        fill_contours = True, smooth = 1, 
        # levels= [.3, .6, .9],
        show_titles = False, 
        # labels = param_names,
        hist_kwargs={"histtype": "bar",
            "edgecolor": 'black', 
            "linewidth": .5
        },
        contour_kwargs={"colors": "none"}, 
    )
    for ax in fig.get_axes():
        ax.set_xlabel = ["1"]
    # fig.set_xlabel = ["a", "b", "c"]
    plt.show()
    exit()
    file = "/Users/kai/Desktop/munari_10A/disp10A/mdl_normalize.fits"
    mdl, ref = read_model(file)
    grid, flux = build_all_grid(mdl, ref)
    interp = RegularGridInterpolator(grid, flux, method="nearest", bounds_error=False, fill_value=np.nan)

    ranges = []
    for g in grid:
        ranges.append([min(g), max(g)])

    # for n in range(10000):
    #     for p in range(10):
            # p_in = [np.random.rand() * (r[1]-r[0]) + r[0] for r in ranges]
            # ff = interp(p_in)[0]
            # plt.plot(mdl[0], ff)
            # plt.show()
        # exit()
