"""Thesis Fig. 4.4: numerical diffusion of a convected enthalpy pulse for
several cell sizes, plotted as the normalised standard deviation of h over
time. Saves num_diff.pdf.

Needs the simulation output files h_std0.02.txt, h_std0.01.txt,
h_std0.005.txt, h_std0.0025.txt (and h_std0.04.txt) and t.txt in the working
directory. These data files are not part of the repository."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc

SMALL_SIZE = 10*2                                        
MEDIUM_SIZE = 12*2
BIGGER_SIZE = 14*2

# Use LaTeX for text rendering
rc('text', usetex=True)

# Define LaTeX font settings
params = {
    'text.latex.preamble': r'\usepackage{siunitx}',  # Use siunitx for SI units
    'text.usetex': True,
    'font.family': 'serif',
    'font.serif': 'Times New Roman',  # You can change the font here
    'font.size': MEDIUM_SIZE,
}

plt.rcParams.update(params)

# Plot settings
#plt.rcParams.update(plt.rcParamsDefault)                 # controls default text sizes
plt.rc('axes', titlesize=BIGGER_SIZE)                    # fontsize of the axes title
plt.rc('axes', labelsize=BIGGER_SIZE)                    # fontsize of the x and y labels
plt.rc('xtick', labelsize=MEDIUM_SIZE, direction='in')   # fontsize of the tick labels
plt.rc('ytick', labelsize=MEDIUM_SIZE, direction='in')   # fontsize of the tick labels
plt.rc('legend', fontsize=MEDIUM_SIZE)                   # legend fontsize
plt.rc('figure', figsize='7.5, 5')                        # size of the figure, used to be '4, 3' in inches

h_std4 = np.loadtxt("h_std0.04.txt")
h_std2 = np.loadtxt("h_std0.02.txt")
h_std1 = np.loadtxt("h_std0.01.txt")
h_std05 = np.loadtxt("h_std0.005.txt")
h_std025 = np.loadtxt("h_std0.0025.txt")
t = np.loadtxt("t.txt")

plt.figure()
#plt.plot(t, h_std4/h_std4[0], label=r"$\Delta x=\SI{4}{cm}$")
plt.plot(t, h_std2/h_std2[0], linestyle="-", label=r"$\Delta x=\SI{2}{cm}$")
plt.plot(t, h_std1/h_std1[0], linestyle="-", label=r"$\Delta x=\SI{1}{cm}$")
plt.plot(t, h_std05/h_std05[0], linestyle="-", label=r"$\Delta x=\SI{0.5}{cm}$")
plt.plot(t, h_std025/h_std025[0], linestyle="-",  label=r"$\Delta x=\SI{0.25}{cm}$")
plt.xlabel("$t$ (s)")
plt.ylabel(r"$\Delta \sigma_h$")
#plt.xlim(0,20)
#plt.ylim(0,0.08)
plt.legend(loc="upper left", bbox_to_anchor=(1,1))
plt.savefig("num_diff.pdf", bbox_inches="tight")
plt.show()