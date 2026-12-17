"""Thesis Appendix A: ideal-gas equation of state vs. tabulated helium
densities (Petersen, 1970) at 1-3 bar and 30-50 bar. Saves Low_p.pdf and
High_p.pdf.

Standalone: the equation of state is the same expression as
flow/skeleton.equation_of_state, rho = p M_m c_p / (R h) with h = c_p T,
so no reactor input files are needed."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc

R = 8.31446261815324  # J/(K mol)
M_m = 4.002602e-3     # kg/mol
c_p = 5.19e3          # J/(kg K)


def equation_of_state(p, h):
    return p * M_m * c_p / (R * h)  # Ideal gas law, as in flow/skeleton.py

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
#plt.rcParams.update(plt.rcParamsDefault)                # controls default text sizes
plt.rc('axes', titlesize=BIGGER_SIZE)                    # fontsize of the axes title
plt.rc('axes', labelsize=BIGGER_SIZE)                    # fontsize of the x and y labels
plt.rc('xtick', labelsize=MEDIUM_SIZE, direction='in')    # fontsize of the tick labels
plt.rc('ytick', labelsize=MEDIUM_SIZE, direction='in')    # fontsize of the tick labels
plt.rc('legend', fontsize=MEDIUM_SIZE)                    # legend fontsize
plt.rc('figure', figsize='8, 10')                        # size of the figure, used to be '4, 3' in inches

T =        np.array([200,   225,   250,   275,   300,   350,   400,   450,   500,    600,    700,    800,    900,    1000,   1100,   1200,   1300,   1400,   1500])
rho_1bar = np.array([0.2405,0.2138,0.1925,0.1750,0.1604,0.1375,0.1203,0.1069,0.09626,0.08022,0.06876,0.06017,0.05348,0.04814,0.04376,0.04011,0.03703,0.03438,0.03209])
rho_2bar = np.array([0.4807,0.4274,0.3847,0.3497,0.3206,0.2749,0.2405,0.2138,0.1925, 0.1604, 0.1375, 0.1203, 0.1070, 0.09626,0.08751,0.08022,0.07405,0.06876,0.06418])
rho_3bar = np.array([0.7205,0.6406,0.5767,0.5243,0.4807,0.4121,0.3607,0.3207,0.2886, 0.2406, 0.2062, 0.1804, 0.1604, 0.1444, 0.1313, 0.1203, 0.1111, 0.1031, 0.09626])
rho_30bar = np.array([7.065,6.296, 5.678, 5.170, 4.746, 4.077, 3.574, 3.181, 2.866,  2.392,  2.052,  1.797,  1.599,  1.439,  1.309,  1.200,  1.108,  1.029,  0.9610])
rho_40bar = np.array([9.353,8.342, 7.528, 6.859, 6.299, 5.415, 4.749, 4.228, 3.811,  3.182,  2.732,  2.393,  2.129,  1.917,  1.744,  1.599,  1.477,  1.372,  1.280])
rho_50bar = np.array([11.61,10.36, 9.357, 8.530, 7.837, 6.743, 5.916, 5.270, 4.751,  3.969,  3.409,  2.987,  2.657,  2.394,  2.177,  1.997,  1.844,  1.713,  1.600])

rho_EOS_1bar = equation_of_state(1e5,c_p*T)
rho_EOS_2bar = equation_of_state(2e5,c_p*T)
rho_EOS_3bar = equation_of_state(3e5,c_p*T)
rho_EOS_30bar = equation_of_state(30e5,c_p*T)
rho_EOS_40bar = equation_of_state(40e5,c_p*T)
rho_EOS_50bar = equation_of_state(50e5,c_p*T)

diff_1bar = (rho_1bar-rho_EOS_1bar)/rho_1bar*100
diff_2bar = (rho_2bar-rho_EOS_2bar)/rho_2bar*100
diff_3bar = (rho_3bar-rho_EOS_3bar)/rho_3bar*100
diff_30bar = (rho_30bar-rho_EOS_30bar)/rho_30bar*100
diff_40bar = (rho_40bar-rho_EOS_40bar)/rho_40bar*100
diff_50bar = (rho_50bar-rho_EOS_50bar)/rho_50bar*100

plt.figure()
plt.plot(T, rho_1bar, label="Exp.: 1 bar")
plt.scatter(T, rho_EOS_1bar, s=100, marker="^",label="Sim.: 1 bar")
plt.plot(T, rho_2bar, linestyle="dashed", label="Exp.: 2 bar")
plt.scatter(T, rho_EOS_2bar, s=100, marker="x",label="Sim.: 2 bar")
plt.plot(T, rho_3bar, linestyle="dashdot", label="Exp.: 3 bar")
plt.scatter(T, rho_EOS_3bar, s=100,label="Sim.: 3 bar")
plt.xlabel("T (K)")
plt.ylabel(r"$\rho$ (kg/m$^3$)")
plt.xticks([400,600,800,1000,1200,1400])
plt.grid(color="gray")
plt.xlim(300,1500)
plt.ylim(0,0.51)
plt.legend()
plt.savefig("Low_p.pdf", bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(T, rho_30bar, label="Exp.: 30 bar")
plt.scatter(T, rho_EOS_30bar, s=100, marker="^",label="Sim.: 30 bar")
plt.plot(T, rho_40bar, linestyle="dashed", label="Exp.: 40 bar")
plt.scatter(T, rho_EOS_40bar, s=100, marker="x",label="Sim.: 40 bar")
plt.plot(T, rho_50bar, linestyle="dashdot", label="Exp.: 50 bar")
plt.scatter(T, rho_EOS_50bar, s=100,label="Sim.: 50 bar")
plt.xlabel("T (K)")
plt.ylabel(r"$\rho$ (kg/m$^3$)")
plt.xticks([400,600,800,1000,1200,1400])
plt.grid(color="gray")
plt.xlim(300,1500)
plt.ylim(0.5,8.5)
plt.legend()
plt.savefig("High_p.pdf", bbox_inches="tight")
plt.show()

# =============================================================================
# plt.figure()
# plt.scatter(T, diff_1bar)
# plt.scatter(T, diff_2bar)
# plt.scatter(T, diff_3bar)
# plt.show()
# 
# plt.figure()
# plt.scatter(T, diff_30bar)
# plt.scatter(T, diff_40bar)
# plt.scatter(T, diff_50bar)
# plt.show()
# =============================================================================
