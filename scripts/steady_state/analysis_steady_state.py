import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "flow"))

import skeleton as sim
import geometry as geo
import plots as pt
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc

SMALL_SIZE = 9*2                                        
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
plt.rc('legend', fontsize=SMALL_SIZE)                    # legend fontsize
plt.rc('figure', figsize='10, 5')                         # size of the figure, used to be '4, 3' in inches
#plt.rcParams['lines.linewidth'] = 2.0

g = 9.80665  # m/s^2
R = 8.31446261815324  # J/(K mol)
M_m = 4.002602e-3  # kg/mol
c_p = 5.19e3  # J/(kg K)

n_levels   = geo.n_levels
n_channels = geo.n_channels
n_f        = geo.n_f
x_qps      = geo.x_qps

n_br  = geo.n_br
dx_br = geo.dx_br  # m
L_br  = geo.L_br  # m
J_br  = geo.J_br

A     = geo.A
A_m   = sim.A_m
dx    = geo.dx
x     = sim.x
x_m   = geo.x_m
J     = geo.J
dt    = geo.dt
dx_m  = sim.dx_m
theta = geo.theta
D_h   = geo.D_h
D_h_m = sim.D_h_m
Adx   = A*dx
T_w   = geo.T_w

cell_indices = np.arange(0, J, 1)
boundary_indices = np.arange(0, J+n_br-1, 1)

ls2s, rs2s, lm2s, rm2s = sim.ls2s, sim.rs2s, sim.lm2s, sim.rm2s
ls2m, rs2m, lm2m, rm2m = sim.ls2m, sim.rs2m, sim.lm2m, sim.rm2m

def momentum_average(phi):
    phi_m = np.zeros(J + n_br - 1)
    for j in range(len(phi_m)):
        slope = (phi[rs2m[j]] - phi[ls2m[j]]) / dx_m[j]
        phi_m[j] = phi[ls2m[j]] + slope * (dx[ls2m[j]]/2)
    return phi_m

def scalar_average(phi):
    phi_m = np.zeros(J)
    for j in range(J):
        rm = rm2s[j]
        lm = lm2s[j]
        if j == n_br * J_br:
            phi_m[j] = (np.mean(phi[lm]) + phi[rm]) / 2
        elif j == J-1:
            phi_m[j] = (phi[lm] + np.mean(phi[rm])) / 2
        else:
            phi_m[j] = (phi[lm] + phi[rm]) / 2
    return phi_m

def T_w_read_input():
    f = open(sim.ri.input_file("results_Twall_SS2"))
    T_w = np.zeros((n_channels,n_levels*n_f))
    
    for _ in range(5):
        next(f)
        
    for i in range(n_levels):
        for j in range(n_channels):
            line = f.readline().strip()
            splitline = line.split()
            T_w_l_c = splitline[2:]
            T_w[j,i*n_f:(i+1)*n_f] = T_w_l_c
    return T_w.flatten()+273.15

m_prev = np.loadtxt("m_SS2.txt")
h_prev = np.loadtxt("h_SS2.txt")
p_prev = np.loadtxt("p_SS2.txt")
rho_prev = np.loadtxt("rho_SS2.txt")
#rho_prev = np.ones_like(rho_prev)*2.5

T = h_prev/c_p
T_mean = np.sum(T*A*dx/np.sum(A*dx))-273.15
T_w[:n_br*J_br] = T_w_read_input()
m_s = scalar_average(m_prev)


f, mu, Re = sim.friction(0.00195, h_prev)
gamma, Nu, k_th = sim.heat_transfer(Re, mu, p_prev, h_prev, f)

u = m_s/(A*rho_prev)

p_in = p_prev[0:n_br*J_br:J_br]
p_out = p_prev[J_br-1:n_br*J_br:J_br]

p_diff = p_in-p_out
p_diff_mean = np.mean(p_diff)
p_mean = np.sum(p_prev*Adx/np.sum(Adx))

rho_avg = (rho_prev[:n_br*J_br]*A[:n_br*J_br]*dx[:n_br*J_br]).reshape((n_br, J_br))
Adx_sum = np.sum((A[:n_br*J_br]*dx[:n_br*J_br]).reshape((n_br, J_br)), axis=1)

m_avg = (m_prev[:n_br*(J_br+1)]*A_m[:n_br*(J_br+1)]*dx_m[:n_br*(J_br+1)]).reshape((n_br, J_br+1))
f_avg = (f[:n_br*(J_br+1)]*A_m[:n_br*(J_br+1)]*dx_m[:n_br*(J_br+1)]).reshape((n_br, J_br+1))
D_h_avg = np.mean(4*geo.area_br/geo.P_w_br)
A_avg = np.mean(geo.area_br)
Adx_m_sum = np.sum((A_m[:n_br*(J_br+1)]*dx_m[:n_br*(J_br+1)]).reshape((n_br, J_br+1)), axis=1)
m_br = np.zeros(n_br)
f_br = np.zeros(n_br)
rho_br = np.zeros(n_br)
for i in range(n_br):
    m_br[i] = np.sum(m_avg[i]/Adx_m_sum[i])
    rho_br[i] = np.sum(rho_avg[i]/Adx_sum[i])
    f_br[i] = np.sum(f_avg[i]/Adx_m_sum[i])
m_br_avg = np.mean(m_br)
rho_br_avg = np.mean(rho_br)
f_br_avg = np.mean(f_br)

#pt.plot_scalar(x, h_prev/c_p-273.15, "T_results", 0)
#pt.plot_scalar(x, T_w-273.15, "T_wall", 0)
#pt.plot_scalar(x, p_prev-p_mean, "p_results", 0)
#pt.plot_flow(x_m, m_prev, "m_results", 0)

T_w_core_avg = np.mean(T_w[:n_br*J_br].reshape((n_br,J_br)), axis=0)-273.15
T_he_core_avg = np.mean(T[:n_br*J_br].reshape((n_br,J_br)), axis=0)-273.15

rho_core_avg = np.mean(rho_prev[:n_br*J_br].reshape((n_br,J_br)), axis=0)

fig1, ax1 = plt.subplots(figsize=(10, 5))
ax1.plot(x[:J_br], T_he_core_avg, color="tab:blue", label="$T$")
ax1.plot(x[:J_br], T_w_core_avg, color="tab:orange", label="$T_{w}$")
ax1.plot(x[n_br*J_br:], T[n_br*J_br:]-273.15, color = "tab:blue")
ax1.plot(x[8663:8753], T_w[8663:8753]-273.15, color = "black", label="$T_{IHE}$")
ax1.set_xlabel("$x$ (m)")
ax1.set_ylabel("$T$ ($^\circ$C)")
ax1.vlines((4.2,5.35,9.85), 0, 900, linestyle="dashed", color="gray")
plt.text(1.55, 700, "Core")
plt.text(7.3, 700, "IHE")
plt.xlim(0, np.max(x))
plt.ylim(210, 790)
plt.yticks([250,500,750])
plt.legend()
#plt.savefig("T_full.pdf", bbox_inches="tight")
plt.show()

p_core_avg = np.mean(p_prev[:n_br*J_br].reshape((n_br,J_br)), axis=0)

fig2, ax2 = plt.subplots(figsize=(10, 5))
ax2.plot(np.append(x[:J_br],x[n_br*J_br:]), np.append(p_core_avg,p_prev[n_br*J_br:])-p_mean)
#ax2.plot(x[n_br*J_br:], p_prev[n_br*J_br:]-p_mean)
ax2.set_xlabel("$x$ (m)")
ax2.set_ylabel("$p$ (Pa)")
ax2.vlines((4.2,5.35,9.85), -300, 350, linestyle="dashed", color="gray")
plt.text(1.55,220, "Core")
plt.text(7.3, 220, "IHE")
plt.xlim(0, np.max(x))
plt.ylim(-270, 300)
plt.savefig("p_full.pdf", bbox_inches="tight")
plt.show()

fig3, ax3 = plt.subplots()
for i in range(n_br):
    ax3.plot(x[:J_br], T[i*(J_br):(i+1)*(J_br)]-273.15)
plt.xlabel("$x$ (m)")
plt.ylabel("$T$ ($^\circ$C)")
plt.xlim(0, np.max(x[:J_br]))
plt.show()

slice_index = np.array([91,90,88,79,4,2,63,56,54,53])
slice_index = np.array([2,63,56,54,53])
r = np.zeros(len(slice_index))
rad = -15.88
rad = 2*1.588
m_ch = np.zeros(len(slice_index))
T_ch = np.zeros(len(slice_index))
T_w_ch = np.zeros(len(slice_index))
p_ch = np.zeros(len(slice_index))
rho_ch = np.zeros(len(slice_index))
ch_i = 34
for i in range(len(slice_index)):
    m_ch[i] = m_prev[slice_index[i]*J_br+ch_i]
    T_ch[i] = T[slice_index[i]*J_br+ch_i]
    T_w_ch[i] = T_w[slice_index[i]*J_br+ch_i]
    p_ch[i] = p_prev[slice_index[i]*J_br+ch_i]
    rho_ch[i] = rho_prev[slice_index[i]*J_br+ch_i]
    r[i] = rad
    if i==4:
        rad += 4*1.588
    else:
        rad += 2*1.588
fig4, ax4 = plt.subplots(figsize=(5, 5))
ax4.plot(r, m_ch, marker="o")#, marker="_", markersize=)
plt.xlabel(r"$r$ (cm)")
plt.ylabel(r"$m$ (kg/s)")
plt.xlim(0,np.max(r)+1.5)
plt.xticks([0,2,4,6,8,10,12,14,16])
plt.savefig("r-m.pdf", bbox_inches="tight")
plt.show()

fig5, ax5 = plt.subplots(figsize=(5, 5))
#ax6 = ax5.twinx()
ax5.plot(r, T_ch-273.15, label="$T_{He}$", marker="o")#, markersize=)
ax5.plot(r, T_w_ch-273.15, label="$T_w$", marker="x")#, markersize=)
plt.xlabel(r"$r$ (cm)")
plt.ylabel(r"$T$ ($^\circ$C)")
plt.xlim(0,np.max(r)+1.5)
plt.xticks([0,2,4,6,8,10,12,14,16])
#plt.legend()
plt.savefig("r-T_4.18.pdf", bbox_inches="tight")
plt.show()
'''
fig6, ax6 = plt.subplots(figsize=(5, 5))
#ax6 = ax5.twinx()
ax6.plot(r, p_ch, label="$T_{He}$", marker="o")#, markersize=)
plt.xlabel(r"$r$ (cm)")
plt.ylabel(r"$p$ (Pa)")
plt.xlim(0,np.max(r)+1.5)
plt.xticks([0,2,4,6,8,10,12,14,16])
#plt.legend()
plt.show()

fig7, ax7 = plt.subplots(figsize=(5, 5))
#ax6 = ax5.twinx()
ax7.plot(r, rho_ch, label="$T_{He}$", marker="o")#, markersize=)
plt.xlabel(r"$r$ (cm)")
plt.ylabel(r"$\rho$ (kg/m$^3$)")
plt.xlim(0,np.max(r)+1.5)
plt.xticks([0,2,4,6,8,10,12,14,16])
#plt.legend()
plt.show()

p_IHE = p_prev[8663] - p_prev[8752]

T_C = T-273.15

T_he_core_avg_s = np.mean(T[:6*J_br].reshape((6,J_br)), axis=0)-273.15
u_avg_s = np.mean(u[:6*J_br].reshape((6,J_br)), axis=0)
T_s = np.sum(T_he_core_avg_s*Adx[:J_br]/np.sum(Adx[:J_br]))
u_s = np.sum(u_avg_s*Adx[:J_br]/np.sum(Adx[:J_br]))

T_he_core_avg_l = np.mean(T[6*J_br:n_br*J_br].reshape((n_br-6,J_br)), axis=0)-273.15 
u_avg_l = np.mean(u[6*J_br:n_br*J_br].reshape((n_br-6,J_br)), axis=0)
T_l = np.sum(T_he_core_avg_l*Adx[:J_br]/np.sum(Adx[:J_br]))
u_l = np.sum(u_avg_l*Adx[:J_br]/np.sum(Adx[:J_br]))
    
mu_avg = np.mean(u[:n_br*J_br].reshape((n_br,J_br)), axis=0)
rho_avg = np.sum(rho_prev*Adx/np.sum(Adx))
gamma_core_avg = np.sum(gamma[:n_br*J_br]*Adx[:n_br*J_br]/np.sum(Adx[:n_br*J_br]))
u_core_avg = np.sum(u[:n_br*J_br]*Adx[:n_br*J_br]/np.sum(Adx[:n_br*J_br]))
T_core_avg = np.sum(T_C[:n_br*J_br]*Adx[:n_br*J_br]/np.sum(Adx[:n_br*J_br]))

p_tot = p_prev[8662]-p_prev[n_br*J_br]

T_diff = T_w-T
T=T-273.15
'''