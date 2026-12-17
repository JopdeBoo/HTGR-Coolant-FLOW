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
#%%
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

N = 201
dt = 0.1
t = np.arange(0,N*dt,dt)

T_max = np.zeros(N)
T_avg = np.zeros(N)
T_max[0] = 768.4
T_avg[0] = 557.5
fT = open("Tsolid_each_timestep", "r")
for i in range(N-1):
    line = fT.readline().strip()
    n, T_avg[i+1], T_max_fuel, T_max[i+1] = line.split()

T_max = T_max.astype(float)
T_avg = T_avg.astype(float)

m = np.zeros((N,J+n_br-1))
p = np.zeros((N,J))
T = np.zeros((N,J))

for i in range(N-1):
    m[i+1] = np.loadtxt(f"m_TD{i+1}")
    p[i+1] = np.loadtxt(f"p_TD{i+1}")
    T[i+1] = np.loadtxt(f"T_TD{i+1}")

rho_m = np.zeros((N,J+n_br-1))
h = T*c_p
m[0]= np.loadtxt("m_SS2.txt")
h[0] = np.loadtxt("h_SS2.txt")
p[0] = np.loadtxt("p_SS2.txt")
T[0] = h[0]/c_p
rho = sim.equation_of_state(p, h)
for n in range(N):
    rho_m[n] = sim.momentum_average(rho[n])



u = m / (A_m * rho_m)
T = T-273.15

#%%
T_w[:n_br*J_br] = T_w_read_input()

slice_index = np.array([2,63,56,54,53])
    
Adx_m = A_m*dx_m

m_br = m[:,:n_br*(J_br+1)].reshape((N,n_br,J_br+1))
u_br = u[:,:n_br*(J_br+1)].reshape((N,n_br,J_br+1))
rho_br = rho[:,:n_br*J_br].reshape(N,n_br,J_br)
T_br = T[:,:n_br*J_br].reshape(N,n_br,J_br)
p_br = p[:,:n_br*J_br].reshape(N,n_br,J_br)

T_inlet = T_br[:,:,0]
T_outlet = T_br[:,:,-1]
rho_inlet = rho_br[:,:,0]
rho_outlet = rho_br[:,:,-1]
p_inlet = p_br[:,:,0]
p_outlet = p_br[:,:,-1]

adx_sum = np.sum(Adx[:n_br*J_br].reshape((n_br, J_br)), axis = 1)[:,None]

T_inlet_avg = np.mean(T_inlet, axis=1)
T_outlet_avg = np.mean(T_outlet, axis=1)
T_he_max = np.max(T_br, axis = (1,2))
T_he_avg = np.mean(np.sum(T_br*Adx[:n_br*J_br].reshape((n_br, J_br))/np.sum(Adx[:n_br*J_br].reshape((n_br, J_br)), axis = 1)[:,None], axis = 2), axis =1)
rho_inlet_avg = np.mean(rho_inlet, axis=1)
rho_outlet_avg = np.mean(rho_outlet, axis=1)
rho_br_avg = np.mean(np.sum(rho_br*Adx[:n_br*J_br].reshape((n_br, J_br))/np.sum(Adx[:n_br*J_br].reshape((n_br, J_br)), axis = 1)[:,None], axis = 2), axis =1)
p_inlet_avg = np.mean(p_inlet, axis=1)
p_outlet_avg = np.mean(p_outlet, axis=1)
p_br_avg = np.mean(np.sum(p_br*Adx[:n_br*J_br].reshape((n_br, J_br))/np.sum(Adx[:n_br*J_br].reshape((n_br, J_br)), axis = 1)[:,None], axis = 2), axis =1)

p_IHE_bot = p[:,8663]
T_IHE_bot = T[:,8663]
rho_IHE_bot = rho[:,8663]

#%%
fig1, ax1 = plt.subplots(figsize=(10,5))
fig2, ax2 = plt.subplots(figsize=(10,5))
fig3, ax3 = plt.subplots(figsize=(10,5))
fig4, ax4 = plt.subplots(figsize=(10,5))
fig5, ax5 = plt.subplots(figsize=(10,5))

for nt in [0,1,2,3,4,5,6,7,8,9]:
    for i in range(1):
        i += 2
        ax1.plot(x[:J_br], rho_br[nt,slice_index[i]]-rho_br[0,slice_index[i]], label=f"$t=${dt*(nt+1):.2f} s")
        ax2.plot(x[:J_br], T_br[nt,slice_index[i]], label=f"$t=${dt*(nt+1):.2f} s")
        ax3.plot(x[:J_br], p_br[nt,slice_index[i]]-p_br[0,slice_index[i]], label=f"$t=${dt*(nt+1):.2f} s")
        ax4.plot(x_m[:J_br+1], m_br[nt,slice_index[i]], label=f"$t=${dt*(nt+1):.2f} s")
        ax5.plot(x_m[:J_br+1], u_br[nt,slice_index[i]], label=f"$t=${dt*(nt+1):.2f} s")

ax1.set_xlabel(r"$x$ (m)")
ax1.set_ylabel(r"$\rho$ (kg/m$^3$)")
ax1.legend(loc='center left', bbox_to_anchor=(1, 0.5))

ax2.set_xlabel(r"$x$ (m)")
ax2.set_ylabel(r"$T$ ($^\circ$C)")
ax2.legend(loc='center left', bbox_to_anchor=(1, 0.5))

ax3.set_xlabel(r"$x$ (xm)")
ax3.set_ylabel(r"$p$ (Pa)")
ax3.legend(loc='center left', bbox_to_anchor=(1, 0.5))

ax4.set_xlabel(r"$x$ (xm)")
ax4.set_ylabel(r"$m$ (kg/s)")
ax4.legend(loc='center left', bbox_to_anchor=(1, 0.5))

ax5.set_xlabel(r"$x$ (m)")
ax5.set_ylabel(r"$u$ (m/s)")
ax5.legend(loc='center left', bbox_to_anchor=(1, 0.5))
plt.show()
#%%
m_br_avg_s = np.mean(np.sum(m_br[:,:6]*Adx_m[:6*(J_br+1)].reshape((6,J_br+1))/np.sum(Adx_m[:(J_br+1)]), axis=2), axis=1)
m_br_avg_l = np.mean(np.sum(m_br[:,6:]*Adx_m[6*(J_br+1):n_br*(J_br+1)].reshape((n_br-6,J_br+1))/np.sum(Adx_m[6*(J_br+1):7*(J_br+1)]), axis=2), axis=1)


fig6, ax6 = plt.subplots(figsize=(7.5,5))
ax6.plot(t, m_br_avg_s, label=f"Small channels")
ax6.plot(t, m_br_avg_l, label=f"Large channels")
ax6.set_ylabel("$m$ (kg/s)")
ax6.set_xlabel("$t$ (s)")
ax6.legend()
ax6.set_xlim(0,20)
plt.savefig("m_TD.pdf", bbox_inches="tight")
plt.show()

fig7, ax7 = plt.subplots(figsize=(7.5,5))
ax7.plot(t, T_inlet_avg, label=r"$T_{\text{top}}$")
ax7.plot(t, T_outlet_avg, label=r"$T_{\text{bottom}}$")
ax7.plot(t, T_he_max, label=r"$T_{\text{max}}$")
ax7.plot(t, T_he_avg, label=r"$T_{\text{avg}}$")
ax7.set_ylabel("$T$ ($^\circ$C)")
ax7.set_xlabel("$t$ (s)")
ax7.legend(loc='upper right', bbox_to_anchor=(1, 1), ncols=2)
ax7.set_xlim(0,20)
ax7.set_ylim(200,850)
ax7.set_yticks([250,500,750])
plt.savefig("T_TD.pdf", bbox_inches="tight")
plt.show()
#%%
fig7, ax7 = plt.subplots(figsize=(7.5,5))
ax7.plot(t, T_max, label=r"$T_{\text{sol,max}}$")
ax7.plot(t, T_avg, label=r"$T_{\text{sol,avg}}$")
ax7.plot(t, T_he_max, color="tab:blue", linestyle="dashed", label=r"$T_{\text{he,max}}$")
ax7.plot(t, T_he_avg, color="tab:orange", linestyle="dashed", label=r"$T_{\text{he,avg}}$")
ax7.set_ylabel("$T$ ($^\circ$C)")
ax7.set_xlabel("$t$ (s)")
ax7.legend(loc='upper right', bbox_to_anchor=(1, 1), ncols=2)
ax7.set_xlim(0,20)
ax7.set_ylim(450,900)
ax7.set_yticks([500, 600,700,800])
plt.savefig("T_TD_sol.png", bbox_inches="tight")
plt.show()
#%%
fig9, ax9 = plt.subplots(figsize=(7.5,5))
ax9.plot(t, rho_outlet_avg/rho_outlet_avg[0], label=r"$\rho/\rho_0$")
ax9.plot(t, T_outlet_avg/T_outlet_avg[0], label=r"$T/T_0$")
ax9.plot(t, p_outlet_avg/p_outlet_avg[0], label=r"$p/p_0$")
ax9.set_xlabel("$t$ (s)")
ax9.set_ylabel("Ratio (-)")
ax9.legend()
ax9.set_xlim(0,1)
ax9.set_ylim(0.98,1.02)
ax9.set_title("Bottom")
plt.savefig("p_TD_bottom1s.png", bbox_inches="tight")
plt.show()
#%%
fig9, ax9 = plt.subplots(figsize=(7.5,5))
ax9.plot(t, rho_inlet_avg/rho_inlet_avg[0], label=r"$\rho/\rho_0$")
ax9.plot(t, T_inlet_avg/T_inlet_avg[0], label=r"$T/T_0$")
ax9.plot(t, p_inlet_avg/p_inlet_avg[0], label=r"$p/p_0$")
ax9.set_xlabel("$t$ (s)")
ax9.set_ylabel("Ratio (-)")
ax9.legend()
ax9.set_xlim(0,1)
ax9.set_ylim(0.98,1.02)
ax9.set_title("Top")
plt.savefig("p_TD_top1s.png", bbox_inches="tight")
plt.show()
#%%
fig9, ax9 = plt.subplots(figsize=(7.5,5))
ax9.plot(t, rho_br_avg/rho_br_avg[0], label=r"$\rho/\rho_0$")
ax9.plot(t, T_he_avg/T_he_avg[0], label=r"$T/T_0$")
ax9.plot(t, p_br_avg/p_br_avg[0], label=r"$p/p_0$")
ax9.set_xlabel("$t$ (s)")
ax9.set_ylabel("Ratio (-)")
ax9.legend()
ax9.set_xlim(0,1)
ax9.set_ylim(0.98,1.02)
ax9.set_title("Average")
plt.savefig("p_TD_avg1s.png", bbox_inches="tight")
plt.show()

fig9, ax9 = plt.subplots(figsize=(7.5,5))
ax9.plot(t, rho_IHE_bot/rho_IHE_bot[0], label=r"$\rho/\rho_0$")
ax9.plot(t, T_IHE_bot/T_IHE_bot[0], label=r"$T/T_0$")
ax9.plot(t, p_IHE_bot/p_IHE_bot[0], label=r"$p/p_0$")
ax9.set_xlabel("$t$ (s)")
ax9.set_ylabel("Ratio (-)")
ax9.legend()
ax9.set_xlim(0,1)
ax9.set_ylim(0.98,1.02)
ax9.set_title("IHE")
plt.savefig("p_TD_IHE1s.png", bbox_inches="tight")
plt.show()


#%%
fig4, ax4 = plt.subplots(figsize=(5, 5))    
fig5, ax5 = plt.subplots(figsize=(5, 5))
fig6, ax6 = plt.subplots(figsize=(5, 5))
fig7, ax7 = plt.subplots(figsize=(5, 5))
for nt in [0,10,20,30,40,50,60,70,80,90]:   
    r = np.zeros(len(slice_index))
    rad = 2*1.588
    m_ch = np.zeros(len(slice_index))
    T_ch = np.zeros(len(slice_index))
    p_ch = np.zeros(len(slice_index))
    rho_ch = np.zeros(len(slice_index))
    ch_i = 34
    for i in range(len(slice_index)):
        m_ch[i] = m[nt,slice_index[i]*(J_br+1)+ch_i]
        T_ch[i] = T[nt,slice_index[i]*J_br+ch_i]
        p_ch[i] = p[nt,slice_index[i]*J_br+ch_i]
        rho_ch[i] = rho[nt,slice_index[i]*J_br+ch_i]
        r[i] = rad
        if i==40:
            rad += 4*1.588
        else:
            rad += 2*1.588
    ax4.plot(r, m_ch, marker="o", label=f"$t=${dt*(nt+1):.2f} s")#, marker="_", markersize=)
    ax4.set_xlabel(r"$r$ (cm)")
    ax4.set_ylabel(r"$m$ (kg/s)")
    ax4.set_xlim(0,np.max(r)+1.5)
    ax4.set_xticks([0,2,4,6,8,10,12,14,16])

    ax5.plot(r, T_ch-273.15, marker="o", label=f"$t=${dt*(nt+1):.2f} s")#, markersize=)
    ax5.set_xlabel(r"$r$ (cm)")
    ax5.set_ylabel(r"$T$ ($^\circ$C)")
    ax5.set_xlim(0,np.max(r)+1.5)
    ax5.set_xticks([0,2,4,6,8,10,12,14,16])
    
    ax6.plot(r, p_ch, marker="o", label=f"$t=${dt*(nt+1):.2f} s")#, markersize=)
    ax6.set_xlabel(r"$r$ (cm)")
    ax6.set_ylabel(r"$p$ (Pa)")
    ax6.set_xlim(0,np.max(r)+1.5)
    ax6.set_xticks([0,2,4,6,8,10,12,14,16])
    
    ax7.plot(r, rho_ch, marker="o", label=f"$t=${dt*(nt+1):.2f} s")#, markersize=)
    ax7.set_xlabel(r"$r$ (cm)")
    ax7.set_ylabel(r"$\rho$ (kg/m$^3$)")
    ax7.set_xlim(0,np.max(r)+1.5)
    ax7.set_xticks([0,2,4,6,8,10,12,14,16])
ax4.legend(loc='center right', bbox_to_anchor=(1, 0.7))
ax5.legend(loc='center right', bbox_to_anchor=(1, 0.7))
ax6.legend(loc='center right', bbox_to_anchor=(1, 0.7))
ax7.legend(loc='center right', bbox_to_anchor=(1, 0.7))
#ax4.set_title("Outlet")
#ax5.set_title("Outlet")
#ax6.set_title("Outlet")
plt.show()

#%%
p_mean = np.sum(p*Adx/np.sum(Adx), axis =1)
T_mean = np.sum(T*Adx/np.sum(Adx), axis =1) 

T_w_core_avg = np.mean(T_w[:n_br*J_br].reshape((n_br,J_br)), axis=0) - 273.15
T_he_core_avg = np.mean(T[30,:n_br*J_br].reshape((n_br,J_br)), axis=0)

fig1, ax1 = plt.subplots(figsize=(10, 5))
ax1.plot(x[:J_br], T_he_core_avg, color="tab:blue", label="$T$")
#ax1.plot(x[:J_br], T_w_core_avg, color="tab:orange", label="$T_{w}$")
ax1.plot(x[n_br*J_br:], T[30,n_br*J_br:], color = "tab:blue")
ax1.plot(x[8663:8753], T_w[8663:8753]-273.15, color = "black", label="$T_{IHE}$")
ax1.set_xlabel("$x$ (m)")
ax1.set_ylabel("$T$ ($^\circ$C)")
ax1.vlines((4.2,5.35,9.85), 0, 900, linestyle="dashed", color="gray")
plt.text(1.55, 700, "Core")
plt.text(7.3, 700, "IHE")
plt.xlim(0, np.max(x))
plt.ylim(210, 790)
plt.yticks([250,500,750])
ax1.set_title("After 3 s")
plt.legend()
plt.savefig("T_TD_full3s.png", bbox_inches="tight")
plt.show()

p_core_avg = np.mean(p[100,:n_br*J_br].reshape((n_br,J_br)), axis=0)

fig2, ax2 = plt.subplots(figsize=(10, 5))
ax2.plot(np.append(x[:J_br],x[n_br*J_br:]), np.append(p_core_avg,p[100,n_br*J_br:])-p_mean[100])
#ax2.plot(x[n_br*J_br:], p_prev[n_br*J_br:]-p_mean)
ax2.set_xlabel("$x$ (m)")
ax2.set_ylabel("$p$ (Pa)")
ax2.vlines((4.2,5.35,9.85), -300, 350, linestyle="dashed", color="gray")
plt.text(1.55,180, "Core")
plt.text(7.3, 180, "IHE")
plt.xlim(0, np.max(x))
plt.ylim(-210, 270)
ax2.set_title("After 10 s")
plt.savefig("p_TD_full10s.png", bbox_inches="tight")
plt.show()

