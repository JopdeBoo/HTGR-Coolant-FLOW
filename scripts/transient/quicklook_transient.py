"""Quick look at one transient FLOW block: runs `cond` time steps and plots
the pressure profile and loop-conservation quantities. Development aid; run
it from a folder with restart files, like run_transient.py."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "flow"))

import skeleton as sim
import geometry as geo
import plots as pt
import numpy as np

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
Adx   = A*dx

cell_indices = np.arange(0, J, 1)
boundary_indices = np.arange(0, J+n_br-1, 1)
#%%
m, p, h, rho, T, gamma = sim.write_OPERA_TD()
N, Jx = p.shape
t = np.arange(0, (N)*dt, dt)

#%%
n_test = 0

for i in range(19):
    pt.plot_scalar(x, p[i], r"$p$ (Pa)", i)

#%%
pt.plot_scalar(x, p[0], r"$p$ (Pa)", 0)
pt.plot_scalar(x, p[18], r"$p$ (Pa)", 19)


#pt.plot_scalar(x, T[0], r"$p$ (Pa)", 0)
#pt.plot_scalar(x, T[19], r"$p$ (Pa)", 19)



pt.plot_scalar(x, rho[0], r"$\rho$ (kg/m$^3$)", n_test)
#pt.plot_scalar_br(x, T[n_test]-273.15, r"$T$ ($^\circ $C)", n_test)
#pt.plot_scalar_br(x, T_w-273.15, r"$T_w$ ($^\circ $C)", 0)
#pt.plot_scalar(x, rho[n_test], r"$\rho~(kg/m^3)$", n_test)
#pt.plot_scalar(x, gamma, r"$\gamma$ (W/m$^2$/K)", n_test)
#pt.plot_flow_br(x_m, m[n_test], r"$m~(kg~m/s^2)$", n_test)

#m_ch = np.mean(m[:,n_br*(J_br+1):], axis=1)
#pt.m_t_plot(t, m, 1)
#pt.h_t_plot(t, h/c_p, r"$h$ (J/kg)")
#m_t_plot(u)

#save_data_animation_flow(m, r"$m~(kg/s)$", dt, "m_branch_pump_opposite_fric.mp4")
#save_data_animation_scalar(h/(geo.h0), r"$h/h_0$", dt, "h_branch_step1.mp4")
#save_data_animation_scalar(T-273.15, r"$T~(\deg C)$", dt, "T_full_geo.mp4")
#save_data_animation_scalar(h, r"$h~(J/kg)$", dt, "h_branch_full.mp4")
#save_data_animation_scalar(rho, r"$\rho~(kg/m^3)$", dt, "rho_branch.mp4")

#%%
p_in = p[n_test, 0:n_br*J_br:J_br]
p_out = p[n_test, J_br-1:n_br*J_br:J_br]

p_diff = p_in-p_out
p_diff_mean = np.mean(p_diff)

#T_diff = T[n_test]-T_w

m_tot = np.sum(A*dx*rho, axis=1)
h_loop = np.sum(A*h*dx, axis=1)
rhoh_loop = np.sum(A*rho*h*dx, axis=1)
p_loop = np.mean(A*p*dx, axis=1)
E_int = np.sum(A*dx*(rho*h-p), axis=1)
EOS = np.sum(rho*h*R/(p*M_m*c_p)/J, axis=1)

#pt.t_plot(t, (m_tot-m_tot[0])/m_tot[0]*100, 
#          r"$\Delta m_{tot}~(\%)$")
#pt.t_plot(t, (E_int-E_int[0])/E_int[0]*100, 
#          r"$\Delta E_{int}~(\%)$")
#pt.t_plot(t, (rhoh_loop-rhoh_loop[0])/rhoh_loop[0]*100,
#          r"$\Delta\left(\sum_j (A \rho h \Delta x)_j\right)~(\%)$")
#pt.t_plot(t, p_loop, 
#          r"$\Delta\left(\sum_j (A p \Delta x)_j\right)~(\%)$")
#pt.t_plot(t, (EOS-1)/1*100, 
#          r"$\Delta\left(\sum_j (\frac{\rho h R}{p M_m c_p})_j\right)~(\%)$")


