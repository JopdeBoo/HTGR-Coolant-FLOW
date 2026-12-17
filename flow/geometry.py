import os
import numpy as np
import read_input as ri
import scipy.interpolate as ip

g = 9.80665  # m/s^2
R = 8.31446261815324  # J/(K mol)
M_m = 4.002602e-3  # kg/mol
c_p = 5.19e3  # J/(kg K)

n_levels   = ri.n_levels
n_channels = ri.n_channels
n_f        = ri.n_f_per_l
level_top  = ri.level_top
level_bot  = ri.level_bottom
x_qps      = ri.x_qps
n_qp       = ri.n_qp

input_path = ri.input_path

dt   = ri.dt
cond = ri.cond

x_m   = np.array([0])
dx_br = np.array([])
L_br  = 0
for i in range(n_levels):
    dx_level = level_top[i]-level_bot[i]
    x_m      = np.append(x_m, np.linspace(L_br, L_br+dx_level, n_f+1)[1:])
    dx_br    = np.append(dx_br, n_f*[dx_level / n_f])
    L_br    += dx_level
x_m = np.tile(x_m, n_channels)
    
n_br  = ri.n_channels
J_br  = n_levels*n_f
J_br_tot  = n_br*J_br
P_w_br    = ri.channel_P_w
radius_br = ri.channel_P_w / (2*np.pi)
area_br   = np.pi * radius_br**2
theta_br  = np.zeros(n_br)

J_seg   = np.rint(ri.L_seg / ri.dx_seg).astype(int)
J_nb    = np.sum(J_seg)
J       = round(J_nb + J_br_tot)
area_nb = np.sum(area_br)
#P_w_seg = np.array([2*np.sqrt(np.pi*area_nb), np.sum(P_w_br), 2*np.sqrt(np.pi*area_nb)])
P_w_seg = np.where(ri.mask_seg==1, np.sum(P_w_br), 2*np.sqrt(np.pi*area_nb))


A   = np.zeros(J)
dx  = np.zeros(J_br_tot)
theta = np.zeros(J_br_tot)
P_w   = np.zeros(J_br_tot)
K   = np.zeros(J_br_tot+n_br)
for i in range(n_br):
    A[i*J_br:(i+1)*J_br]     = np.array(J_br*[area_br[i]])
    dx[i*J_br:(i+1)*J_br]    = dx_br
    P_w[i*J_br:(i+1)*J_br]   = np.array(J_br*[P_w_br[i]])
    theta[i*J_br:(i+1)*J_br] = np.array(J_br*[theta_br[i]])
    #K[i*J_br+1] = 99999
    #K[i*(J_br+1)-1] = 99999

A[J_br_tot:] = area_nb

L   = L_br
T_w = np.zeros(J_br_tot)
pump = np.ones(J_br_tot+n_br)    
mask = np.ones(J_br_tot)  
for i in range(ri.n_seg):
    if i == 0:
        x_m = np.append(x_m, np.linspace(L+ri.dx_seg[i], 
                                       L+ri.L_seg[i]-ri.dx_seg[i], J_seg[i]-1))
        pump = np.append(pump, np.ones(J_seg[i]-1)*ri.pump_seg[i])
        K    = np.append(np.append(K, ri.K_seg[i]),np.zeros(J_seg[i]-2))
    else:
        x_m  = np.append(x_m, np.linspace(L, L+ri.L_seg[i]-ri.dx_seg[i], J_seg[i]))
        pump = np.append(pump, np.ones(J_seg[i])*ri.pump_seg[i])
        K    = np.append(np.append(K, ri.K_seg[i]),np.zeros(J_seg[i]-1))
    dx    = np.append(dx, J_seg[i]*[ri.dx_seg[i]])
    theta = np.append(theta, J_seg[i]*[ri.theta_seg[i]])
    P_w   = np.append(P_w, J_seg[i]*[P_w_seg[i]])
    T_w   = np.append(T_w, J_seg[i]*[ri.T_w_seg[i]])
    mask  = np.append(mask, np.array(J_seg[i]*[ri.mask_seg[i]]))
    
    L    += ri.L_seg[i]
    
D_h = 4*A/P_w
pump[:(J_br+1)*n_br] = 0


def neighbour_to_scalar(indices):
    left_scalar = len(indices)*[None]
    right_scalar = len(indices)*[None]
    right_momentum = len(indices)*[None]
    left_momentum = len(indices)*[None]
    for j in indices:
        if j%J_br == 0 and j < n_br*J_br:
            left_scalar[j] = J - 1
        elif j == n_br*J_br:
            left_scalar[j] = np.arange(J_br-1, n_br*J_br, J_br)
        else:
            left_scalar[j] = j - 1
        
        if j%J_br == J_br - 1 and j < n_br*J_br:
            right_scalar[j] = n_br * J_br
        elif j == J - 1:
            right_scalar[j] = np.arange(0, n_br*J_br, J_br)
        else:
            right_scalar[j] = j + 1
        
        if j < n_br*J_br:
            left_momentum[j] = j + j//J_br
        elif j == n_br*J_br:
            left_momentum[j] = np.arange(J_br, n_br*(J_br+1), J_br+1)
        else: 
            left_momentum[j] = j + n_br - 1
        
        if j < n_br*J_br:
            right_momentum[j] = j + j//J_br + 1
        elif j == J-1:
            right_momentum[j] = np.arange(0, n_br*(J_br+1), J_br+1)
        else: 
            right_momentum[j] = j + n_br
    return left_scalar, right_scalar, left_momentum, right_momentum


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


def x_scalar(x_m):
    x = scalar_average(x_m)
    x[-1] = (x_m[-1] + L) / 2
    return x

scalar_indices = np.arange(0, J, 1)
ls2s, rs2s, lm2s, rm2s = neighbour_to_scalar(scalar_indices)
x = x_scalar(x_m)

m_br = 1.95e-3
p0 = 4e6

# Define initial inlet and outlet temperature
h_in = (260 + 273.15)*c_p
h_out = (720 + 273.15)*c_p
h_int = ip.interp1d([0, L_br], [h_in, h_out])
h_core = h_int(x[:n_br*J_br])

m_init = np.zeros(J+n_br-1)
p_init = np.zeros(J)
h_init = np.zeros(J)

h_heat_exch = np.ones(len(np.where(mask[n_br*J_br:] == 1)[0]))*(300+273.15)*c_p#np.flip(np.linspace(h_in, h_out, len(np.where(mask[n_br*J_br:] == 1)[0])), axis=0)

heat_exch = False
heat_j = 0
for j in range(n_br*J_br,J):
    if mask[j] == 0 and not heat_exch:
        h_init[j] = h_out
    elif mask[j] == 0 and heat_exch:
        h_init[j] = h_in
    elif mask[j] == 1:
        h_init[j] = h_heat_exch[heat_j]
        heat_exch = True
        heat_j += 1

# Define initial conditions
m_init[:n_br*(J_br+1)] = m_br
m_init[n_br*(J_br+1):] = m_br*n_br
p_init[:] = p0
h_init[:n_br*J_br] = h_core


T_init = h_init/c_p - 273.15
T_mean = np.sum(T_init*A*dx/np.sum(A*dx))

# Optionally replace the analytic initial guess above by a stored state
# (m_SS2.txt, p_SS2.txt, h_SS2.txt in the working directory). If the files
# are missing, or do not match the current grid, the analytic guess is used.
init_files = {"m": "m_SS2.txt", "p": "p_SS2.txt", "h": "h_SS2.txt"}
init_from_file = False
if all(os.path.isfile(fname) for fname in init_files.values()):
    m_file = np.loadtxt(init_files["m"])
    p_file = np.loadtxt(init_files["p"])
    h_file = np.loadtxt(init_files["h"])
    if m_file.shape == m_init.shape and p_file.shape == p_init.shape \
            and h_file.shape == h_init.shape:
        m_init, p_init, h_init = m_file, p_file, h_file
        init_from_file = True
    else:
        print("Warning: *_SS2.txt files do not match the current grid; "
              "using the analytic initial state instead.")

rho_init = p_init * M_m * c_p / (R * h_init)  # Ideal gas law
