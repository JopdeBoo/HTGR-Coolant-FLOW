import os
import numpy as np
import geometry as geo
import read_input as ri
import scipy.sparse as sp
import scipy.sparse.linalg  # makes sp.linalg available
import scipy.interpolate as ip
import sys

input_path = geo.input_path

g = 9.80665  # m/s^2
R = 8.31446261815324  # J/(K mol)
M_m = 4.002602e-3  # kg/mol
c_p = 5.19e3  # J/(kg K)

n_br = geo.n_br
dx_br = geo.dx_br  # m
L_br = geo.L_br  # m
J_br = geo.J_br
cond = geo.cond

A = geo.A
L = geo.L
x_m = geo.x_m
x = geo.x
J = geo.J
dt = geo.dt
dx = geo.dx
theta = geo.theta
D_h = geo.D_h
P_w = geo.P_w
T_w = geo.T_w
mask = geo.mask
Adx = A*dx
pump = geo.pump
K = geo.K

n_levels   = geo.n_levels
n_channels = geo.n_channels
n_f        = geo.n_f
n_qp       = geo.n_qp
x_qps      = geo.x_qps

# Time discretisation coefficients (a0, a1, a2): every time derivative is
# discretised as (a0*phi^{n+1} + a1*phi^n + a2*phi^{n-1}) / (2*dt).
BDF2 = (3.0, -4.0, 1.0)  # Second-order backward differentiation (default)
BDF1 = (2.0, -2.0, 0.0)  # Backward Euler, used for the very first time step

scalar_indices = np.arange(0, J, 1)
momentum_indices = np.arange(0, J+n_br-1, 1)

def simulate(mode, N=5000, eps_h=1e-6, eps_m=1e-10, eps_rho=1e-14):
    # Initialise arrays for saving simulation results. Row 0 holds time level
    # n-1 and row 1 time level n of the starting state.
    m   = np.zeros((N+2,J+n_br-1))
    p   = np.zeros((N+2,J))
    h   = np.zeros((N+2,J))
    rho = np.zeros((N+2,J))
    
    # Read input file for wall temperatures inside the core
    T_w[:n_br*J_br] = T_w_read_input()
    
    # Load the starting state. On a cold start (no restart files) both rows
    # hold the initial state and the first step is taken with BDF1.
    cold_start, m[:2], p[:2], h[:2], rho[:2] = initial()
    
    n = 1      # Index of the last known time level
    steps = 0  # Number of time steps taken in this call
    # Start loop over time
    print("Simulating flow...")
    while True:
        if mode == "TD" and steps >= cond:
            break
        if n >= N + 1:
            if mode == "SS":
                print(f"\n Warning: steady state not reached within {N} "
                      "time steps.")
            break
        # Backward Euler for the first step of a cold start, BDF2 otherwise
        a = BDF1 if (cold_start and steps == 0) else BDF2
        
        # Define previous-time step values
        h_prev    = h[n]
        p_prev    = p[n]
        m_prev    = m[n]
        rho_prev  = rho[n]
        
        # Define time step parameters of two time steps back
        h_prev2   = h[n-1]
        p_prev2   = p[n-1]
        m_prev2   = m[n-1]
        rho_prev2 = rho[n-1]
        
        # Define current-iteration values as last time step values
        h_k   = h[n]
        p_k   = p[n]
        m_k   = m[n]
        rho_k = rho[n]
        
        converged = False
        k=0
        name = 0
        res = 0
        rho_uw = upwind_rho(m_k, rho_k)
        while not converged:
            if k > 1000:  # If too many iterations: stop
                raise Exception(f"Error: Algorithm did not converge at time \
step {n}. \n {name}={res}")   

            C_max = Courant(rho_uw, n, m_k, k)  # Check if Courant limit is exceeded
            
            k += 1  # Increase iteration value by one
            if k==1 and steps==0:
                f_k, mu, Re = friction(m_k, h_k)  # Calculate friction coefficient
                gamma, Nu, k_th = heat_transfer(Re, mu, p_k, h_k, f_k) # Calculate heat transfer coefficient
              
            # Solve equations for predicted enthalpy, density and mass flow
            h_star, q_accent = enthalpy_balance(m_k, rho_prev, rho_prev2, h_prev,
                                        h_prev2, p_k, p_prev, p_prev2, gamma, T_w, a)
            rho_star    = equation_of_state(p_k, h_star)
            m_star      = momentum_balance(m_prev, m_prev2, m_k, p_k, rho_k, f_k, a)
            
            # Solve pressure correction equation
            p_correction = pressure_correction(rho_star, rho_prev, rho_prev2, 
                                               h_star, p_k, m_star, a)
            
            # Apply corrections to all quantities
            m_next, h_next, rho_next, p_next = \
                corrections(p_correction, m_k, m_star, h_k, h_star, rho_k, rho_star, p_k, 
                            rho_prev, rho_prev2, a)
            
            # Check for convergence
            if k>1:
                converged, res, name, f_k, gamma, rho_uw = convergence_check(
                    rho_next, rho_prev, rho_prev2, p_next, p_prev, p_prev2, 
                    m_next, m_prev, m_prev2, h_next, h_prev, h_prev2, 
                    eps_h, eps_m, eps_rho, T_w, n, res, name, a)
            
            if not converged:
                h_k   = h_next
                p_k   = p_next
                m_k   = m_next
                rho_k = rho_next
        m[n+1]   = m_next
        p[n+1]   = p_next
        h[n+1]   = h_next
        rho[n+1] = rho_next
        
        T_last = h[n:]/c_p
        p_mean = np.sum(Adx*p[n+1]/np.sum(Adx))
        T_mean = np.sum(T_last[1]*Adx/np.sum(Adx))
        T_core = np.sum(T_last[1,:n_br*J_br]*Adx[:n_br*J_br]/np.sum(Adx[:n_br*J_br]))
        T_IHE  = np.sum(T_last[1,n_br*J_br:]*Adx[n_br*J_br:]/np.sum(Adx[n_br*J_br:]))
        dTdt = np.sum(np.abs(T_last[1]*Adx/np.sum(Adx) - T_last[0]*Adx/np.sum(Adx)))/dt
        q_core = np.sum(q_accent[:J_br*n_br])
        q_IHE = np.sum(q_accent[J_br*n_br:])
        Eint_prev = np.sum(A*dx*(rho[n]*h[n]-p[n]))
        Eint = np.sum(A*dx*(rho[n+1]*h[n+1]-p[n+1]))
        dEint = (Eint-Eint_prev)/dt
        sys.stdout.write("\033[K")
        print("\r", f"k = {k}, n={steps+1}, C={C_max:.3f}, dTdt={dTdt:.3f}, T_avg={T_mean:.3f}, T_core={T_core:.3f}, T_IHE={T_IHE:.3f}, dEint={dEint:.0f}, q_tot={q_core+q_IHE:.0f}, p_mean={p_mean:.1f}, q_core={q_core:.1f}, q_IHE={q_IHE:.1f}", end='')
        steps += 1
        n += 1
        if mode == "SS" and dTdt < cond:
            break
    # Row 0 only holds time level n-1 of the starting state and is dropped:
    # the returned arrays start at the starting state and end at the last
    # computed time step.
    m   = m[1:n+1]
    p   = p[1:n+1]
    h   = h[1:n+1]
    rho = rho[1:n+1]
    T = h/c_p
    return m, p, h, rho, T, gamma


def enthalpy_balance(m_k, rho_prev, rho_prev2, h_prev, h_prev2, p_k, p_prev, 
                     p_prev2, gamma, T_w, a=BDF2):
    a0, a1, a2 = a
    row     = np.full(J*3+2*n_br, np.nan)  # Row-indications of matrix entries
    col     = np.full(J*3+2*n_br, np.nan)  # Column-indications of matrix entries
    data    = np.full(J*3+2*n_br, np.nan)  # Entries of matrix
    counter = 0
    
    rhoh_prev = Adx / (2*dt) * (a1*rho_prev*h_prev + a2*rho_prev2*h_prev2) 
    q_accent  = gamma * P_w * dx * T_w  # h-independent term of Newton cooling
    dpdt      = Adx / (2*dt) * (a0*p_k + a1*p_prev + a2*p_prev2)
    b         = - rhoh_prev + q_accent + dpdt  # Array with h-independent terms of each cell
    
    dhdt = Adx / (2*dt) * (-a1*rho_prev - a2*rho_prev2)
    cool = gamma * P_w * dx / c_p  # h-coefficient for Newton cooling term
    for j in range(J):
        rm = rm2s[j]  # Right momentum cell
        lm = lm2s[j]  # Left momentum cell
        
        m_left  = m_k[lm]
        m_right = m_k[rm]
        
        n_rm = length(rm)
        n_lm = length(lm)
        
        # Initialise coefficients of enthalpies at the central cell C, and the 
        # right and left cells R and L
        coeff_C = dhdt[j] + cool[j]
        coeff_R = np.zeros(n_rm)
        coeff_L = np.zeros(n_lm)
        
        # Check if the right boundary of the cell is a branching junction
        if n_rm == 1:
            m_right_tot = m_k[rm]
            uw_r = uw_s(m_k, rm)  # Find upwind scalar cell from right momentum cell
            if uw_r == j:
                coeff_C += m_right
            else:
                coeff_R += m_right
        else:
            # Find upwind scalaar cells from right momentum cells
            m_right_tot = np.sum(m_k[rm])
            uw_r = [uw_s(m_k, boundary) for boundary in rm]
            for i in range(n_rm):  # For each momentum cell adjust upwind scalar
                                   # cell coefficient accordingly
                if uw_r[i] == j:
                    coeff_C += m_right[i]
                else:
                    coeff_R[i] += m_right[i]
        
        # Check if the left boundary of the cell is a branching junction
        if n_lm == 1:
            m_left_tot = m_k[lm]
            uw_l = uw_s(m_k, lm)  # Find upwind scalar cell from left momentum cell
            if uw_l == j:
                coeff_C -= m_left
            else:
                coeff_L -= m_left
        else:
            # Find upwind scalar cells from left momentum cells
            m_left_tot = np.sum(m_k[lm])
            uw_l = [uw_s(m_k, boundary) for boundary in lm]
            for i in range(n_lm):  # For each momentum cell adjust upwind scalar
                                   # cell coefficient accordingly
                if uw_l[i] == j:
                    coeff_C -= m_left[i]
                else:
                    coeff_L[i] -= m_left[i]
        
        coeff_C -= m_right_tot - m_left_tot
        
        # Add matrix columns, rows and entries to corresponding arrays
        rows = 1 + n_rm + n_lm
        
        col[counter]  = j
        data[counter] = coeff_C
        
        col[counter+1:counter+1+n_rm]  = uw_r
        data[counter+1:counter+1+n_rm] = coeff_R
        
        col[counter+1+n_rm:counter+rows]  = uw_l
        data[counter+1+n_rm:counter+rows] = coeff_L
        
        row[counter:counter+rows] = j
        counter += rows
    
    data   = data[:counter]
    row    = row[:counter]
    col    = col[:counter]

    M      = sp.csc_matrix((data, (row, col)), shape = (J, J))  # Construct sparse matrix
    h_star = sp.linalg.spsolve(M, b)  # Solve linear system
    return h_star, gamma*P_w*dx*(T_w-h_star/c_p)


def momentum_balance(m_prev, m_prev2, m_k, p, rho, f, a=BDF2):
    a0, a1, a2 = a
    # Calculate density at momentum cells by taking average
    rho_uw = upwind_rho(m_k, rho)
    A_rho_uw = A_m*rho_uw
    u = m_k / A_rho_uw
    
    row  = np.zeros((J+n_br-1)*3+3*n_br)  # Row-indications of matrix entries
    col  = np.zeros((J+n_br-1)*3+3*n_br)  # Column-indications of matrix entries
    data = np.zeros((J+n_br-1)*3+3*n_br)  # Entries of matrix
    counter = 0
    
    grav = A_rho_uw * dx_m * g * cos_m # kg m s^-2
    dmdt = dx_m / (2*dt) * (a1*m_prev + a2*m_prev2)
    b    = - dmdt + grav + pump * A_m * dx_m  # Array with m-independent terms of each cell
    
    friction = f * dx_m * np.abs(u) / (2 * D_h_m)
    
    dxdt     = a0*dx_m/(2*dt)
    
    u_right = (J+n_br-1)*[0]
    u_left  = (J+n_br-1)*[0]
    for j in range(J + n_br - 1):
        ls = ls2m[j]  # Left scalar cell
        rs = rs2m[j]  # Right scalar cell
        lm = lm2m[j]  # Left momentum cell
        rm = rm2m[j]  # Right momentum cell
        
        # Flow velocity at right boundary
        if j == J+n_br-2:
            u_right[j] = np.array(u_left[0:n_br*(J_br+1):J_br+1])
        else:
            u_right[j] = (u[j] + u[rm]) / 2
        
        # Flow velocity at left boundary
        if j == n_br*(J_br+1):
            u_left[j] = np.array(u_right[J_br:n_br*(J_br+1):J_br+1])
        else:
            u_left[j] = (u[j] + u[lm]) / 2
        
        b[j] -= A_m[j] * (p[rs] - p[ls])  # dpdx
        
        n_r = length(rm)
        n_l = length(lm)
        
        if in_branch_m(j) and not in_branch_m(rm):
            if m_k[j] >= 0:
                K[j], u_ref = 1.0, u_left[j]
            else:
                K[j], u_ref = 0.5, u_left[j]
        elif in_branch_m(j) and not in_branch_m(lm):
            if m_k[j] >= 0:
                K[j], u_ref = 0.5, u_right[j]
            else:
                K[j], u_ref = 1.0, u_right[j]
        else:
            u_ref = u[j]
        form = K[j] * np.abs(u_ref) / 2
        
        # Initialise coefficients of mass flow rates at the central cell C, and 
        # the right and left cells R and L
        coeff_C = dxdt[j] + friction[j] + form
        coeff_R = np.zeros(n_r)
        coeff_L = np.zeros(n_l)        
        if in_branch_m(j) and not in_branch_m(rm):
            if u_right[j] >= 0:  # Upwind
                coeff_C += u_right[j]
            else:
                coeff_R += u_right[j] * A_right[j] / A_br_sum
        elif j == J+n_br-2:
            # Find upwind cells for all branch junction entries/exits
            i_c = np.where(u_right[j] >= 0)
            i_r = np.where(u_right[j] < 0)
            
            coeff_C += np.sum(u_right[j][i_c] * A_left[rm[i_c]] / A_br_sum)
            coeff_R[i_r] += u_right[j][i_r]
        else:
            if u_right[j] >= 0:  # Upwind
                coeff_C += u_right[j]
            else:
                coeff_R += u_right[j]
            
        if in_branch_m(j) and not in_branch_m(lm):
            if u_left[j] >= 0:  # Upwind
                coeff_L -= u_left[j] * A_left[j] / A_br_sum
            else:
                coeff_C -= u_left[j]
        elif j == n_br*(J_br+1):
            # Find upwind cells for all branch junction entries/exits
            i_c = np.where(u_left[j] < 0)
            i_l = np.where(u_left[j] >= 0)
            
            coeff_C -= np.sum(u_left[j][i_c] * A_right[lm[i_c]] / A_br_sum)
            coeff_L[i_l] -= u_left[j][i_l]
        else:
            if u_left[j] >= 0:  # Upwind
                coeff_L -= u_left[j]
            else:
                coeff_C -= u_left[j]
        
        # Add matrix columns, rows and entries to corresponding arrays
        rows = 1 + n_r + n_l
        
        col[counter:counter+1]  = j
        data[counter:counter+1] = coeff_C
        
        col[counter+1:counter+1+n_r]  = rm
        data[counter+1:counter+1+n_r] = coeff_R
        
        col[counter+1+n_r:counter+rows]  = lm
        data[counter+1+n_r:counter+rows] = coeff_L
        
        row[counter:counter+rows] = j
        counter += rows
        
    data   = data[:counter]
    row    = row[:counter]
    col    = col[:counter]
    
    # Construct sparse matrix and solve linear system
    M      = sp.csc_matrix((data, (row, col)), shape = (J+n_br-1, J+n_br-1))
    m_star = sp.linalg.spsolve(M, b)
    return m_star


def pressure_correction(rho_star, rho_prev, rho_prev2, h, p, m, a=BDF2):
    a0, a1, a2 = a
    row  = np.full(J*3+2*n_br, np.nan)  # Row-indications of matrix entries
    col  = np.full(J*3+2*n_br, np.nan)  # Column-indications of matrix entries
    data = np.full(J*3+2*n_br, np.nan)  # Entries of matrix
    counter = 0
    
    rho_diff = Adx / (2*dt) * (a0*rho_star + a1*rho_prev + a2*rho_prev2)
    b = - rho_diff  # Array with p'-independent terms of each cell
    
    rho_prime = Adx / (2*dt) * (a0*M_m*c_p)/(R*h) * (1 - p/h * (a0/(-a1*rho_prev - a2*rho_prev2)))
    for j in range(J):
        lm = lm2s[j]  # Left momentum cell
        rm = rm2s[j]  # Right momentum cell
        rs = rs2s[j]  # Right scalar cell
        ls = ls2s[j]  # Left scalar cell
        
        n_rs = length(rs)  # Number of right-neighbouring scalar cells
        n_ls = length(ls)  # Number of left-neighbouring scalar cells
        
        if n_rs == 1:
            m_right_tot = m[rm]
        else:
            m_right_tot = np.sum(m[rm])
        
        if n_ls == 1:
            m_left_tot = m[lm]
        else:
            m_left_tot = np.sum(m[lm])
            
        m_diff  = m_right_tot - m_left_tot
        b[j]   -= m_diff
        
        Adtdx_r = 2/a0 * A_m[rm] * dt / dx_m[rm]
        Adtdx_l = 2/a0 * A_m[lm] * dt / dx_m[lm]
        
        # Compute coefficients of mass flow rates at the central cell C, and 
        # the right and left cells R and L
        coeff_C = rho_prime[j] + summ(Adtdx_r) + summ(Adtdx_l)
        coeff_R = - Adtdx_r
        coeff_L = - Adtdx_l
        
        # Add matrix columns, rows and entries to corresponding arrays
        rows = 1 + n_ls + n_rs
        
        col[counter]  = j
        data[counter] = coeff_C
        
        col[counter+1:counter+1+n_rs]  = rs
        data[counter+1:counter+1+n_rs] = coeff_R
        
        col[counter+1+n_rs:counter+rows]  = ls
        data[counter+1+n_rs:counter+rows] = coeff_L
        
        row[counter:counter+rows] = j
        counter += rows
        
    data = data[:counter]
    row = row[:counter]
    col = col[:counter]
    
    # Construct sparse matrix and solve linear system
    M = sp.csc_matrix((data, (row, col)), shape = (J, J))
    p_correction = sp.linalg.spsolve(M, b)
    return p_correction
        
        
def corrections(p_correction, m_k, m_star, h_k, h_star, rho_k, rho_star, p_star, 
                rho_prev, rho_prev2, a=BDF2):
    a0, a1, a2 = a
    # Initialise the arrays with corrections to each variable
    m_correction = np.zeros(J+n_br-1)
    h_correction = np.zeros(J)
    rho_correction = np.zeros(J)
    
    Adtdx = A_m * (2*dt) / (a0*dx_m)
    # Calculate corrections
    for j in range(J+n_br-1):
        p_diff = p_correction[rs2m[j]] - p_correction[ls2m[j]]
        m_correction[j] = - Adtdx[j] * p_diff
    h_correction = a0*p_correction / (-a1*rho_prev - a2*rho_prev2)
    rho_correction = M_m*c_p/(R*h_star) * \
        (1 - p_star/h_star*(a0 / (-a1*rho_prev - a2*rho_prev2)))*p_correction
    
    # Apply corrections
    m_next   = m_star + m_correction
    h_next   = h_star + h_correction
    rho_next = rho_star + rho_correction
    p_next   = p_star + p_correction
    return m_next, h_next, rho_next, p_next        


def Courant(rho_uw, n, m_k, k):
    C       = m_k*dt/(A_m*rho_uw*dx_m)  # Courant number for all momentum cells
    C_max   = np.max(np.abs(C))         # Find max Courant number   
    if C_max >= 10:                     # Check for exceeding Courant Limit
        C_index = np.argmax(np.abs(C)) 
        print(f"Warning: C > 10 at time step {n} (k={k}): C = {C_max}, \
A = {A_m[C_index]}, dx = {dx_m[C_index]}")
    return C_max
    

def heat_transfer(Re, mu, p, h, f):
    T     = h/c_p
    k_th  = 2.682e-3 * (1 + 1.123e-8*p) * T**(0.71 * (1 - 2e-9*p))  # Thermal diffusivity
    Pr    = c_p * mu / k_th  # Prandtl number
    Nu    = Nusselt(Pr, Re, f)  # Nusselt number
    gamma = Nu * k_th / D_h * mask  # Heat transfer coefficient
    return gamma, Nu, k_th
   

def Nusselt(Pr, Re, f):
    Nu   = np.zeros(J)
    Re_s = scalar_average(Re)  # Find Reynold number at scalar nodes
    f_s  = scalar_average(f)   # Find friction factor at scalar nodes
    
    # Pre-define terms of transitional regime
    RePr = Re_s * Pr
    exp  = 1 / 4.364**2 * np.exp((2200-Re_s)/365)
    frac = (0.079 * np.sqrt(f_s/8) * RePr) / (1 + Pr**0.8)**(5/6)
    
    # Pre-define terms of turbulent regime
    fRePr = f_s/8 * (Re_s - 1e3) * Pr
    fPr   = 12.7 * np.sqrt(f_s/8) * (Pr**(2/3) - 1)
    
    # Define Nusselt relations for different flow regimes
    Nu_lam   = 4.364
    Nu_trans = (4.364**10 + (exp + (6.3 + frac)**-2)**-5)**(1/10)
    Nu_turb  = fRePr / (1 + fPr)
    
    # Compute smooth Nusselt relation over all flow regimes
    Nu = Nu_lam + smooth(Re_s, 2100)*(Nu_trans - Nu_lam) \
                + smooth(Re_s, 3000)*(Nu_turb - Nu_trans)
    return Nu

def smooth(x, x_trans, K=0.005):
    smoothening = (1 + np.tanh(K*(x - x_trans))) / 2
    return smoothening
        
def friction(m, h):
    T = h/c_p
    mu = 3.674e-7 * np.sign(T) * np.abs(T)**(0.7)  # Dynamic viscosity
    mu_m = momentum_average(mu)  # Dynamic viscosity at momentum nodes
    Re = np.abs(m)*D_h_m/(A_m*mu_m)  # Reynolds number
    
    # Darcy friction factor for the different flow regimes (Thesis Eq. 2.14):
    # laminar 64/Re (0 for Re < 1e-3), Blasius 0.316 Re^-1/4 from Re = 2100
    # and 0.184 Re^-1/5 from Re = 3e4. The laminar-turbulent jump at Re = 2100
    # (~50 %) stalls the iterations when channels cross it (e.g. during flow
    # reversal), so the regimes are blended with the same tanh smoothing as
    # the Nusselt number (Thesis App. B).
    Re_safe = np.maximum(Re, 1e-3)
    f_lam = np.where(Re < 1e-3, 0, 64/Re_safe)
    f_bla = 0.316 * Re_safe**(-0.25)
    f_mca = 0.184 * Re_safe**(-0.2)
    f = f_lam + smooth(Re, 2.1e3)*(f_bla - f_lam) \
              + smooth(Re, 3e4)*(f_mca - f_bla)
    
    #f = np.zeros(len(m))
    return f, mu, Re


def equation_of_state(p, h):
    rho = p * M_m * c_p / (R * h)  # Use ideal gas law
    return rho


def convergence_check(rho, rho_prev, rho_prev2, p, p_prev, p_prev2, m, m_prev, 
                       m_prev2, h, h_prev, h_prev2, eps_h, eps_m, eps_rho, T_w,
                       n, res, name, a=BDF2):
    a0, a1, a2 = a
    f, mu, Re = friction(m, h)  # Calculate friction factor
    gamma, Nu, k_th = heat_transfer(Re, mu, p, h, f)  # Calculate heat transfer coefficient
    rho_uw    = upwind_rho(m, rho)
    A_rho_uw = A_m * rho_uw
    
    Adxdt = Adx / (2*dt)
    u     = m/A_rho_uw
    
    dmdx   = np.zeros(J)
    drhodt =  Adxdt * (a0*rho + a1*rho_prev + a2*rho_prev2)
    
    dhdt     = Adxdt * (a0*rho*h + a1*rho_prev*h_prev + a2*rho_prev2*h_prev2)
    hm_r     = np.zeros(J)
    hm_l     = np.zeros(J)
    q_accent = gamma * P_w * (T_w - h/c_p) * dx
    dpdt     = Adxdt * (a0*p + a1*p_prev + a2*p_prev2)
    for j in range(J):
        lm = lm2s[j]  # Left momentum cell
        rm = rm2s[j]  # Right momentum cell
        rs = rs2s[j]  # Right scalar cell
        ls = ls2s[j]  # Left scalar cell
        
        dmdx[j] = - (summ(m[rm]) - summ(m[lm]))
        
        # Compute enthalpy convection at right boundary
        if np.isscalar(rm):
            if u[rm] >= 0:
                hm_r[j] = h[j] * m[rm]
            else:
                hm_r[j] = h[rs] * m[rm]
        else:
            uw_r = [uw_s(u, boundary) for boundary in rm]
            for i in range(len(rm)):
                if uw_r[i] == j:
                    hm_r[j] += h[j] * m[rm[i]]
                else:
                    hm_r[j] += h[rs[i]] * m[rm[i]]
        
        # Compute enthalpy convection at left boundary
        if np.isscalar(lm):
            if u[lm] >= 0:
                hm_l[j] = h[ls] * m[lm]
            else:
                hm_l[j] = h[j] * m[lm]
        else:
            uw_l = [uw_s(u, boundary) for boundary in lm]
            for i in range(len(lm)):
                if uw_l[i] == j:
                    hm_l[j] += h[j] * m[lm[i]]
                else:
                    hm_l[j] += h[ls[i]] * m[lm[i]]
    rho_res = np.max(np.abs(drhodt - dmdx))
    h_res   = np.max(np.abs(dhdt + hm_r - hm_l - q_accent - dpdt))
    
    #print("R_r =",rho_res)
    if rho_res > eps_rho:
        return False, rho_res, "R_rho", f, gamma, rho_uw
    #print("R_h =",h_res)
    if h_res > eps_h:
        return False, h_res, "R_h", f, gamma, rho_uw
    
    dmdt  = dx_m/(2*dt) * (a0*m + a1*m_prev + a2*m_prev2)
    mu_C  = np.zeros(J+n_br-1)
    mu_R  = np.zeros(J+n_br-1)
    dpdx  = np.zeros(J+n_br-1)
    fric  = f * dx_m * m * np.abs(u) / (2 * D_h_m)
    grav  = A_rho_uw * dx_m * cos_m * g
    force = pump * A_m * dx_m
    form = np.zeros(J+n_br-1)
    
    u_right = (J+n_br-1)*[0]
    u_left  = (J+n_br-1)*[0]
    for j in range(J+n_br-1):
        rs = rs2m[j]
        ls = ls2m[j]
        rm = rm2m[j]
        lm = lm2m[j]
        
        # Flow velocity at right boundary
        if j == J+n_br-2:
            u_right[j] = np.array(u_left[0:n_br*(J_br+1):J_br+1])
        else:
            u_right[j] = (u[j] + u[rm]) / 2
        
        # Flow velocity at left boundary
        if j == n_br*(J_br+1):
            u_left[j] = np.array(u_right[J_br:n_br*(J_br+1):J_br+1])
        else:
            u_left[j] = (u[j] + u[lm]) / 2
        
        if in_branch_m(j) and not in_branch_m(rm):
            if m[j] >= 0:
                u_ref = u_left[j]
            else:
                u_ref = u_left[j]
        elif in_branch_m(j) and not in_branch_m(lm):
            if m[j] >= 0:
                u_ref = u_right[j]
            else:
                u_ref = u_right[j]
        else:
            u_ref = u[j]
        form[j] = K[j] * np.abs(u_ref) * m[j] / 2
        
        # Compute momentum convection at right boundary
        if in_branch_m(j) and not in_branch_m(rm):
            if u_right[j] >= 0:
                mu_R[j] = m[j] * u_right[j]
            else:
                mu_R[j] = (m[rm] * A_right[j] / A_br_sum) * u_right[j]
        elif j == J+n_br-2:
            right_flow = np.where(u_right[j] >= 0)
            left_flow = np.where(u_right[j] < 0)
            
            mu_R[j] += np.sum(u_right[j][right_flow] * (m[j] * A_left[rm[right_flow]] / A_br_sum))
            mu_R[j] += np.sum(u_right[j][left_flow] * m[rm][left_flow])
        else:
            if u_right[j] >= 0:
                mu_R[j] = u_right[j] * m[j]
            else:
                mu_R[j] = u_right[j] * m[rm]
           
        # Compute momentum convection at left boundary
        if in_branch_m(j) and not in_branch_m(lm):
            if u_left[j] >= 0:
                mu_C[j] = u_left[j] * (m[lm] * A_left[j] / A_br_sum)
            else:
                mu_C[j] = u_left[j] * m[j]
        elif j == n_br*(J_br+1):
            left_flow = np.where(u_left[j] < 0)
            right_flow = np.where(u_left[j] >= 0)
            
            mu_C[j] += np.sum(u_left[j][left_flow] * (m[j] * A_right[lm[left_flow]] / A_br_sum))
            mu_C[j] += np.sum(u_left[j][right_flow] * m[lm][right_flow])
        else:
            if u_left[j] >= 0:
                mu_C[j] = u_left[j] * m[lm]
            else:
                mu_C[j] = u_left[j] * m[j]
        dpdx[j]  = A_m[j] * (p[rs] - p[ls])
    m_res = np.max(np.abs(dmdt + mu_R - mu_C + dpdx + fric + form - grav - force))
    
    #print("R_m =", m_res)
    if m_res > eps_m:
        return False, m_res, "R_m", f, gamma, rho_uw
    return True, res, name, f, gamma, rho_uw


def T_w_read_input():
    f = open(ri.input_file("results_Twall_SS2"))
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


def write_coupling_files(T, gamma):
    """Write the helium temperature and heat transfer coefficient of the last
    time step for OPERA, interpolated to the quadrature points of each level."""
    x_ext = np.concatenate(([0], x[:J_br], [L_br]))
    x_level = np.abs(((geo.level_top + geo.level_bot) / 2) - L_br)

    T_final = T[-1,:J_br*n_br].reshape(n_br, J_br)-273.15
    T_final = np.c_[T_final[:,0], T_final, T_final[:,-1]]
    T_ip = ip.interp1d(x_ext, T_final)
    T_out = T_ip(x_qps)

    gamma_final = gamma[:J_br*n_br].reshape(n_br, J_br)
    gamma_final = np.c_[gamma_final[:,0], gamma_final, gamma_final[:,-1]]
    gamma_ip = ip.interp1d(x_ext, gamma_final)
    gamma_qps = gamma_ip(x_qps)
    gamma_level = gamma_ip(x_level)

    print("\nWriting T_helium and gamma files...")
    
    qp_labels_T = " ".join(f"T_coolant(qp{q+1})" for q in range(n_qp))
    qp_labels_g = " ".join(f"gamma(qp{q+1})" for q in range(n_qp))
    header = (f"{n_levels} \t\t\t\t\t\t ! number of levels\n"
              f"    {n_channels} \t\t\t\t\t\t ! number of coolant channels\n"
              f"    {n_f}\t\t\t\t\t\t ! number of quad point per level\n\n")
    with open("Thelium_input", "w") as f, \
         open("gamma_channel_input", "w") as f2, \
         open("gamma_level", "w") as f3:
        f.write(header + f"    ! level channel {qp_labels_T}\n")
        f2.write(header + f"    ! level channel {qp_labels_g}\n")
        f3.write(header + "    ! level channel gamma\n")
        for i in range(n_levels):
            for j in range(n_br):
                T_line = T_out[j,i*n_qp:(i+1)*n_qp]
                gamma_line = gamma_qps[j,i*n_qp:(i+1)*n_qp]
                gamma_l = gamma_level[j,i]
                
                f.write(f"{i+1} {j+1} ")
                f2.write(f"{i+1} {j+1} ")
                f3.write(f"{i+1} {j+1} {gamma_l}\n")
                for k in range(n_qp):
                    f.write(str(T_line[k])+" ")
                    f2.write(str(gamma_line[k])+" ")
                f.write("\n")
                f2.write("\n")


def write_restart_files(m, p, h, rho):
    """Save the last two time levels so the next call can continue with BDF2."""
    print("Writing last two timestep values to files...")
    np.savetxt("m_prev.txt", m[-1])
    np.savetxt("m_prev2.txt", m[-2])
    np.savetxt("p_prev.txt", p[-1])
    np.savetxt("p_prev2.txt", p[-2])
    np.savetxt("rho_prev.txt", rho[-1])
    np.savetxt("rho_prev2.txt", rho[-2])
    np.savetxt("h_prev.txt", h[-1])
    np.savetxt("h_prev2.txt", h[-2])


def write_OPERA_SS(tol, N=5000):
    m, p, h, rho, T, gamma = simulate("SS", N)
    
    T_diff = np.mean(np.abs(T[-1,J_br-1:J_br*n_br:J_br] \
                               - T[0,J_br-1:J_br*n_br:J_br])) < tol
    print(f"\n Steady state reached = {T_diff}")

    with open("T_diff", "w") as f4:
        f4.write(f"T_diff='{int(T_diff)}'")  
    
    write_coupling_files(T, gamma)
    write_restart_files(m, p, h, rho)
    print("FLOW done.")
    return m, p, h, rho, T, gamma


def write_OPERA_TD(save_step=None):
    """Advance FLOW by `cond` time steps and write the OPERA coupling and
    restart files. If save_step is given (e.g. the OPERA time step number),
    the final m, p and T are also saved as m_TD<save_step>, p_TD<save_step>
    and T_TD<save_step>, the files read by scripts/transient/analysis_transient.py."""
    m, p, h, rho, T, gamma = simulate("TD")
    
    if save_step is not None:
        np.savetxt(f"T_TD{save_step}", T[-1])
        np.savetxt(f"p_TD{save_step}", p[-1])
        np.savetxt(f"m_TD{save_step}", m[-1])
    
    write_coupling_files(T, gamma)
    write_restart_files(m, p, h, rho)
    print("FLOW done.")
    return m, p, h, rho, T, gamma


RESTART_FILES = ["m_prev.txt", "m_prev2.txt",
                 "p_prev.txt", "p_prev2.txt",
                 "h_prev.txt", "h_prev2.txt",
                 "rho_prev.txt", "rho_prev2.txt"]


def initial():
    """Return (cold_start, m, p, h, rho), each with two rows: time levels n-1
    and n. If all restart files exist (and fit the grid), the run continues
    from them with BDF2. Otherwise the run starts from the initial state in
    geometry.py (from the *_SS2.txt files if present, else the analytic
    guess), and the first time step is taken with BDF1."""
    if all(os.path.isfile(fname) for fname in RESTART_FILES):
        prev = [np.loadtxt(fname) for fname in RESTART_FILES]
        shapes_ok = all(v.shape == (J+n_br-1,) for v in prev[0:2]) and \
                    all(v.shape == (J,) for v in prev[2:])
        if shapes_ok:
            print("Reading files with previous timestep values...")
            return False, np.vstack((prev[1], prev[0])), \
                   np.vstack((prev[3], prev[2])), \
                   np.vstack((prev[5], prev[4])), \
                   np.vstack((prev[7], prev[6]))
        print("Warning: restart files do not match the current grid; "
              "ignoring them.")
    source = "*_SS2.txt files" if geo.init_from_file else "analytic initial guess"
    print(f"No restart files found: cold start from {source}, first time "
          "step with BDF1...")
    m0, p0, h0 = geo.m_init, geo.p_init, geo.h_init
    rho0 = equation_of_state(p0, h0)
    return True, np.vstack((m0, m0)), np.vstack((p0, p0)), \
           np.vstack((h0, h0)), np.vstack((rho0, rho0))
    

def uw_s(m, momentum):    
    if m[momentum] >= 0:
        return ls2m[momentum]
    else:
        return rs2m[momentum] 

def upwind_rho(m, rho):
    rho_uw = np.zeros(J+n_br-1)
    for j in range(J+n_br-1):
        if m[j] >= 0:
            rho_uw[j] = rho[ls2m[j]]
        else:
            rho_uw[j] = rho[rs2m[j]]
    return rho_uw


def A_left_right_of_momentum(A):
    A_left  = np.zeros(J+n_br-1)
    A_right = np.zeros(J+n_br-1)
    for j in range(J+n_br-1):
        rs = rs2m[j]
        ls = ls2m[j]
        if in_branch_m(j) and not in_branch_m(rm2m[j]):
            A_right[j] = A[ls]
            A_left[j]  = A[ls]
        elif in_branch_m(j) and not in_branch_m(lm2m[j]):
            A_right[j] = A[rs]
            A_left[j]  = A[rs]
        else:
            A_right[j] = A[rs]
            A_left[j]  = A[ls]
    return A_right, A_left

def D_h_momentum(D_h):
    D_h_m = 4*A_m / P_w_m
    for j in range(J+n_br-1):
        rs = rs2m[j]
        ls = ls2m[j]
        if D_h[rs] != D_h[ls]:
            D_h_m[j] = np.min([D_h[ls], D_h[rs]])
    return D_h_m
    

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


def neighbour_to_momentum(indices):
    left_scalar = len(indices)*[None]
    right_scalar = len(indices)*[None]
    right_momentum = len(indices)*[None]
    left_momentum = len(indices)*[None]
    for j in indices:
        if j < n_br*(J_br+1) and j%(J_br+1) == 0:
            left_scalar[j] = J - 1
        elif j < n_br*(J_br+1):
            left_scalar[j] = j - 1 - j//(J_br+1)
        else:
            left_scalar[j] = j - n_br
        
        if j < n_br*(J_br+1) and j%(J_br+1) == J_br:
            right_scalar[j] = n_br*J_br
        elif j < n_br*(J_br+1):
            right_scalar[j] = j - j//(J_br+1)
        else:
            right_scalar[j] = j - n_br + 1
        
        if j < n_br*(J_br+1) and j%(J_br+1) == 0:
            left_momentum[j] = J + n_br - 2
        elif j == n_br*(J_br+1):
            left_momentum[j] = np.arange(J_br, n_br*(J_br+1), J_br+1)
        else:
            left_momentum[j] = j - 1
            
        if j < n_br*(J_br+1) and j%(J_br+1) == J_br:
            right_momentum[j] = n_br * (J_br+1)
        elif j == J+n_br-2:
            right_momentum[j] = np.arange(0, n_br*(J_br+1), J_br+1)
        else:
            right_momentum[j] = j + 1
    return left_scalar, right_scalar, left_momentum, right_momentum


def momentum_average(phi):
    phi_m = np.zeros(J + n_br - 1)
    for j in range(len(phi_m)):
        slope = (phi[rs2m[j]] - phi[ls2m[j]]) / dx_m[j]
        phi_m[j] = phi[ls2m[j]] + slope * (dx[ls2m[j]]/2)
    return phi_m


def momentum_average_sum(phi):
    phi_m = np.zeros(J + n_br - 1)
    for j in range(len(phi_m)):
        if in_branch_m(j) and not in_branch_s(rs2m[j]):
            left = x[ls2m[j]]
            right = x[rs2m[j]]
            slope = (phi[rs2m[j]]*A[ls2m[j]]/A_br_sum - phi[ls2m[j]]) / (right - left)
            phi_m[j] = phi[ls2m[j]] + slope * (x_m[j] - left)
        elif in_branch_m(j) and not in_branch_s(ls2m[j]):
            left = x[ls2m[j]]-L
            right = x[rs2m[j]]
            slope = (phi[rs2m[j]] - phi[ls2m[j]]*A[rs2m[j]]/A_br_sum) / (right - left)
            phi_m[j] = phi[ls2m[j]]*A[rs2m[j]]/A_br_sum + slope * (x_m[j] - left)
        else:
            left = x[ls2m[j]]
            right = x[rs2m[j]]
            slope = (phi[rs2m[j]] - phi[ls2m[j]]) / (right - left)
            phi_m[j] = phi[ls2m[j]] + slope * (x_m[j] - left)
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


def x_scalar(x_m):
    x = scalar_average(x_m)
    x[-1] = (x_m[-1] + L) / 2
    return x


def dx_momentum(x):
    dx_m = np.zeros(J+n_br-1)
    for j in range(J+n_br-1):
        if in_branch_m(j) and not in_branch_s(ls2m[j]):
            dx_m[j] = x[rs2m[j]] - (x[ls2m[j]] - L)
        else:
            dx_m[j] = x[rs2m[j]] - x[ls2m[j]]
    return dx_m


def length(phi):
    if isinstance(phi, np.ndarray):
        return len(phi)
    else:
        return 1


def summ(phi):
    if isinstance(phi, np.ndarray):
        return np.sum(phi)
    else:
        return phi


def in_branch_s(j):
    if (np.array([j]) >= n_br*J_br).all():
        return False
    else:
        return True
    

def in_branch_m(j):
    if j >= n_br*(J_br+1):
        return False
    else:
        return True


def position_c(j):
    branch = j//J_br
    if branch > n_br-1:
        x = J_br*dx_br + np.sum(dx[n_br*J_br:j])
        branch = 99999
    else:
        x = j%J_br * dx_br
    return x, branch


def position_b(j):
    branch = j//(J_br+1)
    if branch > n_br-1:
        x = J_br*dx_br + np.sum(dx[n_br*J_br:j-n_br])
        branch = 99999
    else:
        x = j%(J_br+1) * dx_br
    return x, branch


scalar_indices = np.arange(0, J, 1)
momentum_indices = np.arange(0, J+n_br-1, 1)

ls2s, rs2s, lm2s, rm2s = neighbour_to_scalar(scalar_indices)
ls2m, rs2m, lm2m, rm2m = neighbour_to_momentum(momentum_indices)

dx_m = dx_momentum(x)

A_right, A_left = A_left_right_of_momentum(A)
A_br_sum = np.sum(geo.area_br)

cos_m = momentum_average(np.cos(theta))
A_m   = momentum_average_sum(A)
P_w_m = momentum_average_sum(P_w)
D_h_m = D_h_momentum(D_h)

Adx_sum = np.sum((A[:n_br*J_br]*dx[:n_br*J_br]).reshape((n_br, J_br)), axis=1)
Adx_m_sum = np.sum((A_m[:n_br*(J_br+1)]*dx_m[:n_br*(J_br+1)]).reshape((n_br, J_br+1)), axis=1)
