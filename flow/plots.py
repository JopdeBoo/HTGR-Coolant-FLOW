import geometry as geo
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc
from matplotlib.animation import FuncAnimation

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
plt.rcParams.update(plt.rcParamsDefault)                 # controls default text sizes
plt.rc('axes', titlesize=BIGGER_SIZE)                    # fontsize of the axes title
plt.rc('axes', labelsize=BIGGER_SIZE)                    # fontsize of the x and y labels
plt.rc('xtick', labelsize=MEDIUM_SIZE, direction='in')   # fontsize of the tick labels
plt.rc('ytick', labelsize=MEDIUM_SIZE, direction='in')   # fontsize of the tick labels
plt.rc('legend', fontsize=SMALL_SIZE)                    # legend fontsize
plt.rc('figure', figsize='15, 15')                         # size of the figure, used to be '4, 3' in inches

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
dx    = geo.dx
x_m   = geo.x_m
J     = geo.J
dt    = geo.dt
theta = geo.theta
D_h   = geo.D_h
Adx   = A*dx

cell_indices = np.arange(0, J, 1)
boundary_indices = np.arange(0, J+n_br-1, 1)

def plot_scalar(x, phi, name, n_test):
    plt.figure()
    for i in range(n_br):
        plt.plot(x[:J_br], phi[i*(J_br):(i+1)*(J_br)])#, \
                 #label = f"Branch {i+1}", marker="o")
    plt.plot(x[n_br*J_br:], phi[n_br*J_br:], label = "Channel")
    plt.xlabel("$x$ (m)")
    plt.ylabel(name)
    #plt.legend(loc='upper right', bbox_to_anchor=(1, 1))
    plt.title(f"timestep {n_test}")
    plt.xlim(0, np.max(x))
    plt.ylim(3.9987e6,3.9993e6)
    plt.show()

def plot_flow(x_m, phi, name, n_test):
    plt.figure()
    for i in range(n_br):
        plt.plot(x_m[:J_br+1], phi[i*(J_br+1):(i+1)*(J_br+1)])#, 
                # label = f"Branch {i+1}")
    branch_sum = np.sum(np.reshape(phi[0:n_br*(J_br+1)], (n_br,J_br+1)), axis = 0)
    plt.plot(x_m[:J_br+1], branch_sum, label = "Branch sum", linestyle = "dashed")
    plt.plot(x_m[n_br*(J_br+1):], phi[n_br*J_br+n_br:], label = "Channel")
    plt.xlabel("$x$ (m)")
    plt.ylabel(name)
    #plt.legend()
    plt.title(f"t = {n_test*dt}")
    plt.show()
    
def plot_flow_br(x_m, phi, name, n_test):
    plt.figure()
    for i in range(n_br):
        plt.plot(x_m[:J_br+1], phi[i*(J_br+1):(i+1)*(J_br+1)])#, 
                # label = f"Branch {i+1}")
    plt.xlabel("$x$ (m)")
    plt.ylabel(name)
    #plt.legend()
    plt.title(f"t = {n_test*dt}")
    plt.show()
    
def plot_scalar_br(x, phi, name, n_test):
    plt.figure()
    for i in range(n_br):
        plt.plot(x[:J_br], phi[i*(J_br):(i+1)*(J_br)])#, \
                 #label = f"Branch {i+1}", marker="o")
    plt.xlabel("$x$ (m)")
    plt.ylabel(name)
    #plt.legend(loc='upper right', bbox_to_anchor=(1, 1))
    #plt.title(f"t = {n_test*dt}")
    #plt.xlim(0, np.max(x))
    plt.show()
    
    
def plot_channel_diff(x, phi):
    one = phi[0:(J_br)]
    two = phi[(J_br):2*J_br]
    plt.figure()
    plt.plot(x_m[:J_br], one-two)
    plt.xlabel(r"$x$ (m)")
    plt.ylabel("diff")
    plt.show()
    
def plot_channel_diff_m(x_m, phi):
    one = phi[0:(J_br+1)]
    two = phi[(J_br+1):2*(J_br+1)]
    plt.figure()
    plt.plot(x_m[:J_br+1], one-two)
    plt.xlabel(r"$x$ (m)")
    plt.ylabel("diff")
    plt.show()
    
    
def t_plot(t, phi, name):
    plt.figure()
    plt.scatter(t, phi, label=name)
    plt.xlabel("$t$ (s)")
    plt.ylabel(name)
    plt.show()
    
def m_t_plot(t, m, m0):
    t_len = np.shape(m)[0]
    plt.figure()
    m_ch = np.mean(m[:,n_br*(J_br+1):], axis=1)
    m_br_tot = np.zeros(t_len)
    for i in range(n_br):
        m_br = np.mean(m[:,i*(J_br+1):(i+1)*(J_br+1)], axis=1)
        m_br_tot += m_br
        plt.plot(t[:t_len], m_br/m0)#, label = f"Branch {i+1}")
        #print(m_br[-1]/m0)
    plt.plot(t[:t_len], m_ch/m0, label = "Channel")
    plt.plot(t[:t_len], m_br_tot/m0, linestyle = "dotted", color="red", label = "Branch sum")
    plt.legend(loc='upper left', bbox_to_anchor=(1, 1))
    plt.xlabel("$t$ (s)")
    plt.ylabel(r"$\bar{m}/m_0$")
    #plt.ylim(-0.05, 1.05)
    plt.xlim(0,np.max(t))
    plt.show()
    

def h_t_plot(t, h, label):
    t_len = np.shape(h)[0]
    plt.figure()
    h_ch = np.mean(h[:,n_br*J_br:], axis=1)
    plt.plot(t[:t_len], h_ch, color="gray", label = "Channel")
    for i in range(n_br):
        h_br = np.mean(h[:,i*J_br:(i+1)*J_br], axis=1)
        plt.plot(t[:t_len], h_br)#, label = f"Branch {i+1}")
        #print(h_br[-1])
    plt.legend(loc='upper left', bbox_to_anchor=(1, 1))
    plt.xlabel("$t$ (s)")
    plt.ylabel(label)
    #plt.ylim(-0.05, 1.05)
    plt.xlim(0,np.max(t))
    #plt.xticks([0,1,2,3,4,5,6,7])#,8,9,10])
    plt.show()
    
def save_data_animation_scalar(x, sim, name, dt, filename='data_animation.mp4'):
    fig, ax = plt.subplots()
    ax.set_ylabel(f'{name}')
    ax.set_xlabel('$x$ (m)')
    ax.set_ylim(np.min(sim), np.max(sim))
    ax.set_xlim(np.min(x), np.max(x)+dx[-1])

    line1, = ax.plot([], [], label = "Branch 1")
    line2, = ax.plot([], [], label = "Branch 2")
    line3, = ax.plot([], [], label = "Channel")

    def init():
        line1.set_data([], [])
        line2.set_data([], [])
        line3.set_data([], [])
        return line1, line2, line3,

    def update(frame):
        timestep = frame * 10
        line1.set_data(x[0:J_br], sim[timestep, 0:J_br])
        line2.set_data(x[J_br:2*J_br], sim[timestep, J_br:2*J_br])
        line3.set_data(x[2*J_br:], sim[timestep, 2*J_br:])

        ax.set_title(f'time = {timestep * dt:.3f} s')
        fig.tight_layout()
        return line1, line2, line3,

    ani = FuncAnimation(fig, update, frames=100, init_func=init, blit=True)

    # Add a legend to the plot
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1))

    ani.save(filename, fps=20)

def save_data_animation_flow(x_m, sim, name, dt, filename='data_animation.mp4'):
    fig, ax = plt.subplots()
    ax.set_ylabel(f'{name}')
    ax.set_xlabel('$x$ (m)')
    ax.set_ylim(np.min(sim), np.max(sim))
    ax.set_xlim(np.min(x_m), np.max(x_m))

    line1, = ax.plot([], [], label = "Branch 1")
    line2, = ax.plot([], [], label = "Branch 2")
    line3, = ax.plot([], [], label = "Branch sum", linestyle = "dashed")
    line4, = ax.plot([], [], label = "Channel")

    def init():
        line1.set_data([], [])
        line2.set_data([], [])
        line3.set_data([], [])
        line4.set_data([], [])
        return line1, line2, line3,

    def update(frame):
        timestep = frame * 10
        branch_sum = np.sum(np.reshape(sim[timestep,0:n_br*(J_br+1)], (n_br,J_br+1)), axis = 0)
        line1.set_data(x_m[0:J_br+1], sim[timestep, 0:J_br+1])
        line2.set_data(x_m[J_br+1:2*(J_br+1)], sim[timestep, J_br+1:2*(J_br+1)])
        line3.set_data(x_m[0:J_br+1], branch_sum)
        line4.set_data(x_m[2*(J_br+1):], sim[timestep, 2*(J_br+1):])

        ax.set_title(f'time = {timestep * dt:.3f} s')
        fig.tight_layout()
        return line1, line2, line3,

    ani = FuncAnimation(fig, update, frames=300, init_func=init, blit=True)

    # Add a legend to the plot
    ax.legend()
    ani.save(filename, fps=20)