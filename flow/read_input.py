import os
import numpy as np

g = 9.80665  # m/s^2
R = 8.31446261815324  # J/(K mol)
M_m = 4.002602e-3  # kg/mol
c_p = 5.19e3  # J/(kg K)

# Folder containing the input files (output_parameters_for_FLOW,
# non_branch_input.txt and results_Twall_SS2). Set it with the environment
# variable FLOW_INPUT_PATH; defaults to the current working directory.
input_path = os.path.abspath(os.environ.get("FLOW_INPUT_PATH", os.getcwd()))

# Name of the segment/run-control file inside input_path. Set it with the
# environment variable FLOW_SEGMENT_FILE, e.g. to switch between a
# steady-state and a transient input in the same folder.
segment_file = os.environ.get("FLOW_SEGMENT_FILE", "non_branch_input.txt")


def input_file(name):
    """Return the full path of an input file inside input_path."""
    path = os.path.join(input_path, name)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Input file '{name}' not found in '{input_path}'. Set the "
            "FLOW_INPUT_PATH environment variable to the folder that "
            "contains the FLOW input files.")
    return path


with open(input_file("output_parameters_for_FLOW")) as f:
    levels_chs_qps = [0,0,0]
    for i in range(3):
        line  = f.readline().strip()
        value = ""
        for char in line:
            if char == " " or char == "\t":
                break
            value += char
        levels_chs_qps[i] = int(value)
    n_levels    = levels_chs_qps[0]
    n_channels  = levels_chs_qps[1]
    n_f_per_l = levels_chs_qps[2]
    
    for _ in range(2):
        next(f)
    
    level_id     = np.array([], dtype=int)
    level_top    = np.array([])
    level_bottom = np.array([])
    for i in range(n_levels):
        line      = f.readline().strip()
        splitline = line.split()
        
        level_id     = np.append(level_id, int(splitline[0]))
        level_top    = np.append(level_top, float(splitline[1])/100)
        level_bottom = np.append(level_bottom, float(splitline[2])/100)
    
    for _ in range(2):
        next(f)
    
    # One line per level: level id followed by the heights of its
    # quadrature points. The number of quadrature points per level (n_qp) is
    # taken from the file instead of being assumed to be 2.
    qp_rows = []
    for i in range(n_levels):
        line = f.readline().strip()
        splitline = list(map(float,line.split()))
        qp_rows.append(splitline[1:])
    n_qp = len(qp_rows[0])
    if any(len(row) != n_qp for row in qp_rows):
        raise ValueError("Every level must have the same number of "
                         "quadrature points in output_parameters_for_FLOW.")
    x_qps = np.array(qp_rows).flatten()
    x_qps = np.abs(x_qps/100-level_top[0])  # Convert to meters
    
    for _ in range(2):
        next(f)
        
    channel_id  = n_channels*['']
    channel_P_w = np.zeros(n_channels)
    for i in range(n_channels):
        line = f.readline().strip()
        splitline = line.split()
        
        channel_id[i]  = splitline[2]
        channel_P_w[i] = float(splitline[1])/100

    
with open(input_file(segment_file)) as f2:
    nsegs_dt_cond = [0,0,0]
    for i in range(3):
        line  = f2.readline().strip()
        value = ""
        for char in line:
            if char == " " or char == "\t":
                break
            value += char
        nsegs_dt_cond[i] = value
    n_seg = int(nsegs_dt_cond[0])
    dt    = float(nsegs_dt_cond[1])
    cond = float(nsegs_dt_cond[2])
    
    for _ in range(2):
        next(f2)
    
    segment_id = np.array([], dtype=int)
    L_seg      = np.array([])
    dx_seg     = np.array([])
    theta_seg  = np.array([])
    T_w_seg    = np.array([])
    pump_seg   = np.array([])
    K_seg      = np.array([])
    mask_seg   = np.array([])
    for i in range(n_seg):
        line      = f2.readline().strip()
        splitline = line.split()
        
        segment_id = np.append(segment_id, int(splitline[0]))
        L_seg      = np.append(L_seg, float(splitline[1])/100)
        dx_seg     = np.append(dx_seg, float(splitline[2])/100)
        theta_seg  = np.append(theta_seg, eval(splitline[3]))
        T_w_seg    = np.append(T_w_seg, float(splitline[4]))
        pump_seg   = np.append(pump_seg, float(splitline[5]))
        K_seg      = np.append(K_seg, float(splitline[6]))
        mask_seg   = np.append(mask_seg, int(splitline[7]))
