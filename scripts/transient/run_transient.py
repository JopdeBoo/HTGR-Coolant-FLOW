"""One FLOW transient block of the coupled FLOW-OPERA simulation: advances
`cond` time steps of size dt (both from non_branch_input.txt).

Run from the folder that holds the restart files. Input files are read from
FLOW_INPUT_PATH (default: working dir).

Usage: python run_transient.py [step]
  step  optional OPERA time step number; if given, the final m, p and T are
        also saved as m_TD<step>, p_TD<step>, T_TD<step> for analysis_transient.py
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "flow"))

import skeleton as sim

step = int(sys.argv[1]) if len(sys.argv) > 1 else None
m, p, h, rho, T, gamma = sim.write_OPERA_TD(save_step=step)
