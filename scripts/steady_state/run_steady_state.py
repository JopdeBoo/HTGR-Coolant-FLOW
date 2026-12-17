"""One FLOW steady-state pass of the coupled FLOW-OPERA iteration.

Run from the folder that holds the restart files (or where they should be
written). Input files are read from FLOW_INPUT_PATH (default: working dir).

Usage: python run_steady_state.py [tol]
  tol  outlet-temperature change (K) below which T_diff='1' is written
       (default 1)
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "flow"))

import skeleton as sim

tol = float(sys.argv[1]) if len(sys.argv) > 1 else 1
m, p, h, rho, T, gamma = sim.write_OPERA_SS(tol)
