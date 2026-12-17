"""Regression tests for the FLOW solver on the synthetic loop in tests/data.

The solver modules build the grid at import time from environment variables,
so every run happens in a separate Python process.
"""
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLOW_DIR = os.path.join(ROOT, "flow")
DATA_DIR = os.path.join(ROOT, "tests", "data")


def run_flow(workdir, segment_file, code):
    """Run `code` with the solver modules importable, in `workdir`."""
    env = dict(os.environ,
               FLOW_INPUT_PATH=DATA_DIR,
               FLOW_SEGMENT_FILE=segment_file,
               PYTHONPATH=FLOW_DIR,
               MPLBACKEND="Agg")
    result = subprocess.run([sys.executable, "-c", code], cwd=workdir,
                            env=env, capture_output=True, text=True,
                            timeout=600)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    return result.stdout


@pytest.fixture(scope="module")
def steady_state(tmp_path_factory):
    """Cold start in steady-state mode; returns the folder with restart files."""
    workdir = tmp_path_factory.mktemp("steady_state")
    out = run_flow(workdir, "non_branch_input_SS.txt", (
        "import numpy as np, skeleton as s, geometry as g\n"
        "m, p, h, rho, T, gamma = s.write_OPERA_SS(1)\n"
        "M = np.sum(g.A * g.dx * rho, axis=1)\n"
        "print('MASS_DRIFT', np.max(np.abs(M - M[0])) / M[0])\n"))
    return workdir, out


def test_cold_start_conserves_mass(steady_state):
    _, out = steady_state
    assert "cold start" in out
    drift = float(out.split("MASS_DRIFT")[1].split()[0])
    assert drift < 1e-13


def test_coupling_files_written(steady_state):
    workdir, _ = steady_state
    lines = open(os.path.join(workdir, "Thelium_input")).read().splitlines()
    data = [l.split() for l in lines[5:] if l.strip()]
    assert len(data) == 4 * 3                      # levels x channels
    assert all(len(row) == 2 + 2 for row in data)  # level, channel, 2 qps
    for name in ["gamma_channel_input", "gamma_level", "T_diff",
                 "m_prev.txt", "m_prev2.txt", "h_prev.txt", "p_prev2.txt"]:
        assert os.path.isfile(os.path.join(workdir, name))


def test_restart_matches_continuous_run(steady_state, tmp_path):
    ss_dir, _ = steady_state
    restart_files = [f for f in os.listdir(ss_dir) if "_prev" in f]

    def prepare(name):
        d = tmp_path / name
        d.mkdir()
        for f in restart_files:
            shutil.copy(os.path.join(ss_dir, f), d)
        return d

    code = "import skeleton as s; s.write_OPERA_TD()\n"
    one_call = prepare("one_call")
    run_flow(one_call, "non_branch_input_PLOFC40.txt", code)
    two_calls = prepare("two_calls")
    run_flow(two_calls, "non_branch_input_PLOFC20.txt", code)
    run_flow(two_calls, "non_branch_input_PLOFC20.txt", code)

    for var in ["m", "p", "h", "rho"]:
        a = np.loadtxt(one_call / f"{var}_prev.txt")
        b = np.loadtxt(two_calls / f"{var}_prev.txt")
        np.testing.assert_array_equal(a, b, err_msg=var)
