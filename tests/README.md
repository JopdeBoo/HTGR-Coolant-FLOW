# Tests

Automated checks of the solver on a small synthetic loop (`data/`): 3 core
channels (one narrower), 4 levels of 2 FLOW volumes, and a pump segment, a
heat exchanger and a return segment. The geometry is made up for speed; it is
not a reactor model.

```bash
pip install pytest
pytest tests/          # from the repository root, takes a few seconds
```

| Test | What it checks |
|---|---|
| `test_cold_start_conserves_mass` | A run without restart files starts (first step BDF1) and conserves total helium mass to machine precision |
| `test_restart_matches_continuous_run` | A pump-trip (PLOFC) transient run as 2 × 20 steps with a restart in between gives exactly the same result as 1 × 40 steps |
| `test_coupling_files_written` | The OPERA coupling files are written with one value per quadrature point |

Segment files in `data/`: `non_branch_input_SS.txt` (pump on, steady-state
mode), `non_branch_input_PLOFC20.txt` / `_PLOFC40.txt` (pump off, 20 or 40
transient steps per call). The solver picks one through `FLOW_SEGMENT_FILE`.
