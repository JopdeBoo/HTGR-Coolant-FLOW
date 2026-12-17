# Example: U-Battery® single stack (thesis case)

The input files of the coupled FLOW–OPERA simulations in Chapter 6 of the
thesis: one stack of four U-Battery® fuel assemblies with reflectors.

| File | Written by | Content |
|---|---|---|
| `output_parameters_for_FLOW` | OPERA | 16 axial levels (4.2 m core), 108 coolant channels (6 narrow central channels, P<sub>w</sub> = 3.99 cm; 102 standard, 4.99 cm), 5 FLOW volumes per level, 2 quadrature points per level |
| `results_Twall_SS2` | OPERA | Steady-state channel wall temperatures (°C), one value per FLOW volume, for every level and channel |
| `non_branch_input_PLOFC.txt` | user | Loop outside the core for the **pressurised loss of forced cooling** transient: pump off, Δt = 5 ms, 20 FLOW steps per call (= one 0.1 s OPERA step) |
| `non_branch_input_SS.txt` | user | The same loop for the **steady state**: 470 Pa/m pump forcing on the 1 m lower horizontal channel (Thesis §6.5.1, Table 6.1) and stopping criterion dT/dt < 0.1 K/s |

The loop outside the core is 6.8 m long (core outlet → lower horizontal
channel / pump → 4.5 m heat exchanger at 250 °C → upper horizontal channel →
core inlet). Together with the core that makes the 11 m circuit of Thesis
Table 6.1.

> `non_branch_input_SS.txt` was reconstructed from the thesis. The pump
> forcing is from Table 6.1. The stopping value `0.1` and the 5 ms time
> step are choices for this example, not necessarily the values used for
> the thesis results.

## Running

```bash
mkdir run && cd run
export FLOW_INPUT_PATH=/path/to/repo/examples/u-battery_single-stack

# FLOW part of one steady-state coupling pass
FLOW_SEGMENT_FILE=non_branch_input_SS.txt python /path/to/repo/scripts/steady_state/run_steady_state.py

# FLOW part of one 0.1 s PLOFC step, continuing from the restart files above
FLOW_SEGMENT_FILE=non_branch_input_PLOFC.txt python /path/to/repo/scripts/transient/run_transient.py 1
```

The grid has 8 776 scalar volumes. One FLOW time step takes roughly 3 s
(measured on a 2-core machine), so a steady state from a cold start takes a long time. In the
coupled workflow each pass starts from the restart files of the previous one.

Without OPERA, the wall temperatures stay those of `results_Twall_SS2`, so
FLOW alone gives the coolant response to a fixed wall temperature, not a
coupled result.
