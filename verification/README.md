# Verification scripts

Plotting scripts for the verification figures in the thesis. They use LaTeX
text rendering (`text.usetex`). Without a LaTeX installation, set
`usetex` to `False` at the top of the script.

| Script | Thesis | Data | Output |
|---|---|---|---|
| `eos_validation.py` | App. A, Fig. A.1: ideal-gas law vs. tabulated helium density at 1–3 and 30–50 bar | In the script | `Low_p.pdf`, `High_p.pdf` |
| `mms_convergence.py` | §4.2.2, Figs. 4.6–4.8: spatial and temporal convergence of the L2 error, method of manufactured solutions | In the script (L2 errors per Δx and Δt) | `dt_conv_<var>.pdf`, `dx_conv_<var>.pdf`, legends |
| `numerical_diffusion.py` | §4.2.1, Fig. 4.4: numerical diffusion of a convected enthalpy pulse | `h_std*.txt`, `t.txt`, **not included** | `num_diff.pdf` |

`mms_convergence.py` plots one variable at a time. Set `VARIABLE` to `"rho"`,
`"p"`, `"m"` or `"h"`. The reference slopes and axis limits were tuned for
the thesis figures.

The single-channel solver and the manufactured-solution source terms
(Thesis App. C) that produced these errors are not part of this repository.
The current solver is the branching version used for the coupled
simulations. Its regression tests are in `tests/`.
