# HTGR Coolant FLOW

A one-dimensional, transient, **compressible** helium flow model for the primary coolant circuit of a prismatic high-temperature gas-cooled reactor (HTGR). It was developed during the MSc thesis *Modelling the Thermal-Hydraulics of High-Temperature Gas-Cooled Reactors for Marine Applications* (J. de Boo, TU Delft, 2024). The thesis used it for the U-Battery® micro-reactor.

FLOW solves the 1D Navier–Stokes equations (mass, momentum and enthalpy) on a staggered finite-volume grid, using a SIMPLE-type pressure-correction algorithm. It can do two things a single-channel model can't:

- **Branching and converging flow**: the loop splits into many parallel core coolant channels at the upper plenum and joins again at the lower plenum.
- **Coupling to OPERA**: OPERA is TU Delft's 3D finite-element solid-core temperature code. FLOW and OPERA exchange channel wall temperatures, helium temperatures and heat transfer coefficients, in steady state and in transients.

Flow can reverse direction, and each channel can flow a different way. That makes FLOW suitable for loss-of-forced-cooling transients, where natural circulation takes over.

> Many derivations, verification results and design choices are documented only in the thesis ([`docs/Thesis_JopdeBoo.pdf`](docs/Thesis_JopdeBoo.pdf)), not in the code. The references in this README point to thesis sections (e.g. *Thesis §4.1*).

## Quick start

```bash
git clone <repository-url> HTGR-Coolant-FLOW
cd HTGR-Coolant-FLOW
pip install -r requirements-dev.txt

# Run the regression tests (small synthetic loop, a few seconds)
pytest tests/

# One FLOW transient block (20 steps of 5 ms) on the thesis geometry,
# cold start, pump off: about a minute
mkdir run && cd run
export FLOW_INPUT_PATH=../examples/u-battery_single-stack
export FLOW_SEGMENT_FILE=non_branch_input_PLOFC.txt
python ../scripts/transient/run_transient.py
```

A steady state for the thesis geometry (`FLOW_SEGMENT_FILE=non_branch_input_SS.txt`, `scripts/steady_state/run_steady_state.py`) takes thousands of 5 ms steps from a cold start, i.e. hours. In the coupled workflow every pass continues from the restart files of the previous one ([§6](#6-running-the-model)).

On Windows (PowerShell), set the variables with `$env:FLOW_INPUT_PATH = "..\examples\u-battery_single-stack"`.

---

## Contents

1. [Physical model](#1-physical-model)
2. [Numerical method](#2-numerical-method)
3. [Repository structure](#3-repository-structure)
4. [Requirements](#4-requirements)
5. [Input files](#5-input-files)
6. [Running the model](#6-running-the-model)
7. [Output files](#7-output-files)
8. [Data layout and indexing](#8-data-layout-and-indexing)
9. [Verification and reference results](#9-verification-and-reference-results)
10. [Points to keep in mind and limitations](#10-points-to-keep-in-mind-and-limitations)
11. [Recommended future work](#11-recommended-future-work)
12. [Changelog](#12-changelog)
13. [Reference](#13-reference)

---

## 1. Physical model

### Governing equations (Thesis §2.1–2.2)

Integrating the Navier–Stokes equations over a channel cross-section gives, for cross-sectional area $A$, mass flow rate $m=\rho A u$ and specific enthalpy $h$:

$$A\frac{\partial \rho}{\partial t} + \frac{\partial m}{\partial x} = 0$$

$$\frac{\partial m}{\partial t} + \frac{\partial (m u)}{\partial x} = -A\frac{\partial p}{\partial x} - \sum_i K_i\frac{m|u_{i,\mathrm{ref}}|}{2}\delta(x-x_i) - f\frac{m|u|}{2D_h} + A\rho g\cos\theta + A f_\mathrm{ext}$$

$$A\frac{\partial (\rho h)}{\partial t} + \frac{\partial (h m)}{\partial x} = \gamma P_w\left(T_w - \frac{h}{c_p}\right) + A\frac{\partial p}{\partial t} + AQ$$

Here $\theta$ is the angle between the flow direction and gravity: $\theta=0$ means downward flow, as in the core. $f_\mathrm{ext}$ (Pa/m) is the pump forcing. $D_h = 4A/P_w$ is the hydraulic diameter. The loop is closed, so all quantities have **periodic boundary conditions**.

### Closures

| Quantity | Model | Thesis |
|---|---|---|
| Equation of state | Ideal gas, $\rho = p M_m c_p/(R h)$, with $h = c_p T$. Error vs. experimental helium data ≤ 1.5 % at 4 MPa | §2.3, App. A |
| Viscosity | $\mu = 3.674\times10^{-7}\,T^{0.7}$ (Petersen) | §2.5 |
| Thermal conductivity | $k_f = 2.682\times10^{-3}(1+1.123\times10^{-8}p)\,T^{0.71(1-2\times10^{-9}p)}$ (Petersen) | §2.6 |
| Darcy friction factor | 0 (Re < 10⁻³); 64/Re (laminar); 0.316 Re⁻¹ᐟ⁴ (Blasius, from Re = 2100); 0.184 Re⁻¹ᐟ⁵ (Re ≥ 3·10⁴) | §2.5 |
| Nusselt number | 4.364 (laminar, constant heat flux); Churchill (2100 ≤ Re < 3000); Gnielinski (Re ≥ 3000) | §2.6 |
| Regime smoothing | tanh blending (`smooth()`, K = 0.005) of the Nu correlations at Re = 2100 and 3000, and of the friction factor at Re = 2100 and 3·10⁴. Without it the jumps between regimes stall convergence. | App. B |
| Wall heat flux | Newton's law of cooling, $q' = \gamma P_w (T_w - T)$, with $\gamma = \mathrm{Nu}\,k_f/D_h$ | §2.6 |
| Form losses | $\Delta p = K m$ , $u_\mathrm{ref}|/(2A)$, Channel entrance K = 0.5 and exit K = 1.0 are set automatically from the local flow direction. Other K values come from the input. | §2.7 |

Constants are hard-coded in every module: $g = 9.80665$ m/s², $R = 8.314462618$ J/(mol K), $M_m = 4.002602\times10^{-3}$ kg/mol, $c_p = 5190$ J/(kg K).

### Heat exchanger

The intermediate heat exchanger (IHE) is a non-branched segment whose walls are held at a **fixed temperature**. In the thesis this was 250 °C. Its wetted perimeter equals the summed perimeter of all core channels, which raises heat transfer (and friction). The core is the only heat source and the IHE the only heat sink. There are no other wall heat losses (Thesis §6.4).

---

## 2. Numerical method

### Discretisation (Thesis §3)

- **Finite volume method** on a **staggered grid**. Scalars ($p$, $h$, $\rho$, $T$, $\gamma$) are stored at scalar-volume centres, and $m$ at scalar-volume faces (momentum nodes). This avoids checkerboard pressure–velocity decoupling.
- **First-order upwind** for convected quantities at faces. It is stable for coarse $\Delta x$, but it adds numerical diffusion of roughly $\rho u \Delta x/2$ (Thesis §3.2.6, §4.2.1).
- **BDF2** time integration (second order). The very first step of a cold start uses **BDF1** (backward Euler), because BDF2 needs two previous levels (§3.2.7). Both use the same code: every time derivative is written as $(a_0\phi^{n+1}+a_1\phi^n+a_2\phi^{n-1})/2\Delta t$, with $(a_0,a_1,a_2) = (3,-4,1)$ for BDF2 and $(2,-2,0)$ for BDF1 (`BDF2`/`BDF1` in `skeleton.py`).
- The momentum equation is linearised by evaluating $u$ at the previous iterate and $m$ at the new one.

### Solution algorithm (Thesis §4.1, §5.3)

A SIMPLE variant extended for compressibility. Each time step iterates the following until converged:

1. **Enthalpy predictor** $h^*$: solve the enthalpy equation with $m^k$, $p^k$ (`enthalpy_balance`).
2. **Density predictor** $\rho^* = p^k M_m c_p / (R h^*)$ (`equation_of_state`).
3. **Momentum predictor** $m^*$ (`momentum_balance`).
4. **Pressure correction** $p'$: substitute the corrections into the continuity equation (`pressure_correction`). Compressibility enters through
   $\rho' = \frac{M_m c_p}{R h^*}\left(1 - \frac{p^k}{h^*}\frac{3}{4\rho^n-\rho^{n-1}}\right)p'$ (BDF2 form).
5. **Apply corrections** (`corrections`):
   $m' = -\tfrac{2}{3}\tfrac{A\Delta t}{\Delta x}\Delta p'$, $h' = 3p'/(4\rho^n-\rho^{n-1})$, then $\rho'$ as above. In the code the factors 3 and $4\rho^n-\rho^{n-1}$ are written as $a_0$ and $-a_1\rho^n-a_2\rho^{n-1}$, so the BDF1 step uses the same routines.
6. **Convergence check** (`convergence_check`): compute the max absolute residual of the continuity, enthalpy and momentum equations. Friction factor and heat transfer coefficient are updated here.

Like SIMPLE, the convection terms are dropped from the correction relations. Once converged, $p'\to0$, so the solution satisfies the full discrete equations (§4.1.3).

Default tolerances in `skeleton.simulate()` are $\epsilon_\rho = 10^{-14}$, $\epsilon_m = 10^{-10}$ and $\epsilon_h = 10^{-6}$. The thesis reports using $\epsilon_h = 10^{-8}$. The run aborts after 1000 iterations without convergence. A warning is printed if the Courant number exceeds 10.

All three linear systems are sparse and almost tridiagonal. The extra entries come from the junction cells (sparsity pattern in Thesis Fig. 5.7). They are assembled as `scipy.sparse.csc_matrix` and solved with `scipy.sparse.linalg.spsolve`.

### Branching junctions (Thesis §5)

- All parallel channels have the **same length and number of cells**. Cross-sections may differ.
- Continuity and enthalpy at the junction cell sum the fluxes over all branch faces.
- Momentum convection at a junction face uses a modified upwind rule. When flow enters the branches, the upwind mass flow for branch *b* is the single-channel flow scaled by $A_b/\sum_i A_i$ (Eq. 5.13).
- Converging junctions use the mirror image of this rule, so reversed flow is handled symmetrically.

---

## 3. Repository structure

```
HTGR-Coolant-FLOW/
├── flow/                          # The solver
│   ├── skeleton.py                #   SIMPLE time loop, discrete equations, closures,
│   │                              #   grid connectivity, OPERA coupling and restart I/O
│   ├── geometry.py                #   Builds the discrete loop (branches + segments)
│   │                              #   and the initial state
│   ├── read_input.py              #   Reads the input files
│   └── plots.py                   #   Plotting/animation helpers
├── scripts/
│   ├── steady_state/
│   │   ├── run_steady_state.py    # FLOW part of one steady-state coupling pass
│   │   └── analysis_steady_state.py
│   └── transient/
│       ├── run_transient.py       # FLOW part of one transient (OPERA) time step
│       ├── analysis_transient.py
│       └── quicklook_transient.py # Development aid: profiles and conservation checks
├── examples/
│   └── u-battery_single-stack/    # Input files of the thesis case (108 channels):
│                                  #   steady-state and PLOFC segment files
├── verification/                  # Scripts for the thesis verification figures
│                                  #   (equation of state, MMS convergence, numerical diffusion)
├── tests/                         # pytest regression tests on a small synthetic loop
├── docs/
│   └── Thesis_JopdeBoo.pdf
├── requirements.txt               # numpy, scipy, matplotlib
├── requirements-dev.txt           # + pytest
└── CITATION.cff
```

The `run_*` and `analysis_*` scripts add `flow/` to the import path themselves. To use the solver from your own script, put `flow/` on `PYTHONPATH` (or `sys.path`) and `import skeleton`.

Main functions in `skeleton.py`:

| Function | Purpose |
|---|---|
| `simulate(mode, N, eps_h, eps_m, eps_rho)` | Time loop. `mode="SS"` stops when $\sum|\Delta \bar T|/\Delta t$ < `cond` (or after `N` steps, with a warning). `mode="TD"` stops after `cond` steps. Returns arrays whose first row is the starting state and whose last row is the final step. |
| `enthalpy_balance`, `momentum_balance`, `pressure_correction`, `corrections` | Steps 1–5 of the algorithm |
| `convergence_check` | Residuals of all three equations. Also refreshes `f` and `γ`. |
| `friction`, `heat_transfer`, `Nusselt`, `smooth` | Closures |
| `upwind_rho`, `uw_s`, `momentum_average`, `scalar_average` | Interpolation between scalar and momentum nodes |
| `neighbour_to_scalar`, `neighbour_to_momentum` | Grid connectivity maps (see §8) |
| `T_w_read_input` | Reads core wall temperatures from OPERA |
| `write_OPERA_SS(tol)`, `write_OPERA_TD(save_step=None)` | Run FLOW, then write the coupling and restart files. `save_step` also saves `m_TD<step>`, `p_TD<step>`, `T_TD<step>`. |
| `write_coupling_files`, `write_restart_files` | Interpolate $T$ and $\gamma$ to OPERA's quadrature points and write them. Save the last two time levels. |
| `initial` | Loads the two previous time levels from `*_prev*.txt` (restart, BDF2), or returns the initial state from `geometry.py` for a cold start (first step BDF1) |

---

## 4. Requirements

- Python 3.8 or newer
- `numpy`, `scipy`, `matplotlib`: `pip install -r requirements.txt` (`requirements-dev.txt` adds `pytest`)
- The analysis and verification scripts enable `text.usetex`, so they need a LaTeX installation with `siunitx`. Set `usetex` to `False` if you don't have one.
- For coupled runs: the **OPERA** code (TU Delft, not included), which produces the wall-temperature and geometry files.

---

## 5. Input files

The three input files are read from the folder given by the environment variable **`FLOW_INPUT_PATH`**, or from the current working directory if it isn't set. The segment file is called `non_branch_input.txt` by default. Set **`FLOW_SEGMENT_FILE`** to use another name, for example to keep a steady-state and a transient version side by side. [`examples/u-battery_single-stack`](examples/u-battery_single-stack) contains a complete input set for the thesis case. Restart and initial-state files (§5.4) and all output files are read from and written to the **current working directory**. A missing input file gives an error that names the file and the folder searched.

Lengths in the input files are in **cm** and converted to m on read.

### 5.1 `output_parameters_for_FLOW` (written by OPERA)

Describes the core: levels, quadrature points and channels. The parser reads only the first whitespace-separated token of each header line, so comments may follow.

```
<n_levels>        ! number of axial levels in the OPERA mesh
<n_channels>      ! number of core coolant channels (= number of FLOW branches)
<n_f>             ! number of FLOW volumes per level ("FLOW elements per OPERA element")
<skipped line>
<skipped line>
<level_id> <z_top [cm]> <z_bottom [cm]>               # n_levels lines
<skipped line>
<skipped line>
<level_id> <z_qp1 [cm]> ... <z_qp_nqp [cm]>         # n_levels lines: quadrature heights per level
<skipped line>
<skipped line>
<?> <wetted perimeter P_w [cm]> <channel_id>           # n_channels lines
```

The number of quadrature points per level (`n_qp`) is taken from these lines. Every level must have the same number. Each level is split into `n_f` equal scalar volumes, so FLOW's core grid follows the OPERA mesh (Thesis §6.2). Each channel's area is taken from its perimeter as if the channel were a circle: $A = \pi (P_w/2\pi)^2$. Core channels are vertical with $\theta = 0$.

### 5.2 `non_branch_input.txt` (user-defined)

Describes the non-branched part of the loop, from the lower plenum round to the upper plenum, plus run control:

```
<n_seg>           ! number of non-branched segments
<dt [s]>          ! FLOW time step
<cond>            ! SS: convergence threshold on dT/dt; TD: number of FLOW steps per call
<skipped line>
<skipped line>
<id> <L [cm]> <dx [cm]> <theta [rad]> <T_w [K]> <f_ext [Pa/m]> <K [-]> <mask>    # n_seg lines
```

| Column | Meaning |
|---|---|
| `L`, `dx` | Segment length and cell size. The number of cells is `round(L/dx)`. |
| `theta` | Angle between flow and gravity. Evaluated with `eval()`, so expressions such as `np.pi/2` work. Use 0 for downward, π for upward and π/2 for horizontal flow. |
| `T_w` | Wall temperature in **kelvin**. Only used where `mask = 1`. |
| `f_ext` | Pump forcing in Pa per metre. The pump head is `f_ext × L`. |
| `K` | Form-loss coefficient applied at the segment inlet face (bends, area changes). |
| `mask` | 1 = heat exchanger (heat transfer on, perimeter set to the sum of the core channel perimeters). 0 = adiabatic pipe (perimeter of a circle with the total core flow area). |

All non-branched segments have a cross-section equal to the total core flow area.

The thesis test case (Thesis §6.3–6.5, Fig. 6.3, Table 6.1) used an 11 m loop: a 4.2 m core, a 1 m bottom segment acting as the pump with $f_\mathrm{ext}$ = 470 Pa/m, a 4.5 m IHE at 250 °C, and a top return segment.

### 5.3 `results_Twall_SS2` (written by OPERA)

Core channel wall temperatures. The file has 5 header lines, then `n_levels × n_channels` lines:

```
<level> <channel> <T_w,1 [°C]> ... <T_w,n_f [°C]>
```

There is one value per FLOW scalar volume, taken at the height of the volume centre and averaged over the channel wall faces. Values are converted to kelvin on read.

### 5.4 Initial-state / restart files (working directory)

| File | Content |
|---|---|
| `m_prev.txt`, `m_prev2.txt`, `p_prev*.txt`, `h_prev*.txt`, `rho_prev*.txt` | Restart files: the last two time levels (`*_prev` newest, `*_prev2` one step older). If all eight exist and fit the grid, the run continues from them with BDF2. |
| `m_SS2.txt`, `p_SS2.txt`, `h_SS2.txt` | *Optional* initial state for a **cold start**, i.e. when there are no restart files. Used only if all three exist and fit the grid. The analysis scripts also read these and `rho_SS2.txt`. |

Without either set of files, a cold start uses the analytic initial guess in `geometry.py`: 1.95 g/s per channel, 4 MPa, a linear core temperature profile from 260 to 720 °C, 720 °C up to the heat exchanger, 300 °C inside it, and 260 °C after it. The first step of a cold start is taken with BDF1. To start a fresh calculation, delete the `*_prev*.txt` files.

**Helium inventory is fixed by the initial state.** The loop is closed and mass is conserved to machine precision, so the mean pressure at steady state depends on the initial temperature and pressure fields. To end up near 4 MPa, choose an initial mean temperature close to the expected steady-state value (Thesis §6.5.2).

---

## 6. Running the model

FLOW is driven **one pass at a time** by the coupled workflow with OPERA. The outer coupling loop runs on the OPERA side and is not part of this repository.

The scripts can be called from any folder. Run them from the folder where the restart and output files should live:

```bash
export FLOW_INPUT_PATH=/path/to/input_files       # optional; default is the working directory
export FLOW_SEGMENT_FILE=non_branch_input.txt     # optional; this is the default
cd /path/to/run_folder

python /path/to/repo/scripts/steady_state/run_steady_state.py [tol]   # tol in K, default 1
python /path/to/repo/scripts/transient/run_transient.py [step]        # step: optional OPERA step number
```

### 6.1 Steady state (Thesis §6.5, Fig. 6.4)

1. **Initialise.** OPERA solves the solid and its own simple coolant model, with a fixed inlet temperature $T_0$, heat transfer coefficient $\gamma_0$ and mass flow $m_0$, until the solid temperature converges. It then writes `results_Twall_SS2`.
2. **FLOW pass.** `run_steady_state.py` calls `write_OPERA_SS(1)`. FLOW time-marches with the fixed wall temperatures until the loop-averaged $|dT/dt|$ drops below `cond`, or until `N = 5000` steps. It then writes `Thelium_input` and `gamma_channel_input` for OPERA.
3. **OPERA pass.** OPERA recomputes the solid temperatures with the new helium temperatures and $\gamma$, and writes new wall temperatures.
4. Repeat 2–3 until the core outlet temperature stops changing. FLOW writes `T_diff='1'` when the mean outlet temperature change over the pass is below `tol` (1 K by default in `run_steady_state.py`). The driver can use this flag to stop.

### 6.2 Transient (Thesis §6.6, Fig. 6.5)

Start from a converged steady state (restart files present). Then, for each OPERA time step $\Delta t_\mathrm{OP}$:

1. OPERA advances the solid by one step $\Delta t_\mathrm{OP}$ using the latest helium temperatures and $\gamma$.
2. `run_transient.py [step]` calls `write_OPERA_TD(save_step=step)`. FLOW advances `cond` steps of `dt`, so set `cond = Δt_OP / Δt_FL` (an integer). It writes the coupling files and the new `*_prev*.txt` restart files. If `step` is given, it also writes `m_TD<step>`, `p_TD<step>` and `T_TD<step>`.

Splitting a transient into several calls gives exactly the same result as running it in one call (verified bit-for-bit).

To introduce a transient, change the inputs between calls. For the PLOFC case in the thesis, the pump forcing was set to `f_ext = 0` at t = 0 with $\Delta t_\mathrm{OP}$ = 0.1 s and $\Delta t_\mathrm{FL}$ = 5 ms, i.e. 20 FLOW steps per OPERA step. In the example folder this means switching `FLOW_SEGMENT_FILE` from `non_branch_input_SS.txt` to `non_branch_input_PLOFC.txt`.

### 6.3 Post-processing

`analysis_steady_state.py` and `analysis_transient.py` are cell-based scripts (`#%%`, for Spyder or VS Code). They load results, rebuild the grid, and plot profiles and time traces with `plots.py`. `analysis_transient.py` expects per-step files `m_TD<i>`, `p_TD<i>`, `T_TD<i>` (pass the OPERA step number to `run_transient.py`) and an OPERA file `Tsolid_each_timestep`. Like the run scripts, they need `FLOW_INPUT_PATH` (and `FLOW_SEGMENT_FILE`) to point at the inputs of the run.

---

## 7. Output files

| File | Written by | Content |
|---|---|---|
| `Thelium_input` | SS & TD | Helium temperature (°C) per level and channel, interpolated to the `n_qp` quadrature heights of each level. Read by OPERA. |
| `gamma_channel_input` | SS & TD | Heat transfer coefficient (W/m²K) at the same quadrature points |
| `gamma_level` | SS & TD | Heat transfer coefficient at each level mid-height |
| `T_diff` | SS | `T_diff='1'` if the outlet temperature changed by less than `tol` during the pass, otherwise `'0'` |
| `m_prev.txt`, `m_prev2.txt`, `p_prev*`, `h_prev*`, `rho_prev*` | SS & TD | Last two time levels, for a BDF2 restart |
| `m_TD<step>`, `p_TD<step>`, `T_TD<step>` | TD, if `step` given | Final state of the call, for `analysis_transient.py` |

The header of the coupling files has the same layout as OPERA's input: `n_levels`, `n_channels`, `n_f`, then `level channel value(qp1) … value(qp_nqp)`.

During a run, one status line is printed per time step. It shows iterations `k`, step `n`, max Courant number, $d\bar T/dt$, mean loop, core and IHE temperatures, $dE_\mathrm{int}/dt$, net heat input, mean pressure, and core and IHE heat rates.

SI units are used internally: $m$ in kg/s, $p$ in Pa, $h$ in J/kg, $\rho$ in kg/m³, $T = h/c_p$ in K.

---

## 8. Data layout and indexing

This is the part of the code that is hardest to follow without the thesis (§4.1.6, §5.5). With `n_br` branches of `J_br = n_levels·n_f` cells each, and `J` scalar cells in total:

**Scalar arrays** (`p`, `h`, `rho`, `T`, `A`, `dx`, `T_w`, …), length `J`:

```
[ branch 0: J_br cells | branch 1 | … | branch n_br-1 | single channel: J - n_br·J_br cells ]
  ^ x = 0 at core top (core inlet)                      ^ index n_br·J_br = converging junction (lower plenum)
                                                         last index J-1 = branching junction (upper plenum)
```

**Momentum arrays** (`m`, `K`, `pump`, `A_m`, `dx_m`, …), length `J + n_br - 1`. Each branch has `J_br + 1` faces (its inlet and outlet faces included), followed by the faces of the single channel:

```
[ branch 0: J_br+1 faces | … | branch n_br-1 | single channel: J - n_br·J_br - 1 faces ]
```

The connectivity is precomputed as lists, where each entry is an `int`, or an `ndarray` at junctions:

| Map | Meaning |
|---|---|
| `ls2s`, `rs2s` | left/right scalar neighbour of a scalar cell |
| `lm2s`, `rm2s` | left/right momentum face of a scalar cell |
| `ls2m`, `rs2m` | left/right scalar cell of a momentum face |
| `lm2m`, `rm2m` | left/right momentum neighbour of a momentum face |

At the junctions these return arrays. For example, `rm2s[J-1]` holds the inlet faces of all branches, and `lm2s[n_br*J_br]` holds the outlet faces of all branches. This is what puts the extra rows and columns in the sparse matrices. Helpers `length()` and `summ()` treat scalars and arrays the same way.

---

## 9. Verification and reference results

The plots for the single-channel and equation-of-state verification can be regenerated with the scripts in [`verification/`](verification). The automated regression tests in [`tests/`](tests) check cold start, mass conservation, restart consistency and the coupling-file format.

### Single channel (Thesis §4.2)

- **Conservation**: periodic loop with an area change and a pump. Total mass is conserved to < 10⁻¹⁴ (machine precision). Internal energy, $\sum A\rho h\Delta x$ and $\sum Ap\Delta x$ are conserved to < 10⁻¹³. The equation of state is satisfied to machine precision.
- **Order of accuracy** (method of manufactured solutions, source terms in App. C): $O(\Delta x)$ for $h$, $m$ and $\rho$, and $O(\Delta x^2)$ for $p$. $O(\Delta t^2)$ for $h$, $m$ and $\rho$. The temporal order of $p$ couldn't be resolved because the spatial error dominated.
- **Numerical diffusion**: a convected Gaussian enthalpy pulse spreads at a rate that scales with $\Delta x$, as expected from upwinding.

### Branching (Thesis §5.6)

- Equal branches without friction: the flow splits evenly, from any initial split, including reversed flow in one branch.
- Unequal branches without friction: the flow splits in proportion to area. For example, $A_1 = 4A_2$ gives 0.8 / 0.2, and three branches with $A_1 = 2A_2 = 4A_3$ give 4/7, 2/7 and 1/7.
- With friction and a pump: the narrower branches take slightly less than their area share ($A_1 = 4A_2$ gives 0.845 / 0.155).
- Enthalpy convection through junctions with counter-current branch flow behaves as predicted.

### Coupled FLOW–OPERA test (Thesis §6.7)

The test case was one U-Battery® stack of 4 fuel assemblies with reflectors: 108 channels, 4.2 m core, uniform power density 1 W/cm³.

| Steady-state quantity | Value |
|---|---|
| Total mass flow | 207.4 g/s (1.92 g/s per channel) |
| Mean pressure | 3.999 MPa |
| Core inlet / outlet helium temperature | 252.3 °C / 681.5 °C (OPERA stand-alone: 681.4 °C) |
| Core pressure drop | 109.2 Pa |
| IHE pressure drop / total loop pressure drop | 286.4 Pa / 456.7 Pa |
| Mean core heat transfer coefficient | 243.7 W/(m²K) |
| Graphite mean / max temperature | 557.5 °C / 768.4 °C |
| Core inlet / outlet helium density | 3.64 / 2.02 kg/m³ |

**PLOFC transient** (pump stopped at t = 0, constant power, 20 s): the forced flow decays within about 1 s. Flow reverses in all channels by about 1.3 s; the six smaller central channels reverse first. Core natural circulation is established by about 5 s. These results are qualitative only, because power was held constant (no decay heat) and only one stack was modelled.

---

## 10. Points to keep in mind and limitations

### Points to keep in mind

- **Coupling-file header.** The third header line of `Thelium_input`, `gamma_channel_input` and `gamma_level` contains `n_f` (FLOW volumes per level, 5 in the thesis case), labelled "number of quad point per level". Each data line, however, has `n_qp` values (2 in the thesis case), one per quadrature point. OPERA's own `results_Twall_SS2` puts the quadrature-point count (2) in the same position. This is unchanged from the thesis version. If OPERA uses that header value, it should probably be `n_qp`. Check the OPERA reader before changing it.
- **Friction smoothing changes results slightly near the transition.** Between Re ≈ 1600 and 2600 the friction factor is now a blend of the laminar and Blasius values. Above Re ≈ 2600 it is unchanged. Forced-flow results with core Re well above 2600 (as in the thesis) are effectively the same. Results with Re in the transition range can differ by a few per cent from runs made with the original code.
- The analysis scripts enable LaTeX text rendering. Comment out the `rc('text', usetex=True)` block if LaTeX isn't installed.

### Modelling limitations (Thesis §7.3)

- 1D, radially averaged channels. The well-mixed assumption gets weaker in laminar or transitional flow during LOFC.
- First-order upwinding causes numerical diffusion of sharp temperature fronts.
- No bypass flow, no plenum mixing model (plena are perfectly mixed), and no helium inventory control. A depressurisation (DLOFC) or air/water ingress would need mass source/sink terms.
- The IHE is a fixed-temperature wall. There is no secondary side.
- Power density comes from OPERA. In the thesis tests it was uniform and constant, with no neutronics coupling (PHANTOM-SN) and no decay heat.
- Only one fuel stack (108 channels) has been tested. The full U-Battery® core has 37 stacks.
- The ideal-gas equation of state is accurate to about 1.5 % at 4 MPa.

---

## 11. Recommended future work

From Thesis §7.3:

- A **TVD scheme**, or QUICK, for higher spatial accuracy and less numerical diffusion.
- **SIMPLER**, which converges faster than SIMPLE, plus parallelisation of independent channel or solid computations and general code optimisation.
- **Coupling to PHANTOM-SN** for realistic power distributions, and a **decay-heat** power curve for LOFC transients.
- **Full-core** simulations (all 37 stacks).
- **DLOFC** capability: mass outflow terms, and a break-flow model that depends on the pressure difference and break size.
- Bypass flow, an explicit counter-flow IHE with a secondary loop, a more detailed loop geometry, plena models, and checks on the radially uniform temperature assumption.

---

## 12. Changelog

**Fixes after the thesis version**

1. **Cold start works.** `skeleton.py` imported a non-existent module (`BDF1skeleton`). The separate solver `BDF1/skeletonBDF1.py` was an outdated single-channel version, so runs could only start from restart files. The time discretisation coefficients are now parameters of every discrete equation, so the first step uses BDF1 in the same solver. `BDF1/` has been removed.
2. **Restart order of time levels.** `initial()` loaded `*_prev.txt` (newest) as time level *n−1* and `*_prev2.txt` as level *n*. The first BDF2 step after every restart, i.e. every OPERA step in a transient, therefore used reversed history. In a test PLOFC transient, one restart changed the mass flow by up to 7.6 % and the enthalpy by 6 %. The levels are now loaded in the right order, and splitting a transient over several calls gives exactly the same result as one call.
3. **Friction factor bound.** The Blasius range was written `2.1 <= Re` instead of `2.1e3 <= Re`, so Blasius replaced the laminar 64/Re for 2.1 ≤ Re < 2100. Correcting the bound exposed a ~50 % jump in *f* at Re = 2100, which stalled convergence during flow reversal. The regimes are now blended with the same tanh smoothing as the Nusselt number.
4. **No hard-coded paths.** The input folder comes from `FLOW_INPUT_PATH` (default: working directory) and the segment file name from `FLOW_SEGMENT_FILE`. The analysis scripts read the wall temperatures from the same place. The scripts find the solver modules themselves.
5. **Quadrature points per level** are read from `output_parameters_for_FLOW` instead of being fixed at 2. The SS and TD writers share one routine (`write_coupling_files`).
6. **`*_SS2.txt` files are optional.** `geometry.py` no longer fails on import without them. It uses them for a cold start when present and the right size, and the analytic initial guess otherwise.
7. Smaller changes: per-step output for the transient analysis via `write_OPERA_TD(save_step)`; a warning when SS mode reaches `N` steps without converging; restart files that don't match the grid are ignored with a warning; the branch angle uses `theta_br`.

8. **Repository layout.** Solver modules in `flow/`, entry points in `scripts/`, the thesis input files in `examples/`, the thesis verification plots in `verification/`, and pytest regression tests in `tests/`. Scripts were renamed: `master_FLOW_SS.py` → `run_steady_state.py`, `master_FLOW_TD.py` → `run_transient.py`, `analysis_SS/TD.py` → `analysis_steady_state/transient.py`, `write_output.py` → `quicklook_transient.py`. `verification/eos_validation.py` no longer imports the solver, so it runs without reactor input files.

**Verification of the fixes** (synthetic 3-channel, 4-level core with pump, IHE and return segment; automated in `tests/`):

- A cold start runs to steady state, with total helium mass conserved to 6·10⁻¹⁶ including the BDF1 step.
- Starting from a state where the history order doesn't matter, and with the old friction formula, the restructured code reproduces the original bit-for-bit over 40 PLOFC steps, including the OPERA coupling files.
- A 40-step PLOFC transient run as 1 × 40 or 2 × 20 FLOW calls gives identical results. With the original code these differ by up to 7.6 %.

---

## 13. Reference

If you use this code, please cite:

> J. de Boo, *Modelling the Thermal-Hydraulics of High-Temperature Gas-Cooled Reactors for Marine Applications*, MSc thesis, Applied Physics, Delft University of Technology, June 2024. Supervisor: Dr. Ir. D. Lathouwers.

The thesis (`docs/Thesis_JopdeBoo.pdf`) contains the full derivations, discrete equations for junction cells, verification figures and coupled-simulation results referred to throughout this README.
