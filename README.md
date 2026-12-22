# ScenarioReductionTVW: scenario reduction with time-varying weights (TVW)

Code and data for the IEEE PES Letter *"Scenario reduction with time-varying weights for energy system
optimization under uncertainty"* (citation below). It

1. selects K of 35 weather years by **fast forward selection** (FFS) on the full-year trajectories
   and gives them **constant weights** (traditional SR, "I"): each year's probability moves to the nearest selected
   year; or **time-varying weights** π[t, j] (proposed SR, "V"): in every hour t each year joins the selected year
   that is nearest over the window ℋ_t = {s : |t − s| ≤ h};
2. solves a **two-stage stochastic generation expansion LP** (extensive form) for Germany 2040 (one zone,
   isolated, 8760 h) with the original or a reduced set of scenarios;
3. **evaluates** the investments on all 35 years: W (investment + expected operating cost), RAE, EENS.

## Installation

1. Install [Julia](https://julialang.org/downloads/) 1.9 or newer (tested with 1.9.1) and make sure that `julia` runs in a
   terminal.
2. Download or clone this repository and open a terminal **in its folder** (the one with `Project.toml`). All
   commands below are run from there.
3. Install the packages (JuMP, HiGHS, CSV; needed once, takes a few minutes):

   ```
   julia --project -e "using Pkg; Pkg.instantiate()"
   ```

   If this fails on a newer Julia version, delete `Manifest.toml` and run it again.

The data are included, and the open-source solver HiGHS is installed with the packages. This is all you need for the
quick example and the tests.

**Gurobi (optional, recommended for full-year models).** Needs a Gurobi licence on your computer:

```
julia --project -e "using Pkg; Pkg.add(string(:Gurobi))"
```

Then pass `optimizer = Gurobi.Optimizer` to `solve_sgep` and `evaluate` (example below). The paper's runs used
barrier without crossover (`Method = 2`, `Crossover = 0`, `BarConvTol = 1e-6`). A full-year model with all
35 years takes about 25 min and 8 GB of memory with Gurobi; reduced models a few minutes.

## Running the code

**Quick example** (2 weeks, 35 weather years, K = 4, HiGHS; 2–3 minutes). Prints costs, RAE, EENS and investments of
the full model, the traditional and the proposed SR:

```
julia --project scripts/quick_example.jl
```

**Tests** (about 2 minutes including compilation):

```
julia --project -e "using Pkg; Pkg.test()"
```

**In your own script** (started with `julia --project`); any LP solver supported by JuMP can be passed as `optimizer`:

```julia
using ScenarioReductionTVW
case = load_case()                              # technologies and costs (data/*.csv)
sc   = load_scenarios(case)                     # 35 weather years × 8760 h
rs   = time_varying_weights_sr(sc, 4; h = 168)  # FFS years, time-varying weights (h = 7 d)
sol  = solve_sgep(case, sc, rs)                 # optimizer = HiGHS.Optimizer by default
ev   = evaluate(case, sc, sol.inv)              # W, EENS on all 35 years
```

With Gurobi:

```julia
using Gurobi, JuMP
opt = optimizer_with_attributes(Gurobi.Optimizer, "Method" => 2, "Crossover" => 0, "BarConvTol" => 1e-6)
sol = solve_sgep(case, sc, rs; optimizer = opt)
ev  = evaluate(case, sc, sol.inv; optimizer = opt)
```

## Code

| File | Content |
|---|---|
| `src/data.jl` | `Case` (dispatchable units, storage, renewables, costs), `Scenarios` (W[t, i, r], D[t, i], π_i) |
| `src/reduction.jl` | `ReducedSet` (selected years y_j, weights π[t, j], assignment j[t, i]); FFS, traditional SR and SR with time-varying weights |
| `src/model.jl` | SGEP: `solve_sgep`, second stage `add_operation!` |
| `src/evaluation.jl` | out-of-sample evaluation, RAE, storage diagnostics |
| `scripts/quick_example.jl` | quick example (2 weeks, HiGHS) |

Units inside the code: **GW, GWh, M€** (the CSV inputs are in MW, MWh, €). Investment costs are annualised;
for horizons shorter than a year they are scaled by T/8760.

### Paper equations → code

| Paper | Code |
|---|---|
| (1) π_{t,j} = Σ_{i∈ℐ_{t,j}} π_i | `weights` in `reduction.jl` |
| FFS and nearest-year redistribution (traditional SR) | `fast_forward_selection`, `traditional_sr` |
| (2) window assignment j_{t,i} (box window, squared Euclidean distance) | `time_varying_weights_sr` |
| (3) objective | `solve_sgep`, `investment_cost` |
| (4a) dispatchable limit, (4c) spillage, (4e) load shedding | `add_operation!`: `p`, `w_sp`, `d_sh` |
| (4b), (4d), (4f) storage charging, discharging, energy limits | `add_operation!`: `p_ch`, `p_dis`, `e` |
| (4g) storage inventory, cyclic | `add_operation!`: `inventory` |
| (4h) power balance | `add_operation!`: `balance` |
| (5) expected-energy error Δ | `storage_diagnostics` (out − in = Σ_t Δ_t) |

ξ_{t,i} stacks the available onshore, offshore and PV power and the demand of hour t [GW].

## Data

**Ownership and terms of use.** The time series and the existing capacities in `data/` are derived from data of the
European Network of Transmission System Operators for Electricity (ENTSO-E): the Pan-European Climate Database
(PECD) and the Ten-Year Network Development Plan (TYNDP) 2024. **These data are the property of ENTSO-E.** We only
processed them (selection of the German node and the target year 2040, aggregation, units) and provide them here
solely to make the results reproducible. They are not covered by the MIT license of this repository and remain
subject to ENTSO-E's terms of use (https://www.entsoe.eu). If you use them, please cite the original sources and
check ENTSO-E's terms. The cost data are derived from PyPSA technology-data and are subject to its license.

- `data/timeseries_DELU_2040.csv`: hourly capacity factors of onshore wind, offshore wind and PV and the demand [MW]
  of the German market node (DE00, written DELU) for the climate years 1982–2016 (35 × 8760 rows).
  Capacity factors: Pan-European Climate Database (PECD, edition 2023.2) of the ENTSO-E TYNDP 2024, target year 2040
  (PV: aggregated `LFSolarPV`). Demand: TYNDP 2024 National Trends demand profiles 2040. Both sources give 8760 hours
  per climate year (no leap days), so no leap-day handling is needed; hour 1 is the first hour of 1 January.
- `data/dispatchable.csv`, `data/storage.csv`, `data/system.csv`: existing capacities (TYNDP 2024 PEMMDB, National
  Trends 2040), installed renewable capacities, and annualised investment and marginal costs from the PyPSA
  technology-data `costs_2040.csv` (discount rate 7 %, CO₂ price 500 €/t). Battery: inverter (power) and storage
  (energy) costs, one power capacity for charging and discharging. Hydrogen: electrolysis, underground H₂ storage,
  H₂-fired CCGT. VOLL 10 000 €/MWh.

## Notes

Features of the model that the letter does not spell out (kept so that the paper's results are reproduced):

- **Fixed generation.** A constant injection of 5.55 GW in the power balance: hydro (run-of-river and reservoir at
  fixed shares of capacity) and other renewable generation at average output (TYNDP 2024), `fixed_generation` in
  `data/system.csv`.
- **Storage specifics.** No standing losses (γ_s = 1). The battery has one power capacity for charging and
  discharging (x^ch = x^dis) and the same efficiency (0.96) both ways. The H₂ turbine has a small marginal cost
  (5.48 €/MWh) on its output, added to the operating cost.
- **Window.** The box window is truncated at the ends of the year (not cyclic); the windowed distance is divided by
  |ℋ_t|, which does not change the assignment. Storage levels are cyclic over the year.
- **Year order.** The scenarios are ordered as in the paper's runs (`PAPER_YEAR_ORDER` in `src/data.jl`). At K = 5,
  adding 1989 or 1998 gives exactly the same FFS objective; floating-point summation in this order selects 1998 (as
  in the paper). Any order is equally valid, but another one may pick 1989 and change the results for K ≥ 5.
- **V with K = 1** equals I (one year with weight 1).
- The evaluation solves one operational problem per weather year with the investments fixed; this equals the
  second stage of the full model.

## License

The code is released under the MIT license, see [LICENSE](LICENSE). The data in `data/` are not covered by
this license: the time series and capacities are the property of ENTSO-E, and the costs are derived from PyPSA
technology-data and subject to its license, see [Data](#data).

## Citation

Y. Werner, J. M. Morales, S. Pineda, and S. Wogrin, "Scenario reduction with time-varying weights for energy system
optimization under uncertainty," IEEE Power Engineering Letters, submitted.
