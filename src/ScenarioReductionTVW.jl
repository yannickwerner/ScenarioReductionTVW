"""
Scenario reduction with time-varying weights for two-stage stochastic generation expansion planning:
code of the IEEE PES Letter. Units inside the code: GW, GWh, M€.
"""
module ScenarioReductionTVW

using CSV, JuMP, HiGHS

const DATA_DIR = normpath(joinpath(@__DIR__, "..", "data"))

include("data.jl")
include("reduction.jl")
include("model.jl")
include("evaluation.jl")

export Case, Dispatchable, Storage, load_case, Scenarios, load_scenarios, subset, ntimes, nscen,
       ReducedSet, traditional_sr, time_varying_weights_sr, full_set, fast_forward_selection, trajectory_distances,
       solve_sgep, evaluate, rae, storage_diagnostics, investment_table

end
