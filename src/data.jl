# Case data and scenarios. The CSV files are in MW, MWh and EUR; inside the code all power is
# in GW, energy in GWh and cost in MEUR (one division by 1e3 when loading).

"Dispatchable unit g ∈ 𝒢 (Eq. 4a): existing capacity P_g [GW], annualised investment cost
C^inv_g [M€/GW/a], marginal cost C^op_g [M€/GWh]. New capacity x_g ≥ 0 is added on top of P_g."
struct Dispatchable
    name::String
    P::Float64
    C_inv::Float64
    C_op::Float64
end

"""
Storage technology s ∈ 𝒮 (Eqs. 4b, 4d, 4f, 4g): charging/discharging efficiencies η^ch, η^dis,
annualised investment costs C^ch, C^dis [M€/GW/a] and C^e [M€/GWh/a], and a marginal cost of
discharging C^op_dis [M€/GWh]. `shared_power = true` (battery): one power capacity bounds both
charging and discharging, i.e. x^dis_s ≡ x^ch_s. Hydrogen: charging = electrolyser, energy = H2
store [GWh_H2], discharging = H2 turbine. No standing losses (γ_s = 1).
"""
struct Storage
    name::String
    η_ch::Float64
    η_dis::Float64
    C_ch::Float64
    C_dis::Float64
    C_e::Float64
    C_op_dis::Float64
    shared_power::Bool
end

"""
The planning case: dispatchable units `G`, storage technologies `S`, renewable technologies
`renewables` with installed capacities `capacity` [GW], a constant injection `fixed_generation`
[GW] (hydro and other renewables at constant output) and the load-shedding cost `C_sh` [M€/GWh].
"""
struct Case
    G::Vector{Dispatchable}
    S::Vector{Storage}
    renewables::Vector{String}
    capacity::Vector{Float64}
    fixed_generation::Float64
    C_sh::Float64
end

"Loads the case from `dir` (dispatchable.csv, storage.csv, system.csv)."
function load_case(dir::AbstractString = DATA_DIR)
    rd(f) = CSV.File(joinpath(dir, f))
    G = [Dispatchable(String(r.name), r.existing_MW / 1e3, r.inv_cost_EUR_per_MW_a / 1e3,
                      r.marginal_cost_EUR_per_MWh / 1e3) for r in rd("dispatchable.csv")]
    S = [Storage(String(r.name), r.eta_ch, r.eta_dis, r.inv_cost_ch_EUR_per_MW_a / 1e3,
                 r.inv_cost_dis_EUR_per_MW_a / 1e3, r.inv_cost_e_EUR_per_MWh_a / 1e3,
                 r.marginal_cost_dis_EUR_per_MWh / 1e3, r.shared_power) for r in rd("storage.csv")]
    sys = Dict(String(r.name) => Float64(r.value) for r in rd("system.csv"))
    res = ["onshore", "offshore", "pv"]
    return Case(G, S, res, [sys[r] / 1e3 for r in res], sys["fixed_generation"] / 1e3, sys["voll"] / 1e3)
end

"""
Original scenarios i ∈ ℐ (weather years) over T hours: available renewable power
`W[t, i, r]` = capacity factor × installed capacity [GW] (Ŵ_{r,t,i}), demand `D[t, i]` [GW]
(D̂_{t,i}), probabilities `π[i]` and the weather `years`.
"""
struct Scenarios
    years::Vector{Int}
    W::Array{Float64,3}
    D::Matrix{Float64}
    π::Vector{Float64}
end

ntimes(sc::Scenarios) = size(sc.D, 1)
nscen(sc::Scenarios) = size(sc.D, 2)

"""
Order of the 35 weather years 1982–2016 as scenarios i = 1:35 in the paper's runs (a random
permutation, `Random.seed!(1234); randperm(35)` in Julia 1.9). The order matters only through
floating-point summation: at K = 5, adding 1989 or 1998 gives exactly the same FFS objective, and
the rounding in this order selects 1998, as in the paper. Any other order is equally valid.
"""
const PAPER_YEAR_ORDER = [1991, 1983, 1990, 1995, 1999, 2010, 2014, 1993, 2008, 2011, 1982, 2013,
    1998, 1996, 1986, 1992, 2000, 1997, 2016, 2007, 2009, 2001, 2012, 1994, 2005, 2004, 1988, 1984,
    1985, 2002, 2006, 2003, 1987, 1989, 2015]

"""
    load_scenarios(case; years = PAPER_YEAR_ORDER, file)

Equiprobable weather-year scenarios, in the order of `years`, from the time-series file (columns
year, hour, one capacity factor per renewable technology, demand_MW). `subset` shortens the horizon.
"""
function load_scenarios(case::Case; years = PAPER_YEAR_ORDER,
                        file = joinpath(DATA_DIR, "timeseries_DELU_2040.csv"))
    f = CSV.File(file)
    col(name, y) = Float64.(getproperty(f, Symbol(name))[f.year .== y])
    W = cat((reduce(hcat, [col(r, y) for y in years]) .* cap for (r, cap) in zip(case.renewables, case.capacity))...;
            dims = 3)
    D = reduce(hcat, [col("demand_MW", y) for y in years]) ./ 1e3
    n = length(years)
    return Scenarios(collect(years), W, D, fill(1 / n, n))
end

"The scenarios restricted to `hours` and/or the scenario indices `idx` (probabilities renormalised)."
function subset(sc::Scenarios; hours = 1:ntimes(sc), idx = 1:nscen(sc))
    π = idx == 1:nscen(sc) ? sc.π : sc.π[idx] ./ sum(sc.π[idx])
    return Scenarios(sc.years[idx], sc.W[hours, idx, :], sc.D[hours, idx], π)
end
