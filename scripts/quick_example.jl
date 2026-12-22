# Quick example (2-3 minutes with HiGHS): the first two weeks of the year, all 35 weather years,
# K = 4 selected years. Full model, traditional SR and SR with time-varying weights (h = 1 d),
# each evaluated on all 35 years. Investment costs are scaled to the horizon.
#   julia --project scripts/quick_example.jl
using ScenarioReductionTVW, JuMP, HiGHS, Printf

case = load_case()
sc = subset(load_scenarios(case); hours = 1:2 * 168)
K, h = 4, 24
opt = HiGHS.Optimizer

trad = traditional_sr(sc, K)
tv = time_varying_weights_sr(sc, K; h)
println("Selected years: ", sc.years[trad.y])
println("Weights, traditional SR: ", round.(trad.π[1, :]; digits = 3))
println("Time-varying weights change in ", count(t -> tv.π[t, :] != tv.π[t-1, :], 2:ntimes(sc)), " of ", ntimes(sc), " hours")

W_full = NaN
for (name, rs) in ["full" => full_set(sc), "I" => trad, "V" => tv]
    sol = solve_sgep(case, sc, rs; optimizer = opt)
    ev = evaluate(case, sc, sol.inv; optimizer = opt)
    name == "full" && (global W_full = ev.W)
    d = storage_diagnostics(case, sol, rs)
    x = investment_table(case, sol.inv)
    @printf("%-4s W = %8.1f M€  RAE = %6.2f %%  EENS = %7.1f GWh  OCGT %5.1f CCGT %5.1f H2 turbine %5.1f GW  H2 in/out %6.0f/%6.0f GWh\n",
            name, ev.W, 100 * rae(ev.W, W_full), ev.EENS, x.x_OCGT, x.x_CCGT, x.x_hydrogen_dis,
            d.hydrogen_energy_in, d.hydrogen_energy_out)
end
