using ScenarioReductionTVW, JuMP, HiGHS, Test

case = load_case()
data = load_scenarios(case)
opt = HiGHS.Optimizer

@testset "data" begin
    @test size(data.W) == (8760, 35, 3) && size(data.D) == (8760, 35)
    @test sort(data.years) == collect(1982:2016)
    @test sum(data.π) ≈ 1
end

@testset "reduction" begin
    sc = subset(data; hours = 1:24 * 28)
    T = ntimes(sc)
    for K in (1, 3, 5)
        trad = traditional_sr(sc, K)
        @test all(trad.π .≈ trad.π[1:1, :])                                 # constant weights
        for h in (0, 24, 168)
            tv = time_varying_weights_sr(sc, K; h)
            @test tv.y == trad.y                                           # same selected years
            @test all(sum(tv.π; dims = 2) .≈ 1)                          # weights sum to 1 in every hour
            @test all(tv.j[:, tv.y] .== (1:K)')                          # selected years stay in their lane
            @test tv.π ≈ [sum(sc.π[tv.j[t, :] .== k]) for t in 1:T, k in 1:K]    # Eq. (1)
        end
        for h in (T - 1, T, 10T)                                         # h ≥ T − 1: traditional SR
            tv = time_varying_weights_sr(sc, K; h)
            @test tv.j == trad.j && tv.π == trad.π
        end
    end
    @test traditional_sr(sc, 5).y[1:3] == traditional_sr(sc, 3).y  # FFS is nested in K
end

@testset "model" begin
    sc = subset(data; hours = 1:24 * 14, idx = 1:6)
    full = solve_sgep(case, sc, full_set(sc); optimizer = opt)
    ev_full = evaluate(case, sc, full.inv; optimizer = opt)
    @test ev_full.W ≈ full.objective rtol = 1e-6                        # evaluation reproduces the full model
    for rs in (traditional_sr(sc, 2), time_varying_weights_sr(sc, 2; h = 24))
        sol = solve_sgep(case, sc, rs; optimizer = opt)
        @test evaluate(case, sc, sol.inv; optimizer = opt).W >= ev_full.W * (1 - 1e-6)   # full model is optimal
        # storage error, Eq. (5): out − in = Σ_t Δ_t, zero for constant weights
        d, e, T = storage_diagnostics(case, sol, rs), value.(sol.model[:e]), ntimes(sc)
        prev(t) = t == 1 ? T : t - 1
        for (k, s) in enumerate(case.S)
            Δ = sum((rs.π[t, j] - rs.π[prev(t), j]) * e[k, prev(t), j] for t in 1:T, j in 1:2)
            @test d[Symbol(s.name, "_energy_out")] - d[Symbol(s.name, "_energy_in")] ≈ Δ atol = 1e-3
        end
    end
end
