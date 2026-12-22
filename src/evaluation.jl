# Out-of-sample evaluation (Section III-A) and storage diagnostics (Appendix).

"""
    evaluate(case, sc, inv; optimizer = HiGHS.Optimizer)

Fixes the investments `inv` (from `solve_sgep`) and solves the operation (Eq. 4, cost of Eq. 3)
for every original scenario i separately; with fixed investments the years are independent, so
this equals the full model's second stage. Returns, in M€ and GWh:
- `investment_cost`, `operating_cost` = Σ_i π_i op_i, `W` = their sum,
- `EENS` = Σ_i π_i Σ_t d^sh_{t,i} (expected energy not served).
"""
function evaluate(case::Case, sc::Scenarios, inv; optimizer = HiGHS.Optimizer)
    op, shed = zeros(nscen(sc)), zeros(nscen(sc))
    for i in 1:nscen(sc)
        model = direct_model(MOI.instantiate(optimizer))
        set_silent(model)
        cost = add_operation!(model, case, sc.W[:, i:i, :], sc.D[:, i:i], inv.x, inv.x_ch, inv.x_dis, inv.x_e)
        @objective(model, Min, sum(cost))
        optimize!(model)
        check_solved(model)
        op[i], shed[i] = objective_value(model), sum(value.(model[:d_sh]))
    end
    ic = investment_cost(case, ntimes(sc), inv.x, inv.x_ch, inv.x_dis, inv.x_e)
    oc = sum(sc.π .* op)
    return (investment_cost = ic, operating_cost = oc, W = ic + oc, EENS = sum(sc.π .* shed))
end

"Relative approximation error RAE = (W − W_full) / W_full."
rae(W, W_full) = (W - W_full) / W_full

"""
    storage_diagnostics(case, sol, rs)

Weighted storage operation of a solved SGEP (`sol` from `solve_sgep` with the reduced set `rs`),
per storage technology s [GWh into / out of the store]:
- `<s>_energy_in`  = Σ_{t,j} π[t, j] η^ch p^ch_{t,j}  (stored),
- `<s>_energy_out` = Σ_{t,j} π[t, j] p^dis_{t,j} / η^dis  (withdrawn).
Levels are cyclic, so the two are equal for constant weights. With time-varying weights,
out − in = Σ_t Δ_t, the expected energy created by the weight changes (Eq. 5).
"""
function storage_diagnostics(case::Case, sol, rs::ReducedSet)
    ch, dis = value.(sol.model[:p_ch]), value.(sol.model[:p_dis])
    out = Pair{Symbol,Float64}[]
    for (k, s) in enumerate(case.S)
        push!(out, Symbol("$(s.name)_energy_in") => sum(rs.π[t, j] * s.η_ch * ch[k, t, j] for t in axes(rs.π, 1), j in axes(rs.π, 2)))
        push!(out, Symbol("$(s.name)_energy_out") => sum(rs.π[t, j] * dis[k, t, j] / s.η_dis for t in axes(rs.π, 1), j in axes(rs.π, 2)))
    end
    return (; out...)
end

"Investments as named values in GW (power) and GWh (energy)."
function investment_table(case::Case, inv)
    cols = Pair{Symbol,Float64}[Symbol("x_$(g.name)") => inv.x[k] for (k, g) in enumerate(case.G)]
    for (k, s) in enumerate(case.S)
        if s.shared_power
            push!(cols, Symbol("x_$(s.name)_power") => inv.x_ch[k])
        else
            push!(cols, Symbol("x_$(s.name)_ch") => inv.x_ch[k], Symbol("x_$(s.name)_dis") => inv.x_dis[k])
        end
        push!(cols, Symbol("x_$(s.name)_energy") => inv.x_e[k])
    end
    return (; cols...)
end
