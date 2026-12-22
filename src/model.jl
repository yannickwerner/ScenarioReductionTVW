# Two-stage stochastic generation expansion planning (SGEP, Section II-B) in extensive form.
# Units: GW, GWh, M€. Investment costs are annual; for a horizon of T < 8760 hours they are
# scaled by T/8760.

"Upper bound `v ≤ cap`: a variable bound if `cap` is a number, a constraint if it is a variable."
function upper!(model, v, cap)
    cap isa Number ? set_upper_bound(v, max(cap, 0.0)) : @constraint(model, v <= cap)
    return nothing
end

"""
    add_operation!(model, case, W, D, x, x_ch, x_dis, x_e)

Second-stage variables and constraints (Eqs. 4a–4h) for the scenarios ω = 1:Ω with renewable
availability `W[t, ω, r]` and demand `D[t, ω]` [GW]. The capacities `x[g]`, `x_ch[s]`, `x_dis[s]`,
`x_e[s]` (added dispatchable capacity, storage charging, discharging and energy capacity) are JuMP
variables (planning) or numbers (fixed investments, evaluation). Storage levels are cyclic
(e_0 = e_T), without standing losses (γ_s = 1). Returns the hourly operating cost `cost[t, ω]` [M€].
"""
function add_operation!(model, case::Case, W, D, x, x_ch, x_dis, x_e)
    T, Ω, R = size(W)
    G, S = length(case.G), length(case.S)
    @variables(model, begin
        p[1:G, 1:T, 1:Ω] >= 0          # dispatchable production
        w_sp[1:R, 1:T, 1:Ω] >= 0       # renewable spillage
        d_sh[1:T, 1:Ω] >= 0            # load shedding
        p_ch[1:S, 1:T, 1:Ω] >= 0       # storage charging
        p_dis[1:S, 1:T, 1:Ω] >= 0      # storage discharging
        e[1:S, 1:T, 1:Ω] >= 0          # storage level
    end)
    for t in 1:T, ω in 1:Ω
        for g in 1:G
            upper!(model, p[g, t, ω], case.G[g].P + x[g])                       # (4a)
        end
        for r in 1:R
            set_upper_bound(w_sp[r, t, ω], W[t, ω, r])                          # (4c)
        end
        set_upper_bound(d_sh[t, ω], D[t, ω])                                    # (4e)
        for s in 1:S
            upper!(model, p_ch[s, t, ω], x_ch[s])                               # (4b)
            upper!(model, p_dis[s, t, ω], x_dis[s])                             # (4d)
            upper!(model, e[s, t, ω], x_e[s])                                   # (4f)
        end
    end
    prev(t) = t == 1 ? T : t - 1                                                # cyclic levels
    @constraint(model, inventory[s = 1:S, t = 1:T, ω = 1:Ω],                    # (4g)
        e[s, t, ω] == e[s, prev(t), ω] +
            case.S[s].η_ch * p_ch[s, t, ω] - p_dis[s, t, ω] / case.S[s].η_dis)
    @constraint(model, balance[t = 1:T, ω = 1:Ω],                               # (4h)
        sum(p[g, t, ω] for g in 1:G) + sum(p_dis[s, t, ω] - p_ch[s, t, ω] for s in 1:S) ==
            D[t, ω] - d_sh[t, ω] - sum(W[t, ω, r] - w_sp[r, t, ω] for r in 1:R) - case.fixed_generation)
    return @expression(model, [t = 1:T, ω = 1:Ω],
        sum(case.G[g].C_op * p[g, t, ω] for g in 1:G) + case.C_sh * d_sh[t, ω] +
        sum(case.S[s].C_op_dis * p_dis[s, t, ω] for s in 1:S))
end

"Investment cost [M€] for a horizon of T hours (first line of Eq. 3)."
investment_cost(case::Case, T, x, x_ch, x_dis, x_e) = (T / 8760) * (
    sum(g.C_inv * x[k] for (k, g) in enumerate(case.G)) +
    sum(s.C_ch * x_ch[k] + (s.shared_power ? 0.0 : s.C_dis * x_dis[k]) + s.C_e * x_e[k] for (k, s) in enumerate(case.S)))

"""
    solve_sgep(case, sc, rs; optimizer = HiGHS.Optimizer, silent = true)

Solves the SGEP (Eqs. 3–4) for the reduced set `rs` of the scenarios `sc` (`full_set(sc)` for the
full model): the operating cost of hour t in reduced scenario j is weighted by π[t, j]. Returns the
investments `inv` (GW, GWh; NamedTuple with fields x, x_ch, x_dis, x_e), the `objective` value [M€],
the `solve_time` [s] and the `model`.
"""
function solve_sgep(case::Case, sc::Scenarios, rs::ReducedSet; optimizer = HiGHS.Optimizer, silent::Bool = true)
    T = ntimes(sc)
    model = direct_model(MOI.instantiate(optimizer))   # direct mode: no model copy (memory)
    silent && set_silent(model)
    G, S = length(case.G), length(case.S)
    @variable(model, x[1:G] >= 0)
    @variable(model, x_ch[1:S] >= 0)
    x_dis = [s.shared_power ? x_ch[k] : @variable(model, lower_bound = 0, base_name = "x_dis[$k]")
             for (k, s) in enumerate(case.S)]
    @variable(model, x_e[1:S] >= 0)
    cost = add_operation!(model, case, sc.W[:, rs.y, :], sc.D[:, rs.y], x, x_ch, x_dis, x_e)
    @objective(model, Min, investment_cost(case, T, x, x_ch, x_dis, x_e) + sum(rs.π .* cost))
    optimize!(model)
    check_solved(model)
    inv = (x = value.(x), x_ch = value.(x_ch), x_dis = value.(x_dis), x_e = value.(x_e))
    return (inv = inv, objective = objective_value(model), solve_time = solve_time(model), model = model)
end

"""Asserts an optimal solution. A barrier run without crossover that stalls just short of its
tolerances (Gurobi: SUBOPTIMAL, reported as LOCALLY_SOLVED) is accepted with a warning."""
function check_solved(model)
    st = termination_status(model)
    st == OPTIMAL && return nothing
    st == LOCALLY_SOLVED && primal_status(model) == FEASIBLE_POINT || error("not solved: $st")
    @warn "$st ($(raw_status(model))), using the feasible solution"
end
