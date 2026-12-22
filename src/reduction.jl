# Scenario reduction (Section II-A): fast-forward selection of |𝒥| = K weather years, then
# constant (traditional SR) or time-varying weights (proposed SR) for the same selected years.
#
# ξ_{t,i} stacks all random variables of hour t in year i: the available power of every
# renewable technology and the demand [GW]. Distances are squared Euclidean.

"""
Reduced set 𝒥 = 1:K: the selected original scenarios `y[j]` (indices into the `Scenarios`, in
order of selection), the weights `π[t, j]` (T × K) and the assignment `j[t, i]` ∈ 1:K of every
original scenario i in every hour t (T × n), with π[t, j] = Σ_{i: j[t,i] = j} π_i (Eq. 1).
"""
struct ReducedSet
    y::Vector{Int}
    π::Matrix{Float64}
    j::Matrix{Int}
end

"Stacked realisations ξ[t, i, r]: the renewable series followed by demand (T × n × (R + 1))."
stacked(sc::Scenarios) = cat(sc.W, sc.D; dims = 3)

"Scenario weights π[t, j] = Σ_{i ∈ ℐ_{j,t}} π_i of an assignment j[t, i] (Eq. 1)."
weights(j::Matrix{Int}, π::Vector{Float64}, K::Int) = [sum(π[j[t, :] .== k]) for t in axes(j, 1), k in 1:K]

"Whole-trajectory distances Δ[i, i'] = Σ_t ‖ξ_{t,i} − ξ_{t,i'}‖²."
function trajectory_distances(ξ::Array{Float64,3})
    T, n, R = size(ξ)
    Δ = zeros(n, n)
    @inbounds for a in 1:n, i in a+1:n
        v = 0.0
        for r in 1:R, t in 1:T
            v += (ξ[t, i, r] - ξ[t, a, r])^2
        end
        Δ[i, a] = Δ[a, i] = v
    end
    return Δ
end

"""
    fast_forward_selection(Δ, π, K)

Fast forward selection (Heitsch & Römisch, 2003): starting from the empty set, repeatedly add the
scenario u that minimises Σ_i π_i min(min_{s ∈ selected} Δ[i, s], Δ[i, u]) until K are selected.
Ties go to the lowest index. Returns the selected indices y_1, …, y_K in order of selection.
"""
function fast_forward_selection(Δ::AbstractMatrix, π::AbstractVector, K::Int)
    n = length(π)
    1 <= K <= n || throw(ArgumentError("need 1 ≤ K ≤ $n"))
    y = Int[]
    dmin = fill(Inf, n)                     # distance of every scenario to the selected set
    for _ in 1:K
        best, bu = Inf, 0
        for u in 1:n
            u in y && continue
            c = 0.0
            for i in 1:n
                c += π[i] * min(dmin[i], Δ[i, u])
            end
            c < best && ((best, bu) = (c, u))
        end
        push!(y, bu)
        dmin .= min.(dmin, view(Δ, :, bu))
    end
    return y
end

"""
    traditional_sr(sc, K)

Traditional SR: FFS of K years on the full-year trajectories; every year i moves its probability
to the nearest selected year (a selected year to itself). Constant weights π[t, j] = π_j.
"""
function traditional_sr(sc::Scenarios, K::Int)
    Δ = trajectory_distances(stacked(sc))
    y = fast_forward_selection(Δ, sc.π, K)
    a = [argmin([Δ[i, s] for s in y]) for i in 1:nscen(sc)]
    a[y] = 1:K
    j = repeat(a', ntimes(sc))
    return ReducedSet(y, weights(j, sc.π, K), j)
end

"""
    time_varying_weights_sr(sc, K; h)

SR with time-varying weights for the years of `traditional_sr`: in every hour t, year i is assigned
to the selected year with the smallest distance over the box window ℋ_t = {s : |t − s| ≤ h} (Eq. 2),

    j[t, i] = argmin_j Σ_{s ∈ ℋ_t} ‖ξ_{s,i} − ξ_{s,y_j}‖²,

and π[t, j] = Σ_{i: j[t,i] = j} π_i (Eq. 1). The window is truncated at the ends of the horizon
(not cyclic); the windowed sum is divided by |ℋ_t|, which does not change the argmin. A selected
year always stays in its own lane, so π[t, j] ≥ π_{y_j} > 0. For h ≥ T − 1 the assignment is the
same in every hour, i.e. the traditional SR.
"""
function time_varying_weights_sr(sc::Scenarios, K::Int; h::Int)
    ξ = stacked(sc)
    T, n, R = size(ξ)
    y = fast_forward_selection(trajectory_distances(ξ), sc.π, K)
    # hourly distances d[t, i, k] = ‖ξ_{t,i} − ξ_{t,y_k}‖²
    d = zeros(T, n, K)
    @inbounds for k in 1:K, i in 1:n
        i == y[k] && continue
        for r in 1:R, t in 1:T
            d[t, i, k] += (ξ[t, i, r] - ξ[t, y[k], r])^2
        end
    end
    # box-window sums via cumulative sums: Σ_{s = max(1, t−h)}^{min(T, t+h)} d[s, i, k]
    c = cumsum(cat(zeros(1, n, K), d; dims = 1); dims = 1)
    hi, lo = min.(T, (1:T) .+ h), max.(1, (1:T) .- h)
    dw = (c[hi .+ 1, :, :] .- c[lo, :, :]) ./ (hi .- lo .+ 1)
    j = [argmin(view(dw, t, i, :)) for t in 1:T, i in 1:n]
    for (k, s) in enumerate(y)
        j[:, s] .= k
    end
    return ReducedSet(y, weights(j, sc.π, K), j)
end

"The original scenarios as a 'reduced' set (the full model): y = ℐ, constant weights π_i."
function full_set(sc::Scenarios)
    T, n = ntimes(sc), nscen(sc)
    return ReducedSet(collect(1:n), repeat(sc.π', T), repeat(collect(1:n)', T))
end
