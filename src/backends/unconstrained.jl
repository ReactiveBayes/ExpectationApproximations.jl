"""
    UnconstrainedLegendre(n = 8)

Composite Gauss–Legendre quadrature in the unconstrained coordinate of a distribution's domain:
`u = log x` for a positive variable and `u = logit x` for one on the unit interval (see
[`Domain`](@ref)). It is the rule for `Gamma`, `Exponential`, `Chisq`, `Erlang`, `InverseGamma`,
`Weibull` and `Beta` distributions in [`EADefault`](@ref), because the integrands of inference
are rarely smooth in `x` at the boundary: `log x`, `log(1 - x)` and the log-density of a Poisson
or a Bernoulli observation are singular at `0` or `1`, but smooth in `u`.

The density of `u` is unimodal for these families. The rule finds its mode, then splits the
`u` axis into panels, with boundaries where the log-density has fallen by 1, 3, 7, 13, 21, 31 and
43 from the mode, and at distances 1, 2, 4, …, 32 from the mode, so that integrands that grow like
`xᵏ = exp(k u)` are resolved too. Each panel has `n` Gauss–Legendre points, and the weights are the
density at the points, normalised to one. The mass beyond the outermost boundaries is below
`exp(-43)`. With the default `n = 8`, at most about 200 points, `E[log x]` is accurate to about
`1e-12` for a Gamma shape or Beta parameter of 0.05 and above, where Gauss–Laguerre and
Gauss–Jacobi with 16 points are off by up to 6.

A point whose `x` would round to the boundary of the domain, such as `x < floatmin()` for a Gamma
with a shape below about 0.04 or `1 - x < eps()` for a Beta, is placed at the nearest
representable value and keeps its weight. Below those parameters some of the mass is not
representable as a `Float64` at all, and an integrand singular at that boundary loses accuracy:
`E[log x]` under `Gamma(0.01, 1)` is off by about 0.08. Near one, floating-point numbers are
coarser than near zero: `1 - x` at a point close to one carries a relative rounding error of
about `eps() / (1 - x)`, so `E[log(1 - x)]` under a Beta with a second parameter of 0.5 is accurate
only to about `1e-8`, while `E[log x]` under one with a first parameter of 0.5 is accurate to
rounding.

[`GaussLaguerre`](@ref) and [`GaussJacobi`](@ref) remain available, and they are exact for
polynomials in `x`.

`prepare_expectation(UnconstrainedLegendre(), q)` also works for any other continuous univariate
distribution whose log-density is unimodal in the unconstrained coordinate of its
[`domain`](@ref), the real line when it has none. Support is declared only for the families
above. The shapes of a `Gamma` or a `Beta` must be plain numbers, while dual numbers pass through
the scale of a `Gamma` and through the integrand.

```jldoctest
julia> isapprox(BayesBase.expectation(EA.UnconstrainedLegendre(), log, Exponential(1.0)), -Base.MathConstants.eulergamma; rtol = 1e-12)
true
```
"""
struct UnconstrainedLegendre
    nodes::Vector{Float64}   # Gauss–Legendre on [-1, 1]
    weights::Vector{Float64}

    function UnconstrainedLegendre(n::Integer = 8)
        checkpoints(n)
        nodes, weights = gausslegendre(n)
        return new(nodes, weights)
    end
end

Base.length(rule::UnconstrainedLegendre) = length(rule.nodes)
Base.show(io::IO, rule::UnconstrainedLegendre) = print(io, "UnconstrainedLegendre(", length(rule), ")")
Base.:(==)(a::UnconstrainedLegendre, b::UnconstrainedLegendre) = a.nodes == b.nodes
Base.hash(rule::UnconstrainedLegendre, h::UInt) = hash(rule.nodes, hash(:UnconstrainedLegendre, h))

const UnconstrainedFamily = Union{Gamma, Exponential, Chisq, Erlang, InverseGamma, Weibull, Beta}

BayesBase.supports_expectation(::UnconstrainedLegendre, ::Type, ::Type{<:UnconstrainedFamily}) = true

# A Gamma through the rule of its standard form, `v = log(x / θ)`, with analytic drop boundaries
# in `t = v - log(a)` (avoiding `panel_rule`'s 14 bisections) and zero-allocation direct expectation.
function BayesBase.prepare_expectation(rule::UnconstrainedLegendre, q::Gamma)
    a, θ = params(q)
    return gamma_points(rule, shapevalue(a), θ)
end
function BayesBase.expectation(rule::UnconstrainedLegendre, f::F, q::Gamma) where {F}
    a, θ = params(q)
    return gamma_expectation(rule, f, shapevalue(a), θ)
end
BayesBase.prepare_expectation(rule::UnconstrainedLegendre, q::Exponential) = gamma_points(rule, 1.0, scale(q))
BayesBase.expectation(rule::UnconstrainedLegendre, f::F, q::Exponential) where {F} = gamma_expectation(rule, f, 1.0, scale(q))
BayesBase.prepare_expectation(rule::UnconstrainedLegendre, q::Chisq) = gamma_points(rule, shapevalue(q.ν / 2), 2.0)
BayesBase.expectation(rule::UnconstrainedLegendre, f::F, q::Chisq) where {F} = gamma_expectation(rule, f, shapevalue(q.ν / 2), 2.0)
BayesBase.prepare_expectation(rule::UnconstrainedLegendre, q::Erlang) = gamma_points(rule, Float64(shape(q)), scale(q))
BayesBase.expectation(rule::UnconstrainedLegendre, f::F, q::Erlang) where {F} = gamma_expectation(rule, f, Float64(shape(q)), scale(q))

# Positive roots of `exp(t) - 1 - t = y` (right) and `exp(-r) - 1 + r = y` (left), by Halley's method
@inline function gamma_drop_right(y::Float64)
    t = y < 1.0 ? sqrt(2.0 * y) : log1p(y + log1p(y))
    for _ in 1:8
        fp = expm1(t)
        f = fp - t - y
        step = f / (fp - 0.5 * (fp + 1.0) * f / fp)
        t -= step
        abs(step) <= 1.0e-14 * (1.0 + t) && break
    end
    return t
end

@inline function gamma_drop_left(y::Float64)
    y >= 40.0 && return y + 1.0
    r = y < 1.0 ? sqrt(2.0 * y) : y + 1.0 - exp(-(y + 1.0))
    for _ in 1:8
        emr = exp(-r)
        fp = -expm1(-r)
        f = r - fp - y
        step = f / (fp - 0.5 * emr * f / fp)
        r -= step
        abs(step) <= 1.0e-14 * (1.0 + r) && break
    end
    return r
end

@inline function next_gamma_boundary(drops::NTuple{7, Float64}, i::Int, j::Int)
    rmax = @inbounds drops[7]
    rd = @inbounds drops[i]
    ru = j <= length(PANEL_DISTANCES) ? (@inbounds PANEL_DISTANCES[j]) : Inf
    if ru >= rmax
        ru = Inf
    end
    if rd <= ru
        b = rd
        i += 1
        if ru == b
            j += 1
        end
    else
        b = ru
        j += 1
    end
    return b, i, j
end

@inline function prev_gamma_boundary(drops::NTuple{7, Float64}, i::Int, j::Int)
    rd = i >= 1 ? (@inbounds drops[i]) : 0.0
    ru = j >= 1 ? (@inbounds PANEL_DISTANCES[j]) : 0.0
    if rd >= ru
        b = rd
        i -= 1
        if ru == b
            j -= 1
        end
    else
        b = ru
        j -= 1
    end
    return b, i, j
end

@inline function init_gamma_left_j(rmax::Float64)
    j = length(PANEL_DISTANCES)
    while j >= 1 && (@inbounds PANEL_DISTANCES[j]) >= rmax
        j -= 1
    end
    return j
end

@inline function gamma_panel_count(drops::NTuple{7, Float64})
    npanels = 0
    a = 0.0
    i, j = 1, 1
    while i <= 7
        b, i, j = next_gamma_boundary(drops, i, j)
        if b > a
            npanels += 1
            a = b
        end
    end
    return npanels
end

@inline function gamma_unnorm_weight_sum(rule::UnconstrainedLegendre, a::Float64, left_drops::NTuple{7, Float64}, right_drops::NTuple{7, Float64})
    nodes, gl_weights = rule.nodes, rule.weights
    n = length(nodes)
    wsum = 0.0
    # Left panels in ascending order: `t ∈ [-hi, -lo] ⊂ [-left_drops[7], 0]`
    hi = @inbounds left_drops[7]
    i, j = 6, init_gamma_left_j(hi)
    while hi > 0.0
        lo, i, j = prev_gamma_boundary(left_drops, i, j)
        if hi > lo
            half = (hi - lo) / 2
            middle = -(hi + lo) / 2
            @inbounds for k in 1:n
                t = middle + half * nodes[k]
                wsum += gl_weights[k] * half * exp(a * (t - expm1(t)))
            end
            hi = lo
        end
    end
    # Right panels in ascending order: `t ∈ [lo, hi] ⊂ [0, right_drops[7]]`
    lo = 0.0
    i, j = 1, 1
    while i <= 7
        hi_r, i, j = next_gamma_boundary(right_drops, i, j)
        if hi_r > lo
            half = (hi_r - lo) / 2
            middle = (hi_r + lo) / 2
            @inbounds for k in 1:n
                t = middle + half * nodes[k]
                wsum += gl_weights[k] * half * exp(a * (t - expm1(t)))
            end
            lo = hi_r
        end
    end
    return wsum
end

function gamma_points(rule::UnconstrainedLegendre, a::Float64, θ)
    θv = check_gamma_params(a, θ)
    inva = inv(a)
    left_drops = map(d -> gamma_drop_left(d * inva), PANEL_DROPS)
    right_drops = map(d -> gamma_drop_right(d * inva), PANEL_DROPS)
    n = length(rule.nodes)
    total = (gamma_panel_count(left_drops) + gamma_panel_count(right_drops)) * n
    T = typeof(θ * 1.0)
    points = Vector{T}(undef, total)
    weights = Vector{Float64}(undef, total)
    nodes, gl_weights = rule.nodes, rule.weights
    loga = log(a)
    logθ = log(θv)
    lower, upper = log(floatmin(Float64)) - logθ, log(floatmax(Float64)) - logθ

    wsum = 0.0
    pos = 0
    hi = @inbounds left_drops[7]
    i, j = 6, init_gamma_left_j(hi)
    while hi > 0.0
        lo, i, j = prev_gamma_boundary(left_drops, i, j)
        if hi > lo
            half = (hi - lo) / 2
            middle = -(hi + lo) / 2
            @inbounds for k in 1:n
                t = middle + half * nodes[k]
                wt = gl_weights[k] * half * exp(a * (t - expm1(t)))
                wsum += wt
                pos += 1
                points[pos] = θ * exp(clamp(loga + t, lower, upper))
                weights[pos] = wt
            end
            hi = lo
        end
    end
    lo = 0.0
    i, j = 1, 1
    while i <= 7
        hi_r, i, j = next_gamma_boundary(right_drops, i, j)
        if hi_r > lo
            half = (hi_r - lo) / 2
            middle = (hi_r + lo) / 2
            @inbounds for k in 1:n
                t = middle + half * nodes[k]
                wt = gl_weights[k] * half * exp(a * (t - expm1(t)))
                wsum += wt
                pos += 1
                points[pos] = θ * exp(clamp(loga + t, lower, upper))
                weights[pos] = wt
            end
            lo = hi_r
        end
    end
    invsum = inv(wsum)
    @inbounds for k in 1:total
        weights[k] *= invsum
    end
    return ExpectationPointSet(points, weights)
end

function gamma_expectation(rule::UnconstrainedLegendre, f::F, a::Float64, θ) where {F}
    θv = check_gamma_params(a, θ)
    inva = inv(a)
    left_drops = map(d -> gamma_drop_left(d * inva), PANEL_DROPS)
    right_drops = map(d -> gamma_drop_right(d * inva), PANEL_DROPS)
    invsum = inv(gamma_unnorm_weight_sum(rule, a, left_drops, right_drops))
    nodes, gl_weights = rule.nodes, rule.weights
    n = length(nodes)
    loga = log(a)
    logθ = log(θv)
    lower, upper = log(floatmin(Float64)) - logθ, log(floatmax(Float64)) - logθ

    # First left panel sets the accumulator's exact type (supports Duals and vectors)
    hi = @inbounds left_drops[7]
    i, j = 6, init_gamma_left_j(hi)
    lo, i, j = prev_gamma_boundary(left_drops, i, j)
    while hi <= lo && hi > 0.0
        lo, i, j = prev_gamma_boundary(left_drops, i, j)
    end
    half = (hi - lo) / 2
    middle = -(hi + lo) / 2
    t1 = @inbounds middle + half * nodes[1]
    wt1 = @inbounds gl_weights[1] * half * exp(a * (t1 - expm1(t1))) * invsum
    result = wt1 * f(θ * exp(clamp(loga + t1, lower, upper)))
    @inbounds for k in 2:n
        t = middle + half * nodes[k]
        wt = gl_weights[k] * half * exp(a * (t - expm1(t))) * invsum
        result += wt * f(θ * exp(clamp(loga + t, lower, upper)))
    end
    hi = lo

    while hi > 0.0
        lo, i, j = prev_gamma_boundary(left_drops, i, j)
        if hi > lo
            half = (hi - lo) / 2
            middle = -(hi + lo) / 2
            @inbounds for k in 1:n
                t = middle + half * nodes[k]
                wt = gl_weights[k] * half * exp(a * (t - expm1(t))) * invsum
                result += wt * f(θ * exp(clamp(loga + t, lower, upper)))
            end
            hi = lo
        end
    end

    lo = 0.0
    i, j = 1, 1
    while i <= 7
        hi_r, i, j = next_gamma_boundary(right_drops, i, j)
        if hi_r > lo
            half = (hi_r - lo) / 2
            middle = (hi_r + lo) / 2
            @inbounds for k in 1:n
                t = middle + half * nodes[k]
                wt = gl_weights[k] * half * exp(a * (t - expm1(t))) * invsum
                result += wt * f(θ * exp(clamp(loga + t, lower, upper)))
            end
            lo = hi_r
        end
    end
    return result
end

function BayesBase.prepare_expectation(rule::UnconstrainedLegendre, q::Beta)
    a, b = map(shapevalue, params(q))
    us, weights = panel_rule(rule, u -> -a * log1pexp(-u) - b * log1pexp(u), log(a / b))
    lower, upper = log(floatmin(Float64)), logit(prevfloat(1.0))
    return ExpectationPointSet([logistic(clamp(u, lower, upper)) for u in us], weights)
end

# A Normal has mode `m`, symmetric drop boundaries `m ± s * √(2 * drop)`, and full real support.
# Working in standard coordinates `z = (x - m) / s` avoids root-finding, halves the `exp` calls,
# and lets dual numbers pass through both `m` and `s`.
BayesBase.prepare_expectation(rule::UnconstrainedLegendre, q::Normal) = normal_points(rule, mean(q), std(q))
BayesBase.expectation(rule::UnconstrainedLegendre, f::F, q::Normal) where {F} = normal_expectation(rule, f, mean(q), std(q))

function BayesBase.prepare_expectation(rule::UnconstrainedLegendre, q::ContinuousUnivariateDistribution)
    D = something(domain(q), RealLine())
    ℓ = u -> logpdf(q, forward(D, u)) + logjacobian(D, u)
    us, weights = panel_rule(rule, ℓ, unconstrained_mode(ℓ, inverse(D, start_point(q))))
    # points that round onto the boundary, where the density is not defined, are left out
    keep = [insupport(q, forward(D, u)) && isfinite(forward(D, u)) for u in us]
    kept = weights[keep]
    return ExpectationPointSet([forward(D, u) for u in us[keep]], kept ./ sum(kept))
end

start_point(q) = quantile(q, 0.5)

const PANEL_DROPS = (1.0, 3.0, 7.0, 13.0, 21.0, 31.0, 43.0)
const PANEL_DISTANCES = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
const NORMAL_DROP_Z = map(d -> sqrt(2 * d), PANEL_DROPS)

@inline function next_normal_boundary(inv_s::Float64, i::Int, j::Int)
    zmax = last(NORMAL_DROP_Z)
    zd = @inbounds NORMAL_DROP_Z[i]
    zu = j <= length(PANEL_DISTANCES) ? (@inbounds PANEL_DISTANCES[j] * inv_s) : Inf
    if zu >= zmax
        zu = Inf
    end
    if zd <= zu
        b = zd
        i += 1
        if zu == b
            j += 1
        end
    else
        b = zu
        j += 1
    end
    return b, i, j
end

function check_normal_params(m, s)
    mv = Float64(ForwardDiff.value(m))
    sv = Float64(ForwardDiff.value(s))
    (isfinite(mv) && isfinite(sv) && sv > 0) ||
        throw(ArgumentError("the log-density is not finite for Normal($mv, $sv)"))
    return inv(sv)
end

function normal_points(rule::UnconstrainedLegendre, m, s)
    inv_s = check_normal_params(m, s)
    n = length(rule.nodes)
    # Pass 1: count non-empty positive panels on [0, √86]
    npanels = 0
    a = 0.0
    i, j = 1, 1
    while i <= length(NORMAL_DROP_Z)
        b, i, j = next_normal_boundary(inv_s, i, j)
        if b > a
            npanels += 1
            a = b
        end
    end
    half_total = npanels * n
    total = 2 * half_total
    T = typeof(m + s * 1.0)
    points = Vector{T}(undef, total)
    weights = Vector{Float64}(undef, total)
    nodes, gl_weights = rule.nodes, rule.weights
    # Pass 2: fill symmetric negative and positive panels in ascending order
    half_sum = 0.0
    panel = 0
    a = 0.0
    i, j = 1, 1
    while i <= length(NORMAL_DROP_Z)
        b, i, j = next_normal_boundary(inv_s, i, j)
        if b > a
            half = (b - a) / 2
            middle = (b + a) / 2
            pos_base = half_total + panel * n
            neg_base = half_total - panel * n
            @inbounds for k in 1:n
                z = middle + half * nodes[k]
                wt = gl_weights[k] * half * exp(-0.5 * z * z)
                half_sum += wt
                points[pos_base + k] = m + s * z
                weights[pos_base + k] = wt
                points[neg_base - k + 1] = m - s * z
                weights[neg_base - k + 1] = wt
            end
            panel += 1
            a = b
        end
    end
    inv_sum = inv(2 * half_sum)
    @inbounds for k in 1:total
        weights[k] *= inv_sum
    end
    return ExpectationPointSet(points, weights)
end

function normal_expectation(rule::UnconstrainedLegendre, f::F, m, s) where {F}
    inv_s = check_normal_params(m, s)
    nodes, gl_weights = rule.nodes, rule.weights
    n = length(nodes)
    a = 0.0
    i, j = 1, 1
    b, i, j = next_normal_boundary(inv_s, i, j)
    while b <= a && i <= length(NORMAL_DROP_Z)
        b, i, j = next_normal_boundary(inv_s, i, j)
    end
    half = (b - a) / 2
    middle = (b + a) / 2
    z1 = @inbounds middle + half * nodes[1]
    wt1 = @inbounds gl_weights[1] * half * exp(-0.5 * z1 * z1)
    num = wt1 * (f(m - s * z1) + f(m + s * z1))
    half_sum = wt1
    @inbounds for k in 2:n
        z = middle + half * nodes[k]
        wt = gl_weights[k] * half * exp(-0.5 * z * z)
        half_sum += wt
        num += wt * (f(m - s * z) + f(m + s * z))
    end
    a = b
    while i <= length(NORMAL_DROP_Z)
        b, i, j = next_normal_boundary(inv_s, i, j)
        if b > a
            half = (b - a) / 2
            middle = (b + a) / 2
            @inbounds for k in 1:n
                z = middle + half * nodes[k]
                wt = gl_weights[k] * half * exp(-0.5 * z * z)
                half_sum += wt
                num += wt * (f(m - s * z) + f(m + s * z))
            end
            a = b
        end
    end
    return num / (2 * half_sum)
end

# The points in `u` and their normalised weights, for the log-density `ℓ` with mode `m`
function panel_rule(rule::UnconstrainedLegendre, ℓ::L, m::Real) where {L}
    ℓm = ℓ(m)
    isfinite(ℓm) || throw(ArgumentError("the log-density is not finite at its mode $m"))
    left = falls(ℓ, m, ℓm, -1)
    right = falls(ℓ, m, ℓm, 1)
    lower, upper = last(left), last(right)
    boundaries = Float64[left..., m, right...]
    for d in PANEL_DISTANCES
        lower < m - d && push!(boundaries, m - d)
        m + d < upper && push!(boundaries, m + d)
    end
    sort!(boundaries)
    points = Float64[]
    logweights = Float64[]
    for k in 1:(length(boundaries) - 1)
        a, b = boundaries[k], boundaries[k + 1]
        b > a || continue
        half, middle = (b - a) / 2, (b + a) / 2
        for (t, w) in zip(rule.nodes, rule.weights)
            u = middle + half * t
            push!(points, u)
            push!(logweights, log(w * half) + ℓ(u))
        end
    end
    top = maximum(v -> isnan(v) ? -Inf : v, logweights)
    weights = [isfinite(v) ? exp(v - top) : 0.0 for v in logweights]
    return points, weights ./ sum(weights)
end

# The points on one side of the mode where `ℓ` has fallen by each of `PANEL_DROPS`, outwards
function falls(ℓ, m, ℓm, direction)
    found = Float64[]
    inside, step = Float64(m), 1.0e-3 * (1 + abs(m))
    for drop in PANEL_DROPS
        level = ℓm - drop
        above(u) = (value = ℓ(u); !isnan(value) && value > level)
        outside = inside + direction * step
        while above(outside) && abs(outside - m) < 1.0e8
            inside, step = outside, 2step
            outside = inside + direction * step
        end
        for _ in 1:60
            abs(outside - inside) <= 1.0e-6 * abs(outside - m) && break
            middle = (inside + outside) / 2
            above(middle) ? (inside = middle) : (outside = middle)
        end
        push!(found, outside)
        inside, step = outside, abs(outside - m)
    end
    return found
end

# The mode of a unimodal `ℓ`, by bracketing from `u0` and golden-section search
function unconstrained_mode(ℓ, u0)
    u0 = Float64(u0)
    f0 = ℓ(u0)
    isfinite(f0) || throw(ArgumentError("the log-density is not finite at the starting point $u0"))
    step = 1.0e-2 * (1 + abs(u0))
    direction = ℓ(u0 + step) > f0 ? 1 : (ℓ(u0 - step) > f0 ? -1 : 0)
    a, b = u0 - step, u0 + step
    if direction != 0
        inner, value = u0, f0
        while true
            candidate = inner + direction * step
            fcandidate = ℓ(candidate)
            (isnan(fcandidate) || fcandidate <= value || abs(candidate - u0) > 1.0e8) && (b = candidate; break)
            a, inner, value, step = inner, candidate, fcandidate, 2step
        end
        a, b = minmax(a, b)
    end
    ratio = (sqrt(5) - 1) / 2
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    fc, fd = ℓ(c), ℓ(d)
    for _ in 1:200
        abs(b - a) <= 1.0e-10 * (1 + abs(a) + abs(b)) && break
        if fc > fd || isnan(fd)
            b, d, fd = d, c, fc
            c = b - ratio * (b - a)
            fc = ℓ(c)
        else
            a, c, fc = c, d, fd
            d = a + ratio * (b - a)
            fd = ℓ(d)
        end
    end
    return (a + b) / 2
end
