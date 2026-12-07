"""
    DoubleExponential(n = 48; rtol = 1e-6, refinements = 2)

Mixed double-exponential (Takahasi–Mori / Mori–Sugihara) quadrature with `n` points for positive
continuous distributions, which halves its step up to `refinements` times for an integrand that
the `n` points do not resolve: `Gamma`, `Exponential`, `Chisq`, `Erlang`, `InverseGamma` and `Weibull`
(and `ExponentialFamily.GammaShapeRate` when `ExponentialFamily` is loaded). It is the rule for
these families in [`EADefault`](@ref).

In the log coordinate `v = log(x / θ)` of a standard `Gamma(a, 1)`, the log-density `a v - eᵛ`
decays double-exponentially as `v → +∞` but only single-exponentially as `v → -∞`, stretching to
`v ≈ -43 / a` for small shapes `a`. Applying the shape-scaled Mori–Sugihara mixed double-exponential
map

    v(u) = log(a) + u - e⁻ᵘ / a,      dv/du = 1 + e⁻ᵘ / a

makes **both** tails of the transformed density decay double-exponentially (`exp(-e⁻ᵘ)` on the left
and `exp(-a eᵘ)` on the right) while keeping logarithmic and algebraic boundary singularities such
as `log x` smooth in `u`. A uniform trapezoidal rule of `n` points on the drop-42 interval
`[u_lo, u_hi]` therefore converges super-exponentially: with `n = 48` points, `E[log x]` and the
moments `E[xᵏ]` for `k ≤ 3` are accurate to about `1e-14` across shapes `a ∈ [0.05, 10⁸]`, where
[`UnconstrainedLegendre`](@ref) takes 112 to 184 points, and a product of two such distributions
takes `48²` points instead of `112²` to `184²`. The direct `BayesBase.expectation` does not
allocate.

That accuracy holds for integrands that are smooth on the scale of the distribution, such as
logarithms, powers and the log-densities of observations. An integrand that changes over a fraction
of the standard deviation `σ`, such as `log(logistic(30 (x - c) / σ))`, needs more points, and
the direct `BayesBase.expectation(rule, f, q)` finds that out from the integrand. The odd and the
even nodes are two trapezoidal rules of twice the step, and half of the difference of their
expectations estimates the error of either. While it exceeds `rtol E|f|`, in any entry of an
array, the midpoints of the nodes are added, which halves the step and keeps every value of the
integrand computed so far: `n = 48` points become 95, then 189 (Bailey, Jeyabalan & Li, 2005).
An integrand that the `n` points resolve is evaluated `n` times and gets exactly the sum over the
prepared points. Convergence is judged on the values of dual numbers. A value that is neither
real nor an array of reals is not refined, and neither is an entry that is not finite at some
node, which no step would make finite.

For the covariances of `log(logistic(k (x - c) / σ))` with `log x` and `x`, with `k` of 10 and 30
and `c` within two standard deviations of the mean, the 48 points alone have a median relative
error of `8e-4`, [`UnconstrainedLegendre`](@ref) of `2e-5` with about 156 points and the refined
rule of `8e-9` with 189. A kink or a jump converges only algebraically under all of them, to
about `1e-4`, unless it falls on a panel boundary of `UnconstrainedLegendre`.

A point set from `BayesBase.prepare_expectation(rule, q)` is prepared before any integrand is
known: it holds the `n` points and is not refined, so that it differs from the direct expectation
where that is refined. `refinements = 0` turns the refinement off, and
`DoubleExponential(189; refinements = 0)` prepares the finest set of the default.

`InverseGamma(α, θ)` is integrated as `θ / Y` with `Y ~ Gamma(α, 1)`, and `Weibull(k, θ)` as
`θ Y^(1/k)` with `Y ~ Exponential(1)`.

As in [`UnconstrainedLegendre`](@ref), a point whose `x` would fall outside the positive normal
`Float64` numbers (`x < floatmin()` or `x > floatmax()`) is clamped to the nearest of them and keeps
its weight. Dual numbers pass through the scale `θ` and through the integrand, while shape parameters
must be plain numbers.

# References
- Takahasi, H. & Mori, M. (1974). *Double Exponential Formulas for Numerical Integration*.
  Publ. RIMS, Kyoto Univ., 9(3), 721–741. doi:10.2977/prims/1195192451
- Sugihara, M. (1997). *Optimality of the double exponential formula — functional analysis approach*.
  Numerische Mathematik, 75(3), 379–395. doi:10.1007/s002110050244
- Mori, M. & Sugihara, M. (2001). *The double-exponential transformation in numerical analysis*.
  Journal of Computational and Applied Mathematics, 127(1–2), 287–296. doi:10.1016/S0377-0427(00)00501-X
- Bailey, D. H., Jeyabalan, K. & Li, X. S. (2005). *A comparison of three high-precision quadrature
  schemes*. Experimental Mathematics, 14(3), 317–329. doi:10.1080/10586458.2005.10128931
- Trefethen, L. N. & Weideman, J. A. C. (2014). *The Exponentially Convergent Trapezoidal Rule*.
  SIAM Review, 56(3), 385–458. doi:10.1137/130932132

```jldoctest
julia> isapprox(BayesBase.expectation(EA.DoubleExponential(), log, Gamma(1.0, 2.0)), -Base.MathConstants.eulergamma + log(2.0); rtol = 1e-12)
true
```
"""
struct DoubleExponential
    n::Int
    rtol::Float64
    refinements::Int

    function DoubleExponential(n::Integer = 48; rtol::Real = DE_RTOL, refinements::Integer = DE_REFINEMENTS)
        checkpoints(n)
        n >= 2 || throw(ArgumentError("DoubleExponential needs at least 2 points, got $n"))
        rtol >= 0 || throw(ArgumentError("DoubleExponential needs a non-negative rtol, got $rtol"))
        0 <= refinements <= 16 || throw(ArgumentError("DoubleExponential takes between 0 and 16 refinements, got $refinements"))
        # `abs` turns `-0.0` into `0.0`, which `==` equates with it, so that `hash` agrees
        return new(Int(n), abs(Float64(rtol)), Int(refinements))
    end
end

const DE_RTOL = 1.0e-6
const DE_REFINEMENTS = 2

Base.length(rule::DoubleExponential) = rule.n
function Base.show(io::IO, rule::DoubleExponential)
    print(io, "DoubleExponential(", rule.n)
    if rule.rtol != DE_RTOL || rule.refinements != DE_REFINEMENTS
        print(io, "; rtol = ", rule.rtol, ", refinements = ", rule.refinements)
    end
    return print(io, ")")
end
Base.:(==)(a::DoubleExponential, b::DoubleExponential) = a.n == b.n && a.rtol == b.rtol && a.refinements == b.refinements
Base.hash(rule::DoubleExponential, h::UInt) = hash(rule.n, hash(rule.rtol, hash(rule.refinements, hash(:DoubleExponential, h))))

const PositiveDEFamily = Union{Gamma, Exponential, Chisq, Erlang, InverseGamma, Weibull}

BayesBase.supports_expectation(::DoubleExponential, ::Type, ::Type{<:PositiveDEFamily}) = true

function BayesBase.prepare_expectation(rule::DoubleExponential, q::Gamma)
    a, θ = params(q)
    return gamma_de_points(rule.n, shapevalue(a), θ)
end
function BayesBase.expectation(rule::DoubleExponential, f::F, q::Gamma) where {F}
    a, θ = params(q)
    return gamma_de_expectation(rule, f, shapevalue(a), θ)
end

BayesBase.prepare_expectation(rule::DoubleExponential, q::Exponential) = gamma_de_points(rule.n, 1.0, scale(q))
BayesBase.expectation(rule::DoubleExponential, f::F, q::Exponential) where {F} = gamma_de_expectation(rule, f, 1.0, scale(q))

BayesBase.prepare_expectation(rule::DoubleExponential, q::Chisq) = gamma_de_points(rule.n, shapevalue(q.ν / 2), 2.0)
BayesBase.expectation(rule::DoubleExponential, f::F, q::Chisq) where {F} = gamma_de_expectation(rule, f, shapevalue(q.ν / 2), 2.0)

BayesBase.prepare_expectation(rule::DoubleExponential, q::Erlang) = gamma_de_points(rule.n, Float64(shape(q)), scale(q))
BayesBase.expectation(rule::DoubleExponential, f::F, q::Erlang) where {F} = gamma_de_expectation(rule, f, Float64(shape(q)), scale(q))

# `InverseGamma(α, θ)` is `θ / Y`, so `x / θ = 1 / (α exp(vs))`, decreasing in `vs`
function BayesBase.prepare_expectation(rule::DoubleExponential, q::InverseGamma)
    α, θ = shapevalue(shape(q)), scale(q)
    check_shape_scale(:InverseGamma, α, θ)
    return de_points(rule.n, α, θ, InverseGammaPoint(α), true)
end
function BayesBase.expectation(rule::DoubleExponential, f::F, q::InverseGamma) where {F}
    α, θ = shapevalue(shape(q)), scale(q)
    check_shape_scale(:InverseGamma, α, θ)
    return de_expectation(rule, f, α, θ, InverseGammaPoint(α), true)
end

# `Weibull(k, θ)` is `θ Y^(1/k)` with `Y ~ Exponential(1)`, so `x / θ = exp(vs / k)`
function BayesBase.prepare_expectation(rule::DoubleExponential, q::Weibull)
    k, θ = shapevalue(shape(q)), scale(q)
    check_shape_scale(:Weibull, k, θ)
    return de_points(rule.n, 1.0, θ, WeibullPoint(inv(k)), false)
end
function BayesBase.expectation(rule::DoubleExponential, f::F, q::Weibull) where {F}
    k, θ = shapevalue(shape(q)), scale(q)
    check_shape_scale(:Weibull, k, θ)
    return de_expectation(rule, f, 1.0, θ, WeibullPoint(inv(k)), false)
end

const DE_TAIL_DROP = 42.0

# Principal branch W₀(z) of the Lambert W function for z ≥ 0, by Halley's method to Float64 precision
@inline function lambert_w0(z::Float64)
    z == 0.0 && return 0.0
    w = z < 1.0 ? z / (1.0 + z) : log(z) - log(log(z) + 1.0)
    w = max(w, 0.0)
    for _ in 1:6
        ew = exp(w)
        f = w * ew - z
        fp = ew * (w + 1.0)
        step = f / (fp - (w + 2.0) * f / (2.0 * (w + 1.0)))
        w -= step
        abs(step) <= 1.0e-15 * (1.0 + abs(w)) && break
    end
    return w
end

@inline function check_shape_scale(family::Symbol, shape::Float64, θ)
    θv = Float64(ForwardDiff.value(θ))
    (isfinite(shape) && shape > 0 && isfinite(θv) && θv > 0) ||
        throw(ArgumentError("the $family parameters must be finite and positive, got shape = $shape, scale = $θv"))
    return nothing
end

# `θ exp(y)` for a scale `θ`, which may be a dual number, clamped to the positive normal `Float64`
# numbers: a point that would round to zero or overflow keeps its weight at the nearest of them
@inline positive_point(θ, y) = clamp(θ * exp(y), floatmin(Float64), floatmax(Float64))

# Log-density (up to a constant) and derivative of the Mori–Sugihara DE coordinate `u`:
#   v(u) = log(a) + vs(u),  vs(u) = u - exp(-u) / a
#   g(u) = a * (vs - expm1(vs)) + log1p(exp(-u) / a)
@inline function gamma_de_logweight(u::Float64, a::Float64, inva::Float64)
    t = exp(-u) * inva
    vs = u - t
    return vs, a * (vs - expm1(vs)) + log1p(t)
end

@inline function gamma_de_logweight_deriv(u::Float64, a::Float64, inva::Float64)
    t = exp(-u) * inva
    vs = u - t
    evs = vs < -50.0 ? 0.0 : exp(vs)
    g = a * (vs - (evs - 1.0)) + log1p(t)
    gp = a * (1.0 - evs) * (1.0 + t) - t / (1.0 + t)
    return g, gp
end

# Endpoints `[u_lo, u_hi]` where the Mori–Sugihara DE log-density `g(u)` has dropped by `D` below
# its reference value `g(u₀) = log1p(W₀(1 / a))`, solved by safeguarded Newton–bisection.
function solve_gamma_de_bounds(a::Float64, D::Float64 = DE_TAIL_DROP)
    inva = inv(a)
    u0 = lambert_w0(inva)
    g0 = log1p(u0)
    target = g0 - D
    s = sqrt(2.0 * D * inva)

    # Right root (u > u₀): g is strictly decreasing on (u₀, ∞)
    lo_r = u0
    hi_r = u0 + max(1.0e-12, min(s, 1.0))
    while gamma_de_logweight(hi_r, a, inva)[2] > target
        lo_r = hi_r
        hi_r = u0 + 2.0 * (hi_r - u0)
    end
    u_hi = 0.5 * (lo_r + hi_r)
    for _ in 1:16
        g, gp = gamma_de_logweight_deriv(u_hi, a, inva)
        diff = g - target
        if diff > 0.0
            lo_r = u_hi
        else
            hi_r = u_hi
        end
        abs(hi_r - lo_r) <= 1.0e-11 * (1.0 + abs(u_hi - u0)) && break
        unew = gp < 0.0 ? u_hi - diff / gp : 0.5 * (lo_r + hi_r)
        unew = (lo_r < unew < hi_r) ? unew : 0.5 * (lo_r + hi_r)
        # Newton's steps come from one side, where the bracket does not close: a step this short
        # leaves an error of its square
        done = abs(unew - u_hi) <= 1.0e-8 * (1.0 + abs(u_hi - u0))
        u_hi = unew
        done && break
    end

    # Left root (u < u₀): bracket where g drops below `target`
    hi_l = u0
    lo_l = u0 - max(1.0e-12, min(s, 2.0))
    while gamma_de_logweight(lo_l, a, inva)[2] > target
        hi_l = lo_l
        lo_l = u0 - 2.0 * (u0 - lo_l)
    end
    u_lo = 0.5 * (lo_l + hi_l)
    for _ in 1:16
        g, gp = gamma_de_logweight_deriv(u_lo, a, inva)
        diff = g - target
        if diff > 0.0
            hi_l = u_lo
        else
            lo_l = u_lo
        end
        abs(hi_l - lo_l) <= 1.0e-11 * (1.0 + abs(u_lo - u0)) && break
        unew = gp > 0.0 ? u_lo - diff / gp : 0.5 * (lo_l + hi_l)
        unew = (lo_l < unew < hi_l) ? unew : 0.5 * (lo_l + hi_l)
        done = abs(unew - u_lo) <= 1.0e-8 * (1.0 + abs(u_lo - u0))
        u_lo = unew
        done && break
    end

    return u_lo, u_hi, g0
end

# `Exponential` and `Weibull` distributions use the bounds of a unit shape, which are computed once
const UNIT_SHAPE_DE_BOUNDS = solve_gamma_de_bounds(1.0)
gamma_de_bounds(a::Float64) = a == 1.0 ? UNIT_SHAPE_DE_BOUNDS : solve_gamma_de_bounds(a)

# `θ y` for a scale `θ`, which may be a dual number, clamped like `positive_point`
@inline positive_scaled(θ, y) = clamp(θ * y, floatmin(Float64), floatmax(Float64))

# `x / θ` at the standard coordinate `vs = log(y / a)` of `Y ~ Gamma(a, 1)`, given `exp(vs)`
struct GammaPoint
    a::Float64
end
struct InverseGammaPoint
    α::Float64
end
struct WeibullPoint
    invk::Float64
end
@inline (p::GammaPoint)(vs::Float64, evs::Float64) = p.a * evs
@inline (p::InverseGammaPoint)(vs::Float64, evs::Float64) = inv(p.α * evs)
@inline (p::WeibullPoint)(vs::Float64, evs::Float64) = exp(vs * p.invk)

# The standard coordinate `vs` at `u`, `exp(vs)`, and the weight `exp(g(u) - g0)` before
# normalisation, as `(1 + t) exp(a (vs - expm1(vs)) - g0)` with `t = exp(-u) / a`. One of `exp(vs)`
# and `expm1(vs)` gives the other without loss: `expm1` where `exp(vs) - 1` would cancel, `exp`
# where `expm1(vs) + 1` would round to zero.
@inline function de_values(u::Float64, a::Float64, inva::Float64, g0::Float64)
    t = exp(-u) * inva
    vs = u - t
    if vs < -1.0
        evs = exp(vs)
        em = evs - 1.0
    else
        em = expm1(vs)
        evs = em + 1.0
    end
    return vs, evs, (1.0 + t) * exp(a * (vs - em) - g0)
end

# The nodes of the rule of `n` points for `x = θ point(vs, exp(vs))`, a monotone function of
# `Y ~ Gamma(a, 1)`: `de_node` gives `x / θ` and the weight before normalisation of the `k`-th.
# They run up `u`, or down it when `descending`, for a decreasing function, so that the points are
# ascending in `x` either way.
struct DENodes{P}
    n::Int
    a::Float64
    inva::Float64
    u_lo::Float64
    u_hi::Float64
    h::Float64
    g0::Float64
    point::P
    descending::Bool
end
function DENodes(n::Int, a::Float64, point::P, descending::Bool) where {P}
    u_lo, u_hi, g0 = gamma_de_bounds(a)
    return DENodes{P}(n, a, inv(a), u_lo, u_hi, (u_hi - u_lo) / (n - 1), g0, point, descending)
end
@inline function de_node(nodes::DENodes, k::Int)
    u = nodes.descending ? nodes.u_hi - (k - 1) * nodes.h : nodes.u_lo + (k - 1) * nodes.h
    vs, evs, w = de_values(u, nodes.a, nodes.inva, nodes.g0)
    return nodes.point(vs, evs), w
end

# The `n` nodes of a direct expectation, which needs the sum of their weights before the first
# term: kept on the stack when there are at most `DE_STORED` of them, so that each is computed
# once, and computed again from `nodes` otherwise. Both are of one type, so that an integrand
# compiles one sum.
const DE_STORED = 64
struct DEFirstNodes{P}
    nodes::DENodes{P}
    stored::Bool
    values::NTuple{DE_STORED, Tuple{Float64, Float64}}
end
function DEFirstNodes(nodes::DENodes{P}) where {P}
    stored = nodes.n <= DE_STORED
    values = ntuple(k -> stored && k <= nodes.n ? de_node(nodes, k) : (0.0, 0.0), Val(DE_STORED))
    return DEFirstNodes{P}(nodes, stored, values)
end
@inline de_node(first::DEFirstNodes, k::Int) = first.stored ? (@inbounds first.values[k]) : de_node(first.nodes, k)

function de_points(n::Int, a::Float64, θ, point::P, descending::Bool) where {P}
    nodes = DENodes(n, a, point, descending)
    points = Vector{typeof(θ * 1.0)}(undef, n)
    weights = Vector{Float64}(undef, n)
    wsum = 0.0
    @inbounds for k in 1:n
        y, wk = de_node(nodes, k)
        wsum += wk
        points[k] = positive_scaled(θ, y)
        weights[k] = wk
    end
    invsum = inv(wsum)
    @inbounds for k in 1:n
        weights[k] *= invsum
    end
    return ExpectationPointSet(points, weights)
end

# The direct expectation: over `de_points`, summed in the same order, without allocating. With
# refinements, the step is halved where the integrand needs it; `n` points are the rule without.
de_expectation(n::Int, f::F, a::Float64, θ, point::P, descending::Bool) where {F, P} =
    de_expectation(DoubleExponential(n; refinements = 0), f, a, θ, point, descending)
function de_expectation(rule::DoubleExponential, f::F, a::Float64, θ, point::P, descending::Bool) where {F, P}
    return de_refined_sum(DEFirstNodes(DENodes(rule.n, a, point, descending)), rule, f, θ)
end

# The size of a value of the integrand, by which convergence is judged: of each entry of an array
# on its own, and of the value of a dual number. `nothing` for a type without one, whose
# expectation is not refined.
de_plain(x::Real) = Float64(x)
de_plain(x::ForwardDiff.Dual) = de_plain(ForwardDiff.value(x))
de_magnitude(x::Real) = abs(de_plain(x))
de_magnitude(x::AbstractArray{<:Real}) = map(de_magnitude, x)
de_magnitude(x) = nothing

@inline de_scale(w::Float64, m) = w * m
@inline de_scale(::Float64, ::Nothing) = nothing
@inline de_add(a, b) = a + b
@inline de_add(::Nothing, ::Nothing) = nothing

# Two interlaced trapezoidal rules of step `2h`, with sums `SA` and `SB` of `w f` and `WA` and `WB`
# of `w`, make the rule of step `h`. Half of their difference estimates the error of either, an
# upper estimate of the error of their union: the rule is refined while that exceeds `rtol E|f|`
# in some entry, where `N` is the sum of `w |f|` over both. An entry whose difference is not finite
# holds a value that is not finite, which no step makes finite, and is left as it is.
de_converged(SA, WA, SB, WB, ::Nothing, rtol) = true
function de_converged(SA, WA, SB, WB, N, rtol)
    δ = de_magnitude(SA * inv(WA) - SB * inv(WB))
    return all(@. (δ <= (2 * rtol / (WA + WB)) * N) | !isfinite(δ))
end

# The sums of `w f`, `w |f|` and `w` over the midpoints of the `n` nodes of step `h`. The first
# term sets their types, so that dual numbers and vectors pass through.
function de_midpoint_sums(nodes::DENodes, n::Int, h::Float64, f::F, θ) where {F}
    vs, evs, w = de_values(nodes.u_lo + h / 2, nodes.a, nodes.inva, nodes.g0)
    v = f(positive_scaled(θ, nodes.point(vs, evs)))
    S, N, W = w * v, de_scale(w, de_magnitude(v)), w
    for k in 2:(n - 1)
        vs, evs, w = de_values(nodes.u_lo + (k - 0.5) * h, nodes.a, nodes.inva, nodes.g0)
        v = f(positive_scaled(θ, nodes.point(vs, evs)))
        S += w * v
        N = de_add(N, de_scale(w, de_magnitude(v)))
        W += w
    end
    return S, N, W
end

# The expectation over `de_points`, summed in the same order, when its odd and its even nodes
# agree: an integrand that the `n` points resolve gets exactly what the prepared point set gives.
# Otherwise the midpoints are added, up to `rule.refinements` times. The first term sets the types
# of the sums, so that dual numbers and vectors pass through.
function de_refined_sum(first::DEFirstNodes, rule::DoubleExponential, f::F, θ) where {F}
    nodes = first.nodes
    n, h = nodes.n, nodes.h
    wsum = 0.0
    for k in 1:n
        wsum += de_node(first, k)[2]
    end
    invsum = inv(wsum)
    y, wk = de_node(first, 1)
    v = f(positive_scaled(θ, y))
    result = (wk * invsum) * v
    SA, WA, N = wk * v, wk, de_scale(wk, de_magnitude(v))
    y, wk = de_node(first, 2)
    v = f(positive_scaled(θ, y))
    result += (wk * invsum) * v
    SB, WB, N = wk * v, wk, de_add(N, de_scale(wk, de_magnitude(v)))
    for k in 3:n
        y, wk = de_node(first, k)
        v = f(positive_scaled(θ, y))
        result += (wk * invsum) * v
        N = de_add(N, de_scale(wk, de_magnitude(v)))
        if isodd(k)
            SA += wk * v
            WA += wk
        else
            SB += wk * v
            WB += wk
        end
    end
    (rule.refinements == 0 || de_converged(SA, WA, SB, WB, N, rule.rtol)) && return result
    for _ in 1:rule.refinements
        # the `n` nodes and their midpoints are the two halves of the rule of step `h / 2`
        SA, WA = SA + SB, WA + WB
        SB, NB, WB = de_midpoint_sums(nodes, n, h, f, θ)
        N = de_add(N, NB)
        h, n = h / 2, 2 * n - 1
        de_converged(SA, WA, SB, WB, N, rule.rtol) && break
    end
    return (SA + SB) * inv(WA + WB)
end

# `Gamma(a, θ)` is `θ Y`, so `x / θ = a exp(vs)`
function gamma_de_points(n::Int, a::Float64, θ)
    check_shape_scale(:Gamma, a, θ)
    return de_points(n, a, θ, GammaPoint(a), false)
end
function gamma_de_expectation(rule::Union{Int, DoubleExponential}, f::F, a::Float64, θ) where {F}
    check_shape_scale(:Gamma, a, θ)
    return de_expectation(rule, f, a, θ, GammaPoint(a), false)
end
