"""
    DoubleExponential(n = 48)

Mixed double-exponential (Takahasi–Mori / Mori–Sugihara) quadrature with `n` points for positive
continuous distributions: `Gamma`, `Exponential`, `Chisq`, `Erlang`, `InverseGamma` and `Weibull`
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
of the standard deviation `σ` needs more points: for `logistic(10 (x - c) / σ)` with `c` near the
mean, `DoubleExponential(48)` is off by up to `4e-3`, `UnconstrainedLegendre()` by up to `2e-4`
and `DoubleExponential(144)` by up to `4e-7`. Jumps and kinks converge slowly under all of them.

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
- Trefethen, L. N. & Weideman, J. A. C. (2014). *The Exponentially Convergent Trapezoidal Rule*.
  SIAM Review, 56(3), 385–458. doi:10.1137/130932132

```jldoctest
julia> isapprox(BayesBase.expectation(EA.DoubleExponential(), log, Gamma(1.0, 2.0)), -Base.MathConstants.eulergamma + log(2.0); rtol = 1e-12)
true
```
"""
struct DoubleExponential
    n::Int

    function DoubleExponential(n::Integer = 48)
        checkpoints(n)
        n >= 2 || throw(ArgumentError("DoubleExponential needs at least 2 points, got $n"))
        return new(Int(n))
    end
end

Base.length(rule::DoubleExponential) = rule.n
Base.show(io::IO, rule::DoubleExponential) = print(io, "DoubleExponential(", rule.n, ")")
Base.:(==)(a::DoubleExponential, b::DoubleExponential) = a.n == b.n
Base.hash(rule::DoubleExponential, h::UInt) = hash(rule.n, hash(:DoubleExponential, h))

const PositiveDEFamily = Union{Gamma, Exponential, Chisq, Erlang, InverseGamma, Weibull}

BayesBase.supports_expectation(::DoubleExponential, ::Type, ::Type{<:PositiveDEFamily}) = true

function BayesBase.prepare_expectation(rule::DoubleExponential, q::Gamma)
    a, θ = params(q)
    return gamma_de_points(rule.n, shapevalue(a), θ)
end
function BayesBase.expectation(rule::DoubleExponential, f::F, q::Gamma) where {F}
    a, θ = params(q)
    return gamma_de_expectation(rule.n, f, shapevalue(a), θ)
end

BayesBase.prepare_expectation(rule::DoubleExponential, q::Exponential) = gamma_de_points(rule.n, 1.0, scale(q))
BayesBase.expectation(rule::DoubleExponential, f::F, q::Exponential) where {F} = gamma_de_expectation(rule.n, f, 1.0, scale(q))

BayesBase.prepare_expectation(rule::DoubleExponential, q::Chisq) = gamma_de_points(rule.n, shapevalue(q.ν / 2), 2.0)
BayesBase.expectation(rule::DoubleExponential, f::F, q::Chisq) where {F} = gamma_de_expectation(rule.n, f, shapevalue(q.ν / 2), 2.0)

BayesBase.prepare_expectation(rule::DoubleExponential, q::Erlang) = gamma_de_points(rule.n, Float64(shape(q)), scale(q))
BayesBase.expectation(rule::DoubleExponential, f::F, q::Erlang) where {F} = gamma_de_expectation(rule.n, f, Float64(shape(q)), scale(q))

# `InverseGamma(α, θ)` is `θ / Y`, so `log(x / θ) = -(log(α) + vs)`, decreasing in `vs`
function BayesBase.prepare_expectation(rule::DoubleExponential, q::InverseGamma)
    α, θ = shapevalue(shape(q)), scale(q)
    check_shape_scale(:InverseGamma, α, θ)
    return de_points(rule.n, α, θ, invgamma_logx(α), true)
end
function BayesBase.expectation(rule::DoubleExponential, f::F, q::InverseGamma) where {F}
    α, θ = shapevalue(shape(q)), scale(q)
    check_shape_scale(:InverseGamma, α, θ)
    return de_expectation(rule.n, f, α, θ, invgamma_logx(α), true)
end
invgamma_logx(α::Float64) = (logα = log(α); vs -> -(logα + vs))

# `Weibull(k, θ)` is `θ Y^(1/k)` with `Y ~ Exponential(1)`, so `log(x / θ) = vs / k`
function BayesBase.prepare_expectation(rule::DoubleExponential, q::Weibull)
    k, θ = shapevalue(shape(q)), scale(q)
    check_shape_scale(:Weibull, k, θ)
    return de_points(rule.n, 1.0, θ, Base.Fix2(*, inv(k)), false)
end
function BayesBase.expectation(rule::DoubleExponential, f::F, q::Weibull) where {F}
    k, θ = shapevalue(shape(q)), scale(q)
    check_shape_scale(:Weibull, k, θ)
    return de_expectation(rule.n, f, 1.0, θ, Base.Fix2(*, inv(k)), false)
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
        u_hi = (lo_r < unew < hi_r) ? unew : 0.5 * (lo_r + hi_r)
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
        u_lo = (lo_l < unew < hi_l) ? unew : 0.5 * (lo_l + hi_l)
    end

    return u_lo, u_hi, g0
end

# `Exponential` and `Weibull` distributions use the bounds of a unit shape, which are computed once
const UNIT_SHAPE_DE_BOUNDS = solve_gamma_de_bounds(1.0)
gamma_de_bounds(a::Float64) = a == 1.0 ? UNIT_SHAPE_DE_BOUNDS : solve_gamma_de_bounds(a)

# The standard coordinate `vs = log(y / a)` of `Y ~ Gamma(a, 1)` at the `k`-th node, and its weight
# before normalisation. The nodes run up `u`, or down it when `descending`.
@inline function de_node(k::Int, a::Float64, inva::Float64, u_lo::Float64, u_hi::Float64, h::Float64, g0::Float64, descending::Bool)
    u = descending ? u_hi - (k - 1) * h : u_lo + (k - 1) * h
    vs, g = gamma_de_logweight(u, a, inva)
    return vs, exp(g - g0)
end

# The rule for `x = θ exp(logx(vs))`, a monotone function of `Y ~ Gamma(a, 1)`. When `logx` is
# decreasing, `descending` reverses the nodes, so that the points are ascending in `x` either way.
function de_points(n::Int, a::Float64, θ, logx::M, descending::Bool) where {M}
    u_lo, u_hi, g0 = gamma_de_bounds(a)
    h = (u_hi - u_lo) / (n - 1)
    inva = inv(a)
    points = Vector{typeof(θ * 1.0)}(undef, n)
    weights = Vector{Float64}(undef, n)
    wsum = 0.0
    @inbounds for k in 1:n
        vs, wk = de_node(k, a, inva, u_lo, u_hi, h, g0, descending)
        wsum += wk
        points[k] = positive_point(θ, logx(vs))
        weights[k] = wk
    end
    invsum = inv(wsum)
    @inbounds for k in 1:n
        weights[k] *= invsum
    end
    return ExpectationPointSet(points, weights)
end

# The expectation over `de_points`, summed in the same order, without allocating
function de_expectation(n::Int, f::F, a::Float64, θ, logx::M, descending::Bool) where {F, M}
    u_lo, u_hi, g0 = gamma_de_bounds(a)
    h = (u_hi - u_lo) / (n - 1)
    inva = inv(a)
    wsum = 0.0
    for k in 1:n
        wsum += de_node(k, a, inva, u_lo, u_hi, h, g0, descending)[2]
    end
    invsum = inv(wsum)
    # The first term sets the type of the sum, so that dual numbers and vectors pass through
    vs, wk = de_node(1, a, inva, u_lo, u_hi, h, g0, descending)
    result = (wk * invsum) * f(positive_point(θ, logx(vs)))
    for k in 2:n
        vs, wk = de_node(k, a, inva, u_lo, u_hi, h, g0, descending)
        result += (wk * invsum) * f(positive_point(θ, logx(vs)))
    end
    return result
end

# `Gamma(a, θ)` is `θ Y`, so `log(x / θ) = log(a) + vs`
function gamma_de_points(n::Int, a::Float64, θ)
    check_shape_scale(:Gamma, a, θ)
    return de_points(n, a, θ, Base.Fix1(+, log(a)), false)
end
function gamma_de_expectation(n::Int, f::F, a::Float64, θ) where {F}
    check_shape_scale(:Gamma, a, θ)
    return de_expectation(n, f, a, θ, Base.Fix1(+, log(a)), false)
end
