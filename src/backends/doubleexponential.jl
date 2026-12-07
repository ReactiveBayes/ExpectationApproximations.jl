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
`[u_lo, u_hi]` therefore converges super-exponentially, reaching about `1e-15` accuracy with `n = 48`
points across shapes `a ∈ [0.05, 10⁸]`, with roughly 3–4× fewer integrand evaluations than
[`UnconstrainedLegendre`](@ref) in 1D (and 8–15× fewer in 2D product expectations) and zero
allocations in direct [`BayesBase.expectation`](@extref).

`InverseGamma(α, θ)` is integrated as `θ / Y` with `Y ~ Gamma(α, 1)`, and `Weibull(k, θ)` as
`θ Y^(1/k)` with `Y ~ Exponential(1)`.

As in [`UnconstrainedLegendre`](@ref), a point whose `x` would round onto the boundary of `Float64`
(`x < floatmin()` or `x > floatmax()`) is clamped to the nearest representable value and keeps its
weight. Dual numbers pass through the scale `θ` and through the integrand, while shape parameters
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

function BayesBase.prepare_expectation(rule::DoubleExponential, q::InverseGamma)
    α, θ = params(q)
    return invgamma_de_points(rule.n, shapevalue(α), θ)
end
function BayesBase.expectation(rule::DoubleExponential, f::F, q::InverseGamma) where {F}
    α, θ = params(q)
    return invgamma_de_expectation(rule.n, f, shapevalue(α), θ)
end

function BayesBase.prepare_expectation(rule::DoubleExponential, q::Weibull)
    k, θ = params(q)
    return weibull_de_points(rule.n, shapevalue(k), θ)
end
function BayesBase.expectation(rule::DoubleExponential, f::F, q::Weibull) where {F}
    k, θ = params(q)
    return weibull_de_expectation(rule.n, f, shapevalue(k), θ)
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

@inline function check_gamma_params(a::Float64, θ)
    θv = Float64(ForwardDiff.value(θ))
    (isfinite(a) && a > 0 && isfinite(θv) && θv > 0) ||
        throw(ArgumentError("the Gamma parameters must be finite and positive, got shape = $a, scale = $θv"))
    return θv
end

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
@inline function gamma_de_bounds(a::Float64, D::Float64 = DE_TAIL_DROP)
    inva = inv(a)
    u0 = lambert_w0(inva)
    g0 = log1p(u0)
    target = g0 - D
    s = sqrt(2.0 * D * inva)

    # Right root (u > u₀): g is strictly decreasing on (u₀, ∞)
    lo_r = u0
    hi_r = u0 + max(1.0e-12, min(s, log1p(D * inva + s) + 0.5))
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

@inline function gamma_de_weight_sum(n::Int, u_lo::Float64, h::Float64, a::Float64, inva::Float64, g0::Float64)
    wsum = 0.0
    for k in 1:n
        u = u_lo + (k - 1) * h
        _, gk = gamma_de_logweight(u, a, inva)
        wsum += exp(gk - g0)
    end
    return wsum
end

function gamma_de_points(n::Int, a::Float64, θ)
    θv = check_gamma_params(a, θ)
    u_lo, u_hi, g0 = gamma_de_bounds(a)
    h = (u_hi - u_lo) / (n - 1)
    inva = inv(a)
    loga = log(a)
    logθ = log(θv)
    lower, upper = log(floatmin(Float64)) - logθ, log(floatmax(Float64)) - logθ
    T = typeof(θ * 1.0)
    points = Vector{T}(undef, n)
    weights = Vector{Float64}(undef, n)
    wsum = 0.0
    @inbounds for k in 1:n
        u = u_lo + (k - 1) * h
        vs, gk = gamma_de_logweight(u, a, inva)
        wk = exp(gk - g0)
        wsum += wk
        points[k] = θ * exp(clamp(loga + vs, lower, upper))
        weights[k] = wk
    end
    invsum = inv(wsum)
    @inbounds for k in 1:n
        weights[k] *= invsum
    end
    return ExpectationPointSet(points, weights)
end

function gamma_de_expectation(n::Int, f::F, a::Float64, θ) where {F}
    θv = check_gamma_params(a, θ)
    u_lo, u_hi, g0 = gamma_de_bounds(a)
    h = (u_hi - u_lo) / (n - 1)
    inva = inv(a)
    loga = log(a)
    logθ = log(θv)
    lower, upper = log(floatmin(Float64)) - logθ, log(floatmax(Float64)) - logθ
    invsum = inv(gamma_de_weight_sum(n, u_lo, h, a, inva, g0))
    vs1, g1 = gamma_de_logweight(u_lo, a, inva)
    result = (exp(g1 - g0) * invsum) * f(θ * exp(clamp(loga + vs1, lower, upper)))
    for k in 2:n
        u = u_lo + (k - 1) * h
        vs, gk = gamma_de_logweight(u, a, inva)
        wk = exp(gk - g0) * invsum
        result += wk * f(θ * exp(clamp(loga + vs, lower, upper)))
    end
    return result
end

function invgamma_de_points(n::Int, α::Float64, θ)
    θv = check_gamma_params(α, θ)
    u_lo, u_hi, g0 = gamma_de_bounds(α)
    h = (u_hi - u_lo) / (n - 1)
    inva = inv(α)
    logα = log(α)
    logθ = log(θv)
    lower, upper = log(floatmin(Float64)) - logθ, log(floatmax(Float64)) - logθ
    T = typeof(θ * 1.0)
    points = Vector{T}(undef, n)
    weights = Vector{Float64}(undef, n)
    wsum = 0.0
    # Traverse u downwards so x = θ exp(-v) is ascending
    @inbounds for k in 1:n
        u = u_hi - (k - 1) * h
        vs, gk = gamma_de_logweight(u, α, inva)
        wk = exp(gk - g0)
        wsum += wk
        points[k] = θ * exp(clamp(-(logα + vs), lower, upper))
        weights[k] = wk
    end
    invsum = inv(wsum)
    @inbounds for k in 1:n
        weights[k] *= invsum
    end
    return ExpectationPointSet(points, weights)
end

function invgamma_de_expectation(n::Int, f::F, α::Float64, θ) where {F}
    θv = check_gamma_params(α, θ)
    u_lo, u_hi, g0 = gamma_de_bounds(α)
    h = (u_hi - u_lo) / (n - 1)
    inva = inv(α)
    logα = log(α)
    logθ = log(θv)
    lower, upper = log(floatmin(Float64)) - logθ, log(floatmax(Float64)) - logθ
    wsum = 0.0
    for k in 1:n
        u = u_hi - (k - 1) * h
        _, gk = gamma_de_logweight(u, α, inva)
        wsum += exp(gk - g0)
    end
    invsum = inv(wsum)
    vs1, g1 = gamma_de_logweight(u_hi, α, inva)
    result = (exp(g1 - g0) * invsum) * f(θ * exp(clamp(-(logα + vs1), lower, upper)))
    for k in 2:n
        u = u_hi - (k - 1) * h
        vs, gk = gamma_de_logweight(u, α, inva)
        wk = exp(gk - g0) * invsum
        result += wk * f(θ * exp(clamp(-(logα + vs), lower, upper)))
    end
    return result
end

function weibull_de_points(n::Int, shape_k::Float64, θ)
    θv = check_gamma_params(shape_k, θ)
    u_lo, u_hi, g0 = gamma_de_bounds(1.0)
    h = (u_hi - u_lo) / (n - 1)
    invk = inv(shape_k)
    logθ = log(θv)
    lower, upper = log(floatmin(Float64)) - logθ, log(floatmax(Float64)) - logθ
    T = typeof(θ * 1.0)
    points = Vector{T}(undef, n)
    weights = Vector{Float64}(undef, n)
    wsum = 0.0
    @inbounds for k in 1:n
        u = u_lo + (k - 1) * h
        vs, gk = gamma_de_logweight(u, 1.0, 1.0)
        wk = exp(gk - g0)
        wsum += wk
        points[k] = θ * exp(clamp(vs * invk, lower, upper))
        weights[k] = wk
    end
    invsum = inv(wsum)
    @inbounds for k in 1:n
        weights[k] *= invsum
    end
    return ExpectationPointSet(points, weights)
end

function weibull_de_expectation(n::Int, f::F, shape_k::Float64, θ) where {F}
    θv = check_gamma_params(shape_k, θ)
    u_lo, u_hi, g0 = gamma_de_bounds(1.0)
    h = (u_hi - u_lo) / (n - 1)
    invk = inv(shape_k)
    logθ = log(θv)
    lower, upper = log(floatmin(Float64)) - logθ, log(floatmax(Float64)) - logθ
    invsum = inv(gamma_de_weight_sum(n, u_lo, h, 1.0, 1.0, g0))
    vs1, g1 = gamma_de_logweight(u_lo, 1.0, 1.0)
    result = (exp(g1 - g0) * invsum) * f(θ * exp(clamp(vs1 * invk, lower, upper)))
    for k in 2:n
        u = u_lo + (k - 1) * h
        vs, gk = gamma_de_logweight(u, 1.0, 1.0)
        wk = exp(gk - g0) * invsum
        result += wk * f(θ * exp(clamp(vs * invk, lower, upper)))
    end
    return result
end
