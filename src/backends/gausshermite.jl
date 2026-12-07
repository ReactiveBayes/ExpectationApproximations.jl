"""
    GaussHermite(n; maxpoints = 10_000)

Gauss–Hermite quadrature with `n` points per dimension, for Gaussian distributions: a `Normal`,
a tensor grid of `nᵈ` points for a `d`-dimensional `MvNormal`, and a `LogNormal` or
`LogitNormal` through its Gaussian in unconstrained coordinates. The result is exact for
polynomials up to degree `2n - 1` of the Gaussian variable; since integrands are not
polynomials in general, the backend is not labelled `ExpectationExact`.

A tensor grid grows exponentially with the dimension, so it has at most `maxpoints` points. Where
`nᵈ` is larger, the grid has `k` points per dimension, the largest `k` with `kᵈ ≤ maxpoints`, and
where that `k` is below 3, the rule is the `2d` points of [`SphericalRadialCubature`](@ref). With
the default, a grid of 16 points per dimension is kept up to `d = 3`, and the spherical-radial
rule takes over from `d = 9`.

The points are typed from the distribution's parameters, so dual numbers pass through the
parameters as well as the integrand. The points of a Gaussian whose mean is a static vector are
static vectors.
"""
struct GaussHermite
    nodes::Vector{Float64}   # of the standard normal
    weights::Vector{Float64} # summing to one
    maxpoints::Int

    function GaussHermite(n::Integer; maxpoints::Integer = 10_000)
        maxpoints >= 1 || throw(ArgumentError("a grid needs at least one point, got maxpoints = $maxpoints"))
        ξ, w = gausshermite(n)
        return new(sqrt(2) .* ξ, w ./ sqrt(π), maxpoints)
    end
end

Base.length(rule::GaussHermite) = length(rule.nodes)
function Base.show(io::IO, rule::GaussHermite)
    print(io, "GaussHermite(", length(rule))
    rule.maxpoints == 10_000 || print(io, "; maxpoints = ", rule.maxpoints)
    return print(io, ")")
end
# Two rules of the same size are the same rule, so registering one again changes nothing
Base.:(==)(a::GaussHermite, b::GaussHermite) = a.nodes == b.nodes && a.weights == b.weights && a.maxpoints == b.maxpoints
Base.hash(rule::GaussHermite, h::UInt) = hash(rule.nodes, hash(rule.maxpoints, hash(:GaussHermite, h)))

BayesBase.supports_expectation(::GaussHermite, ::Type, ::Type{<:Union{Normal, AbstractMvNormal, LogNormal, LogitNormal}}) = true

BayesBase.prepare_expectation(rule::GaussHermite, q::Normal) = scalar_points(rule, mean(q), std(q))
BayesBase.prepare_expectation(rule::GaussHermite, q::AbstractMvNormal) = tensor_points(rule, mean(q), cov(q))

BayesBase.expectation(rule::GaussHermite, f::F, q::Normal) where {F} = scalar_expectation(rule, f, mean(q), std(q))

function BayesBase.prepare_expectation(rule::GaussHermite, q::LogNormal)
    μ, σ = params(q)
    return ExpectationPointSet(exp.(μ .+ σ .* rule.nodes), rule.weights)
end

function BayesBase.expectation(rule::GaussHermite, f::F, q::LogNormal) where {F}
    μ, σ = params(q)
    return scalar_expectation(rule, u -> f(exp(u)), μ, σ)
end

function BayesBase.prepare_expectation(rule::GaussHermite, q::LogitNormal)
    μ, σ = params(q)
    return ExpectationPointSet(logistic.(μ .+ σ .* rule.nodes), rule.weights)
end

function BayesBase.expectation(rule::GaussHermite, f::F, q::LogitNormal) where {F}
    μ, σ = params(q)
    return scalar_expectation(rule, u -> f(logistic(u)), μ, σ)
end

# The rule for a Gaussian with mean `m` and standard deviation `s`, or covariance `Σ`; the
# ExponentialFamily extension uses them for its Gaussian types too
scalar_points(rule::GaussHermite, m, s) = ExpectationPointSet(m .+ s .* rule.nodes, rule.weights)

function scalar_expectation(rule::GaussHermite, f::F, m, s) where {F}
    nodes, weights = rule.nodes, rule.weights
    result = @inbounds weights[1] * f(m + s * nodes[1])
    @inbounds for i in 2:length(weights)
        result += weights[i] * f(m + s * nodes[i])
    end
    return result
end

# Score-function gradient `∇_{(μ, σ)} E_q[f]` for `Normal` and `LogNormal` using the standard
# Gauss–Hermite nodes directly (avoiding `(x - μ) / σ` roundoff and point-set allocation) with
# the zero-expectation control variate `f(μ)` (or `f(exp(μ))`).
function BayesBase.expectation(rule::GaussHermite, product::ExpectationScoreProduct{F, <:Normal}, q::Normal) where {F}
    μ, σ = params(q)
    params(product.q) == (μ, σ) || return scalar_expectation(rule, product, μ, σ)
    return scalar_expectation_gradient(rule, product.f, μ, σ)
end

function BayesBase.expectation(rule::GaussHermite, product::ExpectationScoreProduct{F, <:LogNormal}, q::LogNormal) where {F}
    μ, σ = params(q)
    params(product.q) == (μ, σ) || return scalar_expectation(rule, u -> product(exp(u)), μ, σ)
    return scalar_expectation_gradient(rule, u -> product.f(exp(u)), μ, σ)
end

function scalar_expectation_gradient(rule::GaussHermite, f::F, μ, σ) where {F}
    nodes, weights = rule.nodes, rule.weights
    f0_raw = f(μ + σ * 0.0)
    f0 = isfinite(f0_raw) ? f0_raw : zero(f0_raw)
    @inbounds begin
        z1 = nodes[1]
        wdf1 = weights[1] * (f(μ + σ * z1) - f0)
        s_μ = wdf1 * z1
        s_σ = wdf1 * (z1 * z1 - 1.0)
        for i in 2:length(weights)
            z = nodes[i]
            wdf = weights[i] * (f(μ + σ * z) - f0)
            s_μ += wdf * z
            s_σ += wdf * (z * z - 1.0)
        end
    end
    inv_σ = inv(σ)
    return SVector(s_μ * inv_σ, s_σ * inv_σ)
end

function tensor_points(rule::GaussHermite, m::AbstractVector, Σ::AbstractMatrix)
    d = length(m)
    if Float64(length(rule.nodes))^d > rule.maxpoints
        k = grid_size(rule.maxpoints, d)
        k < 3 && return cubature_points(m, Σ)
        return tensor_points(GaussHermite(k; maxpoints = rule.maxpoints), m, Σ)
    end
    L = cholesky(Symmetric(Σ)).L
    grid = vec(CartesianIndices(ntuple(_ -> length(rule.nodes), dimension(m))))
    points = [m + L * unit(m, rule.nodes, index) for index in grid]
    weights = [prod(i -> rule.weights[i], Tuple(index)) for index in grid]
    return ExpectationPointSet(points, weights)
end

# The largest number of points per dimension whose grid has at most `maxpoints` points
function grid_size(maxpoints, d)
    k = floor(Int, maxpoints^(1 / d))
    while Float64(k + 1)^d <= maxpoints
        k += 1
    end
    while k > 1 && Float64(k)^d > maxpoints
        k -= 1
    end
    return k
end

# A static mean has its dimension in its type, so the grid's indices and points are static too
dimension(m::StaticVector) = Val(length(m))
dimension(m::AbstractVector) = length(m)

unit(::StaticVector, nodes, index) = SVector(map(i -> nodes[i], Tuple(index)))
unit(::AbstractVector, nodes, index) = [nodes[i] for i in Tuple(index)]
