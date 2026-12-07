@testitem "GaussHermite: construction" tags = [:backends] setup = [EAHelpers] begin
    @test_throws ArgumentError EA.GaussHermite(0)
    @test length(EA.GaussHermite(7)) == 7
    @test repr(EA.GaussHermite(7)) == "GaussHermite(7)"
    @test sum(EA.GaussHermite(7).weights) ≈ 1
end

@testitem "GaussHermite: exact moments of a Normal up to degree 2n - 1" tags = [:backends] setup = [EAHelpers] begin
    using Distributions
    μ, σ = 0.5, 1.5
    q = Normal(μ, σ)
    @test P.expectation(EA.GaussHermite(3), x -> x^4, q) ≈ μ^4 + 6μ^2 * σ^2 + 3σ^4
    @test P.expectation(EA.GaussHermite(3), x -> x^5, q) ≈ μ^5 + 10μ^3 * σ^2 + 15μ * σ^4
    @test P.is_expectation_exact(EA.GaussHermite(3), sin, q) === false
    @test P.supports_expectation(EA.GaussHermite(3), Any, Normal{Float64}) === true
    @test P.supports_expectation(EA.GaussHermite(3), Any, Gamma{Float64}) === false
end

@testitem "GaussHermite: tensor grid for a multivariate Normal" tags = [:backends] setup = [EAHelpers] begin
    using Distributions
    m, Σ = [1.0, -1.0], [2.0 0.5; 0.5 1.0]
    prep = P.prepare_expectation(EA.GaussHermite(4), MvNormal(m, Σ))
    @test length(prep) == 16
    @test P.expectation(prep, x -> x * x') ≈ Σ + m * m'
    # Isserlis: E[x₁² x₂²] = (Σ₁₁ + m₁²)(Σ₂₂ + m₂²) + 2Σ₁₂² + 4Σ₁₂ m₁ m₂
    @test P.expectation(prep, x -> x[1]^2 * x[2]^2) ≈ 3 * 2 + 2 * 0.25 - 2
end

@testitem "GaussHermite: log-normal and logit-normal through their Gaussian" tags = [:backends] setup = [EAHelpers] begin
    using Distributions
    @test P.expectation(EA.GaussHermite(32), identity, LogNormal(0.3, 0.5)) ≈ exp(0.3 + 0.5^2 / 2)
    q = LogitNormal(0.4, 0.8)
    grid = range(1.0e-6, 1 - 1.0e-6; length = 400_000)
    reference = sum(x * pdf(q, x) for x in grid) * step(grid)
    @test P.expectation(EA.GaussHermite(32), identity, q) ≈ reference rtol = 1.0e-6
end

@testitem "GaussHermite: duals in the integrand and in the parameters" tags = [:backends] setup = [EAHelpers] begin
    using Distributions, ForwardDiff
    prep = P.prepare_expectation(EA.GaussHermite(8), Normal(1.0, 2.0))
    derivative(p, θ) = ForwardDiff.derivative(t -> P.expectation(p, x -> (t * x)^2), θ)
    @test derivative(prep, 0.5) ≈ 2 * 0.5 * 5.0
    @test allocations(derivative, prep, 0.5) == 0
    # the points are typed from the parameters: d/dμ E_{N(μ, 1)}[x²] = 2μ, d/dσ E_{N(0.7, σ)}[x²] = 2σ
    @test ForwardDiff.derivative(μ -> P.expectation(EA.GaussHermite(8), abs2, Normal(μ, 1.0)), 0.7) ≈ 1.4
    @test ForwardDiff.derivative(σ -> P.expectation(EA.GaussHermite(8), abs2, Normal(0.7, σ)), 1.5) ≈ 3.0
    @test ForwardDiff.derivative(μ -> P.expectation(P.prepare_expectation(EA.GaussHermite(8), Normal(μ, 1.0)), abs2), 0.7) ≈ 1.4
end

@testitem "GaussHermite: prepared and scalar direct expectations do not allocate" tags = [:backends, :alloc] setup = [EAHelpers] begin
    using Distributions
    rule = EA.GaussHermite(16)
    @test allocations(P.expectation, P.prepare_expectation(rule, Normal(0.5, 2.0)), sin) == 0
    @test allocations(P.expectation, rule, sin, Normal(0.5, 2.0)) == 0
    @test allocations(P.expectation, EA.EADefault(), sin, Normal(0.5, 2.0)) == 0
    @test allocations(P.expectation, rule, identity, LogNormal(0.3, 0.5)) == 0
    @test allocations(P.expectation, rule, identity, LogitNormal(0.4, 0.8)) == 0
    @test P.expectation(rule, sin, Normal(0.5, 2.0)) ≈ P.expectation(P.prepare_expectation(rule, Normal(0.5, 2.0)), sin) rtol = 1.0e-14
    @test P.expectation(rule, x -> [x, x^2], Normal(0.5, 2.0)) ≈ [0.5, 4.25] rtol = 1.0e-14
    @test allocations(P.expectation, P.prepare_expectation(EA.GaussHermite(5), MvNormal([1.0, 2.0], [1.0 0.0; 0.0 2.0])), sum) == 0
    @test @inferred(P.prepare_expectation(EA.GaussHermite(4), Normal(0.0, 1.0))) isa P.ExpectationPointSet
end

@testitem "GaussHermite: at most maxpoints points in many dimensions" tags = [:backends] setup = [EAHelpers] begin
    using Distributions, LinearAlgebra
    rule = EA.GaussHermite(16)
    @test rule == EA.GaussHermite(16; maxpoints = 10_000)
    @test rule != EA.GaussHermite(16; maxpoints = 100)
    @test_throws ArgumentError EA.GaussHermite(4; maxpoints = 0)
    for d in (1, 2, 3, 4, 5, 6, 8, 9, 12)
        m = [sin(i) for i in 1:d]
        Σ = Matrix(Diagonal(fill(0.5, d))) + fill(0.1, d, d)
        prepared = P.prepare_expectation(rule, MvNormal(m, Σ))
        @test length(prepared.points) <= 10_000
        @test d > 3 || length(prepared.points) == 16^d
        # every rule here is exact for quadratics
        @test P.expectation(prepared, x -> dot(x, x)) ≈ tr(Σ) + dot(m, m) rtol = 1.0e-10
    end
    # from d = 9, the spherical-radial rule
    @test length(P.prepare_expectation(rule, MvNormal(zeros(9), I(9))).points) == 18
    # a smaller cap
    @test length(P.prepare_expectation(EA.GaussHermite(16; maxpoints = 100), MvNormal(zeros(2), I(2))).points) == 100
end

@testitem "GaussHermite: expectation_gradient with control variate and direct standard nodes" tags = [:backends, :alloc] setup = [EAHelpers] begin
    using Distributions, ForwardDiff, StaticArrays
    gh = EA.GaussHermite(16)
    q = Normal(0.5, 1.5)
    # Exact ∂/∂(μ, σ) E_{N(μ, σ)}[sin(x)] = (cos(μ) e^{-σ²/2}, -σ sin(μ) e^{-σ²/2})
    exact = SVector(cos(0.5) * exp(-1.5^2 / 2), -1.5 * sin(0.5) * exp(-1.5^2 / 2))
    @test P.expectation_gradient(gh, sin, q) ≈ exact rtol = 1.0e-12
    @test P.expectation_gradient(EA.EADefault(16), sin, q) ≈ exact rtol = 1.0e-12
    @test P.expectation_gradient(gh, sin, q) isa SVector{2}

    # Control variate cancels large constant shifts (without it, 1e8 + sin(x) loses ~8 digits)
    @test P.expectation_gradient(gh, x -> 1.0e8 + sin(x), q) ≈ exact rtol = 1.0e-7
    @test P.expectation_gradient(gh, x -> 1.0e12, q) == SVector(0.0, 0.0)

    # Direct standard nodes avoid (x - μ) / σ cancellation when |μ| >> σ
    q_far = Normal(1.0e8, 1.0e-3)
    # E[x] = μ => ∂μ = 1, ∂σ = 0; E[(x - 1e8)^2] = (μ - 1e8)^2 + σ^2 => ∂μ = 0, ∂σ = 2σ
    @test P.expectation_gradient(EA.GaussHermite(3), identity, q_far) ≈ SVector(1.0, 0.0) atol = 1.0e-6 rtol = 1.0e-5
    @test P.expectation_gradient(EA.GaussHermite(3), x -> (x - 1.0e8)^2, q_far) ≈ SVector(0.0, 2.0e-3) atol = 1.0e-12 rtol = 1.0e-5

    # Singular f at μ falls back to zero control variate cleanly (even n avoids x = 0)
    @test isfinite(P.expectation_gradient(EA.GaussHermite(16), x -> log(abs(x)), Normal(0.0, 1.0))[2])

    # LogNormal: E[x] = exp(μ + σ²/2) => ∂μ = E[x], ∂σ = σ E[x]
    qln = LogNormal(0.3, 0.5)
    ex_ln = exp(0.3 + 0.5^2 / 2)
    @test P.expectation_gradient(EA.GaussHermite(32), identity, qln) ≈ SVector(ex_ln, 0.5 * ex_ln) rtol = 1.0e-12

    # Different distribution inside ExpectationScoreProduct still falls back to general score product
    p_other = P.ExpectationScoreProduct(sin, Normal(0.0, 1.0))
    @test P.expectation(gh, p_other, q) ≈ P.expectation(P.prepare_expectation(gh, q), p_other) rtol = 1.0e-14
    p_other_ln = P.ExpectationScoreProduct(identity, LogNormal(0.0, 1.0))
    @test P.expectation(gh, p_other_ln, qln) ≈ P.expectation(P.prepare_expectation(gh, qln), p_other_ln) rtol = 1.0e-14

    # Dual numbers propagate through integrand and distribution parameters
    @test ForwardDiff.derivative(a -> P.expectation_gradient(gh, x -> a * x^2, q)[2], 2.0) ≈ 2 * 1.5 rtol = 1.0e-12
    @test ForwardDiff.derivative(μ -> P.expectation_gradient(gh, x -> x^2 / 2, Normal(μ, 1.5))[1], 0.5) ≈ 1.0 rtol = 1.0e-12

    # Zero allocations for Normal, LogNormal, and EADefault
    @test allocations(P.expectation_gradient, gh, sin, q) == 0
    @test allocations(P.expectation_gradient, EA.EADefault(16), sin, q) == 0
    @test allocations(P.expectation_gradient, gh, identity, qln) == 0
end
