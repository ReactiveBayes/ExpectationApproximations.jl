@testitem "DoubleExponential: E[log x] and moments across positive families" tags = [:backends] setup = [EAHelpers] begin
    using Distributions, SpecialFunctions
    rule = EA.DoubleExponential()
    @test length(rule) == 48
    @test rule == EA.DoubleExponential(48)
    @test hash(rule) == hash(EA.DoubleExponential(48))
    @test hash(rule) != hash(EA.DoubleExponential(32))
    @test sprint(show, rule) == "DoubleExponential(48)"
    @test_throws ArgumentError EA.DoubleExponential(0)
    @test_throws ArgumentError EA.DoubleExponential(1)
    @test EA.lambert_w0(0.0) == 0.0
    @test_throws ArgumentError EA.gamma_de_points(48, 0.0, 1.0)
    @test_throws ArgumentError EA.gamma_de_expectation(48, log, 1.0, 0.0)

    for a in (0.05, 0.1, 0.3, 1.0, 2.0, 5.0, 10.0, 1.0e4, 1.0e8), θ in (1.0e-3, 2.0, 1.0e3)
        @test P.expectation(rule, log, Gamma(a, θ)) ≈ digamma(a) + log(θ) atol = 1.0e-10 rtol = 1.0e-12
    end
    for a in (0.05, 0.3, 1.0, 10.0, 1.0e4), k in 1:3
        @test P.expectation(rule, x -> x^k, Gamma(a, 2.0)) ≈ 2.0^k * prod(a + i for i in 0:(k - 1)) rtol = 1.0e-10
    end
    @test P.expectation(rule, log, Exponential(3.0)) ≈ digamma(1.0) + log(3.0) atol = 1.0e-12
    @test P.expectation(rule, log, Chisq(3.0)) ≈ digamma(1.5) + log(2.0) atol = 1.0e-12
    @test P.expectation(rule, log, Erlang(3, 2.0)) ≈ digamma(3.0) + log(2.0) atol = 1.0e-12
    @test P.expectation(rule, log, InverseGamma(2.5, 1.5)) ≈ log(1.5) - digamma(2.5) atol = 1.0e-12
    @test P.expectation(rule, identity, InverseGamma(3.5, 1.5)) ≈ mean(InverseGamma(3.5, 1.5)) rtol = 1.0e-12
    @test P.expectation(rule, identity, Weibull(0.7, 2.0)) ≈ mean(Weibull(0.7, 2.0)) rtol = 1.0e-12
    @test P.expectation(rule, log, Weibull(0.7, 2.0)) ≈ log(2.0) - Base.MathConstants.eulergamma / 0.7 atol = 1.0e-12
    @test_throws "Weibull parameters" P.expectation(rule, log, Weibull(0.0, 2.0; check_args = false))
    @test_throws "InverseGamma parameters" P.prepare_expectation(rule, InverseGamma(2.0, 0.0; check_args = false))

    # Small shapes put the heavy tail of an InverseGamma beyond floatmax(), and that of a Weibull
    # beyond both ends: the points stay finite and positive
    for q in (InverseGamma(0.01, 0.001), InverseGamma(0.05, 2.0), Weibull(0.01, 1.0e3))
        @test all(x -> floatmin() <= x <= floatmax(), P.prepare_expectation(rule, q).points)
    end
    @test P.expectation(rule, log, InverseGamma(0.05, 2.0)) ≈ log(2.0) - digamma(0.05) rtol = 1.0e-10

    # Average energy of a Poisson observation under Gamma(0.3, 2)
    y, a, θ = 7, 0.3, 2.0
    exact = -(y * (digamma(a) + log(θ)) - a * θ - loggamma(y + 1.0))
    @test -P.expectation(rule, λ -> logpdf(Poisson(λ), y), Gamma(a, θ)) ≈ exact rtol = 1.0e-12

    # Tiny shapes where part of the mass lies below floatmin()
    prepared = P.prepare_expectation(rule, Gamma(0.01, 1.0))
    @test all(x -> floatmin() <= x < Inf, prepared.points)
    @test issorted(prepared.points)
    @test sum(prepared.weights) ≈ 1
    @test P.expectation(prepared, identity) ≈ 0.01 rtol = 1.0e-12
    @test P.expectation(prepared, log) ≈ digamma(0.01) atol = 0.1

    for Q in (Gamma{Float64}, Exponential{Float64}, Chisq{Float64}, Erlang{Float64}, InverseGamma{Float64}, Weibull{Float64})
        @test P.supports_expectation(rule, Any, Q) === true
    end
    for Q in (Beta{Float64}, Normal{Float64}, Poisson{Float64})
        @test P.supports_expectation(rule, Any, Q) === false
    end
end

@testitem "DoubleExponential: duals, direct zero-alloc parity, and conformance" tags = [:backends, :alloc, :conformance] setup = [EAHelpers] begin
    using Distributions, ForwardDiff, SpecialFunctions
    rule = EA.DoubleExponential()

    # Duals pass through scale and integrand, while shape derivatives throw
    @test ForwardDiff.derivative(θ -> P.expectation(rule, log, Gamma(2.0, θ)), 2.0) ≈ 0.5 rtol = 1.0e-12
    @test ForwardDiff.derivative(θ -> P.expectation(P.prepare_expectation(rule, Gamma(2.0, θ)), log), 2.0) ≈ 0.5 rtol = 1.0e-12
    @test ForwardDiff.derivative(θ -> P.expectation(rule, identity, InverseGamma(3.0, θ)), 1.5) ≈ 0.5 rtol = 1.0e-12
    @test ForwardDiff.derivative(θ -> P.expectation(rule, identity, Weibull(2.0, θ)), 1.5) ≈ mean(Weibull(2.0, 1.0)) rtol = 1.0e-12
    @test_throws ArgumentError ForwardDiff.derivative(a -> P.expectation(rule, log, Gamma(a, 1.0)), 2.0)

    # Zero-allocation direct expectation matches prepared point set bit-for-bit across all families
    for q in (Gamma(0.3, 2.0), Gamma(25.0, 4.0e-6), Exponential(2.5), Chisq(5.0), Erlang(3, 1.5), InverseGamma(3.0, 2.0), Weibull(1.5, 2.0))
        prepared = P.prepare_expectation(rule, q)
        @test issorted(prepared.points)
        @test sum(prepared.weights) ≈ 1
        @test P.expectation(rule, log, q) == P.expectation(prepared, log)
        @test allocations(P.expectation, rule, log, q) == 0
    end

    # Full conformance suite on Gamma / Exponential boundary cases + moments + products
    gamma_cases = filter(c -> c.q isa Union{Gamma, Exponential}, EA.Testing.boundary_cases())
    EA.Testing.test_backend(
        rule, [
            gamma_cases;
            EA.Testing.Case(Gamma(2.0, 3.0), abs2, 2 * 3 * 9.0);
            EA.Testing.Case(InverseGamma(3.5, 1.5), identity, mean(InverseGamma(3.5, 1.5)));
            EA.Testing.Case(Weibull(1.5, 2.0), identity, mean(Weibull(1.5, 2.0)))
        ]
    )
end
