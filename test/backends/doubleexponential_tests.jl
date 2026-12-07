@testitem "DoubleExponential: E[log x] and moments across positive families" tags = [:backends] setup = [EAHelpers] begin
    using Distributions, SpecialFunctions
    rule = EA.DoubleExponential()
    @test length(rule) == 48
    @test rule == EA.DoubleExponential(48)
    @test hash(rule) == hash(EA.DoubleExponential(48))
    @test hash(rule) != hash(EA.DoubleExponential(32))
    @test sprint(show, rule) == "DoubleExponential(48)"
    @test rule == EA.DoubleExponential(48; rtol = 1.0e-6, refinements = 2)
    @test rule != EA.DoubleExponential(48; refinements = 0)
    @test rule != EA.DoubleExponential(48; rtol = 1.0e-8)
    @test hash(rule) != hash(EA.DoubleExponential(48; refinements = 0))
    @test sprint(show, EA.DoubleExponential(32; rtol = 1.0e-8, refinements = 3)) == "DoubleExponential(32; rtol = 1.0e-8, refinements = 3)"
    @test_throws ArgumentError EA.DoubleExponential(0)
    @test_throws ArgumentError EA.DoubleExponential(1)
    @test_throws ArgumentError EA.DoubleExponential(48; rtol = -1.0)
    @test_throws ArgumentError EA.DoubleExponential(48; refinements = -1)
    @test_throws ArgumentError EA.DoubleExponential(48; refinements = 17)
    @test_throws ArgumentError EA.DoubleExponential(48; rtol = NaN)
    @test EA.DoubleExponential(48; rtol = -0.0) == EA.DoubleExponential(48; rtol = 0.0)
    @test hash(EA.DoubleExponential(48; rtol = -0.0)) == hash(EA.DoubleExponential(48; rtol = 0.0))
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
        @test P.expectation(EA.DoubleExponential(48; refinements = 0), log, q) == P.expectation(prepared, log)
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

@testitem "DoubleExponential: the step is halved where the integrand needs it" tags = [:backends, :alloc] setup = [EAHelpers] begin
    using Distributions, ForwardDiff, StaticArrays, SpecialFunctions
    rule = EA.DoubleExponential()
    fixed = EA.DoubleExponential(48; refinements = 0)
    reference = EA.DoubleExponential(20001; refinements = 0)
    counted(f, count) = x -> (count[] += 1; f(x))
    evaluations(rule, f, q) = (count = Ref(0); P.expectation(rule, counted(f, count), q); count[])

    for q in (Gamma(0.3, 2.0), Gamma(5.0, 1.0), Gamma(100.0, 4.0e-6), InverseGamma(3.0, 2.0), Weibull(1.5, 2.0))
        m, s = mean(q), std(q)
        sharp = x -> -log1p(exp(-30 * (x - m - 0.37s) / s))
        mild = x -> -log1p(exp(-3 * (x - m) / s))
        kink = x -> -abs(x - m - 0.37s) / s

        # An integrand that 48 points resolve takes them only, and gets what the point set gives
        prepared = P.prepare_expectation(rule, q)
        for f in (log, identity, x -> logpdf(Poisson(x), 7))
            @test evaluations(rule, f, q) == 48
            @test P.expectation(rule, f, q) == P.expectation(prepared, f)
        end

        # A sharp one takes 95 or 189, and is far closer than the 48 points are
        for (f, gain) in ((sharp, 100), (mild, 100), (kink, 3))
            exact = P.expectation(reference, f, q)
            refined = abs(P.expectation(rule, f, q) - exact)
            @test evaluations(rule, f, q) in (95, 189)
            @test refined * gain < abs(P.expectation(fixed, f, q) - exact)
            @test evaluations(fixed, f, q) == 48
            @test allocations(P.expectation, rule, f, q) == 0
        end
        @test evaluations(rule, sharp, q) == 189
        @test P.expectation(rule, sharp, q) ≈ P.expectation(reference, sharp, q) rtol = 1.0e-4
        @test P.expectation(rule, mild, q) ≈ P.expectation(reference, mild, q) rtol = 1.0e-9

        # More refinements and a tighter tolerance take more points, a looser one fewer
        @test evaluations(EA.DoubleExponential(48; refinements = 3), sharp, q) == 377
        @test evaluations(EA.DoubleExponential(48; refinements = 1), sharp, q) == 95
        @test evaluations(EA.DoubleExponential(48; rtol = 0.0), log, q) in (95, 189)
        @test evaluations(EA.DoubleExponential(48; rtol = 1.0), sharp, q) == 48
        @test evaluations(EA.DoubleExponential(9; refinements = 1), sharp, q) == 17
        @test P.expectation(EA.DoubleExponential(48; refinements = 3), sharp, q) ≈ P.expectation(reference, sharp, q) rtol = 1.0e-6

        # A rule of more than 64 points computes its nodes as it goes, to the same effect
        large = EA.DoubleExponential(96)
        @test evaluations(large, log, q) == 96
        @test P.expectation(large, log, q) == P.expectation(P.prepare_expectation(large, q), log)
        @test evaluations(large, sharp, q) in (191, 381)
        @test P.expectation(large, sharp, q) ≈ P.expectation(reference, sharp, q) rtol = 1.0e-4
        @test allocations(P.expectation, large, sharp, q) == 0
    end

    let q = Gamma(5.0, 1.0)
        # Each entry of an array is judged on its own scale: a small entry is refined beside a large one
        m, s = mean(q), std(q)
        sharp = x -> -log1p(exp(-30 * (x - m - 0.37s) / s))
        static = x -> SVector(1.0e8, 1.0e-8 * sharp(x), log(x), x - m)
        @test evaluations(rule, static, q) == 189
        @test P.expectation(rule, static, q)[2] ≈ 1.0e-8 * P.expectation(rule, sharp, q) rtol = 1.0e-12
        @test P.expectation(rule, static, q)[3] ≈ digamma(5.0) rtol = 1.0e-12
        @test abs(P.expectation(rule, static, q)[4]) < 1.0e-12
        @test allocations(P.expectation, rule, static, q) == 0
        @test evaluations(rule, x -> SVector(1.0, log(x), x - m), q) == 48
        @test evaluations(rule, x -> [1.0, sharp(x)], q) == 189
        @test P.expectation(rule, x -> [1.0, sharp(x)], q) ≈ [1.0, P.expectation(rule, sharp, q)]
        @test P.expectation(rule, x -> 0.0, q) == 0.0
        @test evaluations(rule, x -> 0.0, q) == 48

        # Convergence is judged on the value of a dual number, and the derivative comes with it
        scale_derivative = ForwardDiff.derivative(θ -> P.expectation(rule, sharp, Gamma(5.0, θ)), 1.0)
        @test scale_derivative ≈ ForwardDiff.derivative(θ -> P.expectation(reference, sharp, Gamma(5.0, θ)), 1.0) rtol = 1.0e-3
        @test ForwardDiff.derivative(c -> P.expectation(rule, x -> c * sharp(x), q), 2.0) ≈ P.expectation(rule, sharp, q)

        # A value without a size, such as a complex number, is summed over the 48 points
        @test evaluations(rule, x -> complex(sharp(x)), q) == 48
        @test P.expectation(rule, x -> complex(sharp(x)), q) ≈ P.expectation(fixed, sharp, q)

        # A value that is not finite at some node stays so however fine the step, and is not
        # refined; beside it, a finite entry of an array is still judged on its own
        @test isnan(P.expectation(rule, x -> x < 1 ? NaN : log(x), q))
        @test evaluations(rule, x -> x < 1 ? NaN : log(x), q) == 48
        @test P.expectation(rule, x -> x < 1 ? -Inf : log(x), q) == -Inf
        @test evaluations(rule, x -> x < 1 ? -Inf : log(x), q) == 48
        @test evaluations(rule, x -> SVector(x < 1 ? NaN : 1.0, sharp(x)), q) == 189
        @test P.expectation(rule, x -> SVector(x < 1 ? NaN : 1.0, sharp(x)), q)[2] ≈ P.expectation(rule, sharp, q) rtol = 1.0e-14
        @test allocations(P.expectation, rule, x -> SVector(x < 1 ? NaN : 1.0, sharp(x)), q) == 0
    end
end
