# Changelog

All notable changes to ExpectationApproximations.jl are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.2.0] - 2026-12-07

### Added

- The keywords `rtol` and `refinements` of `DoubleExponential(n = 48; rtol = 1e-6, refinements = 2)`
  (#68).

### Changed

- `DoubleExponential` halves its step in a direct `expectation` where the odd and the even nodes
  disagree by more than `rtol E|f|`, from 48 points to 95 and then 189. Integrands that 48 points
  resolve are evaluated 48 times and keep their values; steep sigmoids, soft steps and kinks,
  which 1.1.0 resolved less finely than `UnconstrainedLegendre`, are now resolved more finely than
  it, as are integrands concentrated far in a tail, such as `exp(-x)` under `Gamma(a, 1e6)`. A
  prepared point set holds the `n` points, and `refinements = 0` gives the rule of 1.1.0. An entry
  that is not finite at some node is not refined (#68,
  ReactiveBayes/DeltaMessagePassingRules.jl#13).
- `DoubleExponential` computes a node with three transcendental functions instead of five, keeps
  the nodes of a direct `expectation` of at most 64 points on the stack instead of computing them
  twice, and finds its endpoints in about half the iterations. The endpoints now sit where the
  log-density has dropped by 42 to rounding, where they were up to `4e-2` short of it. That moves
  expectations of smooth integrands at the level of rounding, and those of sharp integrands over
  a prepared set of 48 points by up to `3e-5`, well within their error (#68).

## [1.1.1] - 2026-12-07

### Fixed

- `register_backends!` registers `UnconstrainedLegendre` at the given priority again, and
  `DoubleExponential` 1 above it, so that `DoubleExponential` is still chosen for its families. In
  1.1.0, `UnconstrainedLegendre` was registered 10 below, and its negative priority marked it as a
  last resort for the families it is the rule for, such as `Beta`, `LogNormal` and the
  logit-normal and log-normal beliefs of RxInfer's `fallback = LocalLaplace()`, which RxInfer then
  reported as a `:last_resort_expectation` note. The backends chosen are those of 1.1.0.

## [1.1.0] - 2026-12-07

### Added

- `DoubleExponential(n = 48)`, mixed double-exponential (Mori–Sugihara) quadrature in `log x` for
  `Gamma`, `Exponential`, `Chisq`, `Erlang`, `InverseGamma`, `Weibull` and, with ExponentialFamily,
  `GammaShapeRate`, with a direct `expectation` that does not allocate (#65).

### Changed

- `EADefault` and `register_backends!` send those families to `DoubleExponential` instead of
  `UnconstrainedLegendre`, which remains the rule for `Beta`; `register_backends!` registers
  `UnconstrainedLegendre` 10 below the given priority. Expectations of smooth integrands under
  these families change at the level of rounding, while integrands that change over a fraction of
  a standard deviation are resolved less finely by the 48 points than by the 112 to 184 of
  `UnconstrainedLegendre` (#65).
- `UnconstrainedLegendre` places the panels of a Gamma in closed form, and its direct
  `expectation` under a Gamma does not allocate. Points of a Gamma that would round to zero or
  overflow are clamped to the positive normal `Float64` numbers (#65).

## [1.0.1] - 2026-12-06

### Changed

- Add closed-form `Normal` and `ExponentialFamily` univariate-Gaussian fast paths for
  `UnconstrainedLegendre` (`prepare_expectation` and zero-allocation `expectation`), replacing
  generic numerical root-finding with symmetric analytical panel boundaries in standard
  coordinates and supporting `ForwardDiff` dual numbers through both `mean` and `std` (#64).
- Add direct zero-allocation `expectation(::GaussHermite, f, q)` methods for `Normal`,
  `LogNormal`, `LogitNormal`, and `ExponentialFamily` univariate Gaussians, avoiding
  `ExpectationPointSet` heap allocations (#64).
- Add `Normal` fast-path benchmarks to the `PkgBenchmark` suite (#64).

## [1.0.0] - 2026-11-30

ExpectationApproximations 1.0 is a rewrite. It implements numerical backends for the expectation
protocol of BayesBase 1.7, and Gaussian approximations of a density.

### Added

- Gaussian quadrature rules computed by the Golub–Welsch algorithm, without FastGaussQuadrature:
  `gausshermite`, `gausslaguerre` (generalised), `gaussjacobi` and `gausslegendre`, with weights
  accurate to about `1e-13` of their size.
- Backends for the expectation protocol of BayesBase. Each prepares a point set, so prepared
  expectations do not allocate and accept dual numbers:
  - `GaussHermite` for Gaussians, and for log-normal and logit-normal distributions through their
    Gaussian. A tensor grid has at most `maxpoints` points, 10 000 by default; beyond that it has
    fewer points per dimension, and from nine dimensions it is the spherical-radial rule;
  - `UnconstrainedLegendre`, composite Gauss–Legendre quadrature in `log x` or `logit x` with
    panels placed by the density, for Gamma, Exponential, Chisq, Erlang, InverseGamma, Weibull and
    Beta distributions. Integrands singular at the boundary, such as `log x` or the log-density of
    a Poisson count, are smooth in these coordinates, and `E[log x]` is accurate to about `1e-12`
    for shapes from 0.05;
  - `GaussLaguerre` for Gamma and Exponential distributions of any shape, and `GaussJacobi` for
    Beta distributions, exact for polynomials and chosen explicitly;
  - `QuantileLegendre` for any continuous univariate distribution;
  - `ExactSum` for finite discrete distributions, labelled exact;
  - `MonteCarlo`, and `SNIS` (self-normalised importance sampling) for targets that can be
    evaluated but not sampled, with `effective_sample_size`; both are labelled stochastic;
  - sigma-point rules: `Unscented`, prepared as a `SigmaPointSet` that stores the covariance
    weight of the centre point; `GenUnscented`, exact up to degree 4 for common univariate
    families with finite moments; and `SphericalRadialCubature`.
- `EADefault`, the default backend: a router that sends each family to its rule, Gamma-like and
  Beta distributions to `UnconstrainedLegendre`, and other continuous univariate distributions
  with a quantile function to `QuantileLegendre`.
- `register_backends!`, called when the package loads. It adds the rules of `EADefault` to the
  registry of backends in BayesBase, `QuantileLegendre` with a priority 100 below the others, so a
  frozen `ExpectationDynamicRouter` chooses as `EADefault` does. No two registered rules cover the
  same family, so the choice does not depend on registration order. The stochastic backends are not
  registered. Rules of the same kind and size compare equal, so registering again changes nothing.
- `mean_cov` and `mean_cov_cross`, the moments of a function of a random variable and its
  cross-covariance with the input, and `tilted_mean_cov`, the log-normaliser and moments of a
  tilted distribution, computed in log space.
- `linearize`, the first-order expansion of a function of one or several inputs.
- Gaussian approximations of a density given as a Julia function, for numbers, vectors and static
  vectors, each with an approximation of the log-normaliser:
  - `laplace`, by Newton's method with a backtracking line search that stays where the
    log-density is finite and does not throw a `DomainError`, and an eigenvalue correction where
    it is not concave. It reports convergence only at a maximum, where the negative Hessian is
    positive definite;
  - `moment_matching`, the projection of expectation propagation. It places the quadrature points
    on the Laplace approximation of the density and weights them against it, so it resolves a
    factor much sharper than its cavity, which points placed on the cavity miss;
  - `gaussian_variational`, the Gaussian that minimises `KL(q ‖ p)`, with its evidence lower
    bound. Newton's method maximises the bound over the mean and the Cholesky factor. The result
    is the fixed point of conjugate-computation variational inference and of natural-gradient
    message passing.
- Domains for constrained variables: `RealLine`, `Positive`, `UnitInterval`, `LowerBounded`,
  `UpperBounded`, `Bounded`, `Simplex` and `Componentwise`. `forward`, `inverse` and
  `logjacobian` compute the transform, and `domain` reads the domain from the support of a
  distribution. On any domain but the real line, `pushforward` returns a
  `TransformedGaussian`, which has a `logpdf`, sampling and an entropy, and a mean and a
  variance when it is univariate. `laplace`, `moment_matching` and `gaussian_variational` take a
  domain and approximate in unconstrained coordinates.
- `ExpectationApproximations.Testing`, the conformance suite that the backends of this package
  pass, for testing backends in other packages too, with `boundary_cases`, integrands singular at
  the boundary of a positive or unit-interval variable.
- `ExpectationApproximations.MPRACompat`, the API of MessagePassingRulesApproximations 1.0, for
  its version 1.1 to re-export. It is tested against 1.0; the Gauss–Hermite weights come from the
  more accurate rule of this package, and a singular covariance throws a `PosDefException` where
  1.0 returned numbers.
- An extension for ExponentialFamily: its univariate Gaussians through `GaussHermite`,
  `Unscented`, `GenUnscented` and `SphericalRadialCubature`, and `GammaShapeRate` through
  `UnconstrainedLegendre` and `GaussLaguerre`.
- Documentation: a manual with tutorials on computing expectations, choosing a backend, the
  Gaussian approximations, constrained variables and writing a backend.
- Benchmarks with PkgBenchmark: `make benchmark` and `make benchmark-compare branch=main`.

### Changed

- The code is formatted with [Runic](https://github.com/fredrikekre/Runic.jl) instead of
  JuliaFormatter: `make format` and `make check-format`, and the `Format` workflow in CI.
- The tooling follows the ReactiveBayes PackageTemplate: the Makefile, the CI, CompatHelper,
  TagBot and documentation preview workflows, and the documentation setup (Documenter 1).

### Removed

- The previous API: `approximate` and its kernels, CVI, CVMP, sampling with AdvancedHMC and the
  constrained unscented transform, and with them the dependencies on AdvancedHMC, Optim,
  Optimisers, TensorOperations, FastGaussQuadrature and others.

[Unreleased]: https://github.com/ReactiveBayes/ExpectationApproximations.jl/compare/v1.2.0...HEAD
[1.2.0]: https://github.com/ReactiveBayes/ExpectationApproximations.jl/compare/v1.1.1...v1.2.0
[1.1.1]: https://github.com/ReactiveBayes/ExpectationApproximations.jl/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/ReactiveBayes/ExpectationApproximations.jl/compare/v1.0.1...v1.1.0
[1.0.1]: https://github.com/ReactiveBayes/ExpectationApproximations.jl/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/ReactiveBayes/ExpectationApproximations.jl/releases/tag/v1.0.0
