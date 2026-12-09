## Path valuations: what each simulated path is worth

"""
    PathValuation

Abstract type for what is computed on each simulated path.

Concrete subtypes: [`DiscountedPayoff`](@ref), and the [`HedgeStrategy`](@ref)s
[`StopLoss`](@ref) and [`DeltaHedge`](@ref) (present value of the hedging cost).
"""
abstract type PathValuation end

"""
    DiscountedPayoff <: PathValuation

The option payoff on each path, discounted at the risk-free rate. Its mean is the
option price only under the [`RiskNeutral`](@ref) measure, so a
[`MonteCarlo`](@ref) model using it requires that measure.
"""
struct DiscountedPayoff <: PathValuation end

## Estimators: how independent samples become a price

"""
    Estimator

Abstract type for turning independent samples into a price and standard error.

Concrete subtypes: [`SampleMean`](@ref), [`ControlVariate`](@ref)
"""
abstract type Estimator end

"""
    SampleMean <: Estimator

The plain sample mean and its standard error.
"""
struct SampleMean <: Estimator end

## The Monte Carlo model

"""
    MonteCarlo(simulation, valuation, estimator) <: PricingModel
    MonteCarlo(simulation; valuation = DiscountedPayoff(), estimator = SampleMean())

A Monte Carlo pricing model built from three independent parts:

1. a [`Simulation`](@ref): how paths are generated (time grid, replicates, variance
   reduction, dynamics, measure),
2. a [`PathValuation`](@ref): what each path is worth,
3. an [`Estimator`](@ref): how the independent samples become a price.

`price(option, model, data)` simulates the paths, values each one, averages
antithetic pairs into independent samples, and passes those to the estimator, so
standard errors are always computed from independent samples.

Combinations that would give a wrong answer are rejected when the model is built:
[`DiscountedPayoff`](@ref) needs [`RiskNeutral`](@ref); [`ControlVariate`](@ref)
needs `DiscountedPayoff` and [`GeometricBrownianMotion`](@ref).

The constructors [`RiskNeutralMonteCarlo`](@ref), [`HedgedMonteCarlo`](@ref) and
[`ControlVariateMonteCarlo`](@ref) build the common configurations.

# Examples
```julia
sim = Simulation(100, 10_000; method=VarianceReduction(; pairing=Antithetic()))
model = MonteCarlo(sim)
price(EuropeanCall(100.0, 1.0), model, MarketData(100.0, 0.05, 0.2, 0.0))
```
"""
struct MonteCarlo{S<:Simulation,V<:PathValuation,E<:Estimator} <: PricingModel
    simulation::S
    valuation::V
    estimator::E

    function MonteCarlo(
        simulation::S, valuation::V, estimator::E
    ) where {S<:Simulation,V<:PathValuation,E<:Estimator}
        simulation.reps >= 2 || throw(ArgumentError(
            "a standard error needs at least 2 replicates, got $(simulation.reps)",
        ))
        _check_measure(valuation, simulation.measure)
        _check_estimator(estimator, valuation, simulation)
        return new{S,V,E}(simulation, valuation, estimator)
    end
end

function MonteCarlo(
    simulation::Simulation;
    valuation::PathValuation=DiscountedPayoff(),
    estimator::Estimator=SampleMean(),
)
    return MonteCarlo(simulation, valuation, estimator)
end

"""
    RiskNeutralMonteCarlo(steps, reps; method = VarianceReduction(),
                          dynamics = GeometricBrownianMotion())

Monte Carlo model pricing by the discounted expected payoff under the
[`RiskNeutral`](@ref) measure with the plain [`SampleMean`](@ref) estimator.
`reps` is the number of independent replicates (pairs, with [`Antithetic`](@ref)).

# Examples
```julia
data = MarketData(41.0, 0.08, 0.30, 0.0)
call = EuropeanCall(40.0, 1.0)

price(call, RiskNeutralMonteCarlo(100, 10_000), data)
antithetic = VarianceReduction(; pairing=Antithetic())
price(call, RiskNeutralMonteCarlo(100, 10_000; method=antithetic), data)
jumps = JumpDiffusion(3.0, -0.02, 0.05)
price(call, RiskNeutralMonteCarlo(100, 10_000; dynamics=jumps), data)

using Random
price(call, RiskNeutralMonteCarlo(100, 10_000), data; rng=Xoshiro(42))   # reproducible
```
"""
function RiskNeutralMonteCarlo(
    steps::Integer,
    reps::Integer;
    method::VarianceReduction=VarianceReduction(),
    dynamics::AssetDynamics=GeometricBrownianMotion(),
)
    simulation = Simulation(steps, reps; method, dynamics, measure=RiskNeutral())
    return MonteCarlo(simulation, DiscountedPayoff(), SampleMean())
end

"""
    asset_paths(model::MonteCarlo, data::MarketData, expiry; rng = Random.default_rng())

Paths of the model's [`Simulation`](@ref); see
[`asset_paths(::Simulation, ::MarketData, ::Real)`](@ref).
"""
function asset_paths(
    model::MonteCarlo, data::MarketData, expiry::Real; rng::AbstractRNG=default_rng()
)
    return asset_paths(model.simulation, data, expiry; rng)
end

"""
    price(option, model::MonteCarlo, data::MarketData; rng = Random.default_rng())

Monte Carlo price of `option`.

1. Simulate paths with `model.simulation` (see [`asset_paths`](@ref)).
2. Value every path with `model.valuation` (see [`path_values`](@ref)).
3. Average antithetic pairs into independent samples.
4. Turn the samples into a price with `model.estimator`.

# Returns
A [`SimulationResult`](@ref) with the price, its standard error, and the number of
independent samples and simulated paths.
"""
function price(
    option::AbstractOption, model::MonteCarlo, data::MarketData;
    rng::AbstractRNG=default_rng(),
)
    (; simulation, valuation, estimator) = model
    _check_supported(valuation, option, data)
    _check_estimator_option(estimator, option)

    paths = asset_paths(simulation, data, option.expiry; rng)
    values = path_values(valuation, option, paths, simulation, data)
    samples = collapse_pairs(simulation.method.pairing, values)
    return estimate(estimator, samples, option, paths, model, data)
end

"""
    path_values(valuation::PathValuation, option, paths, simulation, data) -> Vector

Value of every simulated path (one entry per column of `paths`). Defining a method
for a new [`PathValuation`](@ref) subtype is all a new valuation needs, plus a
`Motoro._check_supported(valuation, option, data)` method for the options it
handles.
"""
function path_values(
    ::DiscountedPayoff, option::AbstractOption, paths::AbstractMatrix, ::Simulation,
    data::MarketData,
)
    disc = exp(-data.rate * option.expiry)
    return [disc * path_payoff(option, view(paths, :, col)) for col in axes(paths, 2)]
end

"""
    estimate(estimator::Estimator, samples, option, paths, model, data) -> SimulationResult

Price and standard error from independent `samples`. `paths` are passed along for
estimators that need more information from the simulation (such as a control
variate's payoffs).
"""
estimate(::SampleMean, samples, option, paths, model, data) = _result(samples, paths, model)

# Internal: price and standard error from independent-replicate samples. The draw
# method decides how the standard error is computed (see `standard_error`).
function _result(samples, paths::AbstractMatrix, model)
    se = standard_error(model.simulation.method.draw, samples)
    return SimulationResult(mean(samples), se, length(samples), size(paths, 2))
end

## Validation (dispatch decides which combinations are allowed)

_check_measure(::PathValuation, ::Measure) = nothing
function _check_measure(::DiscountedPayoff, ::RealWorld)
    throw(ArgumentError(
        "the discounted expected payoff is a price only under the RiskNeutral measure",
    ))
end

_check_estimator(::SampleMean, ::PathValuation, ::Simulation) = nothing

_check_estimator_option(::Estimator, ::AbstractOption) = nothing

function _check_supported(valuation::PathValuation, option::AbstractOption, ::MarketData)
    throw(ArgumentError(
        "$(nameof(typeof(valuation))) cannot value a $(nameof(typeof(option)))",
    ))
end
function _check_supported(::DiscountedPayoff, option::AbstractOption, ::MarketData)
    return _check_mc_exercise(ExerciseStyle(option))
end

_check_mc_exercise(::EuropeanExercise) = nothing
function _check_mc_exercise(::AmericanExercise)
    throw(ArgumentError(
        "Monte Carlo pricing of American options is not supported; use BinomialModel",
    ))
end
