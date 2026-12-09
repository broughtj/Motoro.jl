"""
    BetaMethod

Abstract type for control variate coefficient strategies.

Concrete subtypes: [`FixedBeta`](@ref), [`OptimalBeta`](@ref)
"""
abstract type BetaMethod end

"""
    FixedBeta(beta) <: BetaMethod

Use a fixed, user-supplied control variate coefficient.
"""
struct FixedBeta <: BetaMethod
    beta::Float64
end

"""
    OptimalBeta <: BetaMethod

Estimate the optimal coefficient `β* = Cov(V, C) / Var(C)` from the simulation
itself. It is computed from the same samples used for pricing, so it introduces a
small in-sample bias that vanishes as `reps → ∞`.
"""
struct OptimalBeta <: BetaMethod end

compute_beta(method::FixedBeta, samples, controls) = method.beta
compute_beta(::OptimalBeta, samples, controls) = cov(samples, controls) / var(controls)

"""
    ControlVariate(option[, beta]) <: Estimator

Control variate estimator. The control `option` is valued on the same paths as the
target and its Black-Scholes price centres the correction:

    V̂_cv = mean(V - β (C - C_BSM))

`option` must have a Black-Scholes price (`price(option, BlackScholes(), data)`)
and the same expiry as the target. `beta` is a `Real` (→ [`FixedBeta`](@ref)) or a
[`BetaMethod`](@ref); the default is [`OptimalBeta`](@ref).

The BSM price is the control's exact mean only under [`GeometricBrownianMotion`](@ref)
and [`RiskNeutral`](@ref), so a [`MonteCarlo`](@ref) model with other dynamics is
rejected when it is built.

# Examples
```julia
atm = EuropeanCall(100.0, 1.0)
ControlVariate(atm)        # optimal β (default)
ControlVariate(atm, 1.0)   # fixed β = 1
```
"""
struct ControlVariate{O<:AbstractOption,B<:BetaMethod} <: Estimator
    option::O
    beta::B

    function ControlVariate(option::O, beta::B) where {O<:AbstractOption,B<:BetaMethod}
        _check_mc_exercise(ExerciseStyle(option))
        hasmethod(price, Tuple{O,BlackScholes,MarketData}) || throw(ArgumentError(
            "the control $(nameof(O)) needs a Black-Scholes price",
        ))
        return new{O,B}(option, beta)
    end
end

ControlVariate(option::AbstractOption) = ControlVariate(option, OptimalBeta())
ControlVariate(option::AbstractOption, beta::Real) = ControlVariate(option, FixedBeta(beta))

"""
    ControlVariateMonteCarlo(steps, reps, control::ControlVariate;
                             method = VarianceReduction())

Risk-neutral Monte Carlo model under [`GeometricBrownianMotion`](@ref) with a
[`ControlVariate`](@ref) estimator.

# Examples
```julia
data = MarketData(100.0, 0.05, 0.25, 0.0)
target = CashOrNothingCall(100.0, 1.0, 1.0)
cv = ControlVariate(EuropeanCall(100.0, 1.0))

price(target, ControlVariateMonteCarlo(1, 10_000, cv), data)
```
"""
function ControlVariateMonteCarlo(
    steps::Integer, reps::Integer, control::ControlVariate;
    method::VarianceReduction=VarianceReduction(),
)
    simulation = Simulation(steps, reps; method)
    return MonteCarlo(simulation, DiscountedPayoff(), control)
end

function _check_estimator(::ControlVariate, ::DiscountedPayoff, sim::Simulation)
    return _check_control_dynamics(sim.dynamics)
end
function _check_estimator(::ControlVariate, valuation::PathValuation, ::Simulation)
    throw(ArgumentError(
        "a control variate needs DiscountedPayoff, not $(nameof(typeof(valuation)))",
    ))
end

_check_control_dynamics(::GeometricBrownianMotion) = nothing
function _check_control_dynamics(dynamics::AssetDynamics)
    throw(ArgumentError(
        "the control's Black-Scholes price is its mean only under " *
        "GeometricBrownianMotion, not $(nameof(typeof(dynamics)))",
    ))
end

function _check_estimator_option(cv::ControlVariate, option::AbstractOption)
    cv.option.expiry == option.expiry || throw(ArgumentError(
        "control expiry ($(cv.option.expiry)) must equal the option expiry " *
        "($(option.expiry))",
    ))
    return nothing
end

function estimate(cv::ControlVariate, samples, option, paths, model, data)
    (; simulation) = model
    control_values = path_values(DiscountedPayoff(), cv.option, paths, simulation, data)
    controls = collapse_pairs(simulation.method.pairing, control_values)
    control_mean = price(cv.option, BlackScholes(), data).price
    beta = compute_beta(cv.beta, samples, controls)
    return _result(samples .- beta .* (controls .- control_mean), paths, model)
end
