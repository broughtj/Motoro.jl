"""
    HedgeStrategy <: PathValuation

Abstract type for hedging strategies. Valuing a path with a hedge strategy gives
the present value of the cost of writing the option and running the hedge along
that path; its mean converges to the option price as the hedge becomes continuous.

Concrete subtypes: [`StopLoss`](@ref), [`DeltaHedge`](@ref)

See also: [`HedgedMonteCarlo`](@ref)
"""
abstract type HedgeStrategy <: PathValuation end

"""
    StopLoss <: HedgeStrategy

Stop-loss hedge of a written European call: hold one share whenever the spot is
at or above the strike and none otherwise. Calls only.
"""
struct StopLoss <: HedgeStrategy end

"""
    DeltaHedge <: HedgeStrategy

Delta hedge of a written European call or put: at each step hold the BSM delta for
the current spot and remaining time, and settle the payoff at expiry.
"""
struct DeltaHedge <: HedgeStrategy end

"""
    HedgedMonteCarlo(steps, reps, strategy::HedgeStrategy, measure::Measure;
                     method = VarianceReduction(), dynamics = GeometricBrownianMotion())

Monte Carlo model estimating the cost of a hedging strategy. Paths are usually
simulated under the [`RealWorld`](@ref) measure, which carries the expected return.

Dividend income on the shares held is not modelled yet, so pricing with
`data.div ≠ 0` throws an `ArgumentError`.

# Examples
```julia
data = MarketData(50.0, 0.05, 0.40, 0.0)
call = EuropeanCall(52.0, 5 / 12)

price(call, HedgedMonteCarlo(100, 10_000, DeltaHedge(), RealWorld(0.10)), data)
price(call, HedgedMonteCarlo(100, 10_000, StopLoss(), RealWorld(0.10)), data)
```
"""
function HedgedMonteCarlo(
    steps::Integer,
    reps::Integer,
    strategy::HedgeStrategy,
    measure::Measure;
    method::VarianceReduction=VarianceReduction(),
    dynamics::AssetDynamics=GeometricBrownianMotion(),
)
    simulation = Simulation(steps, reps; method, dynamics, measure)
    return MonteCarlo(simulation, strategy, SampleMean())
end

_check_supported(::StopLoss, ::EuropeanCall, data::MarketData) = _check_no_dividend(data)
function _check_supported(::DeltaHedge, ::EuropeanOption, data::MarketData)
    return _check_no_dividend(data)
end

function _check_no_dividend(data::MarketData)
    iszero(data.div) || throw(ArgumentError(
        "hedging does not model dividend income on the shares held yet; use div = 0",
    ))
    return nothing
end

# Discount factors for t = 0, dt, …, steps * dt.
_discount_factors(rate, dt, steps) = exp.(-rate .* dt .* (0:steps))

function path_values(
    ::StopLoss, option::EuropeanCall, paths::AbstractMatrix, sim::Simulation,
    data::MarketData,
)
    dfs = _discount_factors(data.rate, option.expiry / sim.steps, sim.steps)
    return [
        _stop_loss_cost(view(paths, :, col), option.strike, dfs) for col in axes(paths, 2)
    ]
end

# Present value of the stop-loss cash flows of the option writer.
function _stop_loss_cost(path, strike, dfs)
    covered = path[1] >= strike
    pv = covered ? -path[1] : zero(path[1])
    for t in 2:length(path)
        if covered && path[t] < strike
            covered = false
            pv += dfs[t] * path[t]
        elseif !covered && path[t] > strike
            covered = true
            pv -= dfs[t] * path[t]
        end
    end
    if path[end] >= strike
        pv += dfs[end] * strike    # the share is delivered for the strike
    end
    return -pv
end

function path_values(
    ::DeltaHedge, option::EuropeanOption, paths::AbstractMatrix, sim::Simulation,
    data::MarketData,
)
    dt = option.expiry / sim.steps
    dfs = _discount_factors(data.rate, dt, sim.steps)
    return [
        _delta_hedge_cost(option, view(paths, :, col), dt, dfs, data) for
        col in axes(paths, 2)
    ]
end

# Present value of the delta-hedging cash flows of the option writer: buy or sell
# shares to hold the BSM delta at each step, then liquidate the position and pay
# the payoff at expiry. For a call the last cash flow equals the delivery
# settlement K - (1 - Δ) S_T when S_T > K.
function _delta_hedge_cost(option, path, dt, dfs, data::MarketData)
    (; rate, vol, div) = data
    position = zero(eltype(path))
    pv = zero(eltype(path))
    for j in 1:(length(path) - 1)
        spot = path[j]
        tau = option.expiry - (j - 1) * dt
        market = MarketData(spot, rate, vol, div)
        target = delta(_with_expiry(option, tau), BlackScholes(), market)
        pv += dfs[j] * (position - target) * spot
        position = target
    end
    terminal = path[end]
    pv += dfs[end] * (position * terminal - payoff(option, terminal))
    return -pv
end
