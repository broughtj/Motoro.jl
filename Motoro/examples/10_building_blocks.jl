# # Building Blocks: Assembling Models and Adding Options
#
# Every Monte Carlo model in Motoro is assembled from three parts:
#
#   1. a `Simulation`: how paths are generated (time grid, number of replicates,
#      variance reduction, dynamics, measure);
#   2. a `PathValuation`: what each path is worth (`DiscountedPayoff()`, or the
#      cost of a hedge such as `DeltaHedge()`);
#   3. an `Estimator`: how independent samples become a price (`SampleMean()` or
#      a `ControlVariate`).
#
# `RiskNeutralMonteCarlo`, `HedgedMonteCarlo` and `ControlVariateMonteCarlo` are
# shortcuts for common combinations. This example builds models by hand, then
# adds a new option type that every model can price.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using Motoro
using Distributions: Normal, cdf
using Printf
using Random

data = MarketData(100.0, 0.05, 0.20, 0.0)
call = EuropeanCall(100.0, 1.0)

# ## A simulation on its own
#
# `Simulation(steps, reps; method, dynamics, measure)`. With antithetic pairing
# each replicate is two paths.

sim = Simulation(
    52, 5_000;
    method=VarianceReduction(; pairing=Antithetic()),
    dynamics=GeometricBrownianMotion(),
    measure=RiskNeutral(),
)
npaths(sim)   # 10_000

# The measure sets the drift of the simulated price:

drift(RiskNeutral(), data)       # rate - div = 0.05
drift(RealWorld(0.12), data)     # mu - div = 0.12

# ## Assembling a model by hand
#
# These two models are the same: the shortcut just fills in the parts.

by_hand = MonteCarlo(sim, DiscountedPayoff(), SampleMean())
shortcut = RiskNeutralMonteCarlo(52, 5_000; method=sim.method)

price(call, by_hand, data; rng=Xoshiro(1)).price ==
    price(call, shortcut, data; rng=Xoshiro(1)).price   # true

# Keyword defaults make the common case short:

MonteCarlo(Simulation(1, 10_000))   # DiscountedPayoff() and SampleMean()

# A hedge simulation swaps the path valuation and the measure:

hedge_sim = Simulation(100, 5_000; measure=RealWorld(0.10))
hedge = MonteCarlo(hedge_sim, DeltaHedge(), SampleMean())
price(call, hedge, data; rng=Xoshiro(2))

# And a control variate swaps the estimator:

with_control = MonteCarlo(Simulation(1, 10_000); estimator=ControlVariate(call))

# ## Combinations that would be wrong are rejected
#
# A discounted payoff averaged under the real-world measure is not a price, so the
# model refuses to be built. The same goes for a control variate under jump
# diffusion, or the stationary bootstrap under the risk-neutral measure.

try
    MonteCarlo(Simulation(1, 10_000; measure=RealWorld(0.10)))
catch err
    println("Expected error: ", sprint(showerror, err))
end

# ## Adding a new option type
#
# A gap call pays S_T - K whenever S_T exceeds a trigger price, which can differ
# from K. To add it:
#
#   1. define a struct under `ExoticOption` with an `expiry` field;
#   2. extend `Motoro.payoff`;
#   3. declare its `PayoffStyle`: the payoff needs only the terminal price.
#
# Exotic options are path-dependent by default, so step 3 is what lets the
# binomial tree price it.

struct GapCall <: ExoticOption
    strike::Float64    # amount paid on exercise
    trigger::Float64   # pays only if S_T > trigger
    expiry::Float64
end

Motoro.payoff(option::GapCall, spot) =
    spot > option.trigger ? spot - option.strike : zero(spot)
Motoro.PayoffStyle(::Type{GapCall}) = TerminalPayoff()

gap = GapCall(90.0, 100.0, 1.0)
payoff.(gap, [95.0, 100.0, 105.0])   # 0, 0, 15: nothing below the trigger

# Broadcasting, Monte Carlo and the binomial tree work immediately. The payoff
# jumps by trigger - strike = 10 at the trigger, and binomial trees converge slowly
# and unevenly for discontinuous payoffs, so expect the tree to be off by about
# 0.1-0.2 here (Monte Carlo has no such problem):

price(gap, RiskNeutralMonteCarlo(1, 100_000), data; rng=Xoshiro(3))
price(gap, BinomialModel(500), data)

# ### Adding a closed form
#
# A gap call has a Black-Scholes price: S e^{-δT} N(d1) - K e^{-rT} N(d2), with d1
# and d2 computed at the trigger. Extending `Motoro.price` adds it, and also lets
# the gap call serve as a control variate for other options.

function Motoro.price(option::GapCall, ::BlackScholes, data::MarketData)
    (; strike, trigger, expiry) = option
    (; spot, rate, vol, div) = data
    d1 = (log(spot / trigger) + (rate - div + vol^2 / 2) * expiry) / (vol * sqrt(expiry))
    d2 = d1 - vol * sqrt(expiry)
    value = spot * exp(-div * expiry) * cdf(Normal(), d1) -
        strike * exp(-rate * expiry) * cdf(Normal(), d2)
    return AnalyticResult(value)
end

price(gap, BlackScholes(), data).price   # ≈ 15.7738

# All four approaches side by side:

let
    bsm = price(gap, BlackScholes(), data).price
    tree = price(gap, BinomialModel(500), data).price
    mc = price(gap, RiskNeutralMonteCarlo(1, 100_000), data; rng=Xoshiro(4))
    cv = price(gap, ControlVariateMonteCarlo(1, 100_000, ControlVariate(call)), data;
               rng=Xoshiro(4))
    @printf("Black-Scholes:           %.4f\n", bsm)
    @printf("Binomial (500 steps):    %.4f\n", tree)
    @printf("Monte Carlo:             %.4f ± %.4f\n", mc.price, mc.se)
    @printf("MC, call as control:     %.4f ± %.4f\n", cv.price, cv.se)
end

# A path-dependent option is added the same way, with `payoff(option, path)`
# taking the whole price path and the default `PathDependentPayoff` style. It can
# then be priced by Monte Carlo; the binomial tree rejects it.
