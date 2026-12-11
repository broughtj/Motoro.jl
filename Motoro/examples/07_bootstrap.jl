# # Stationary Bootstrap for Hedged Monte Carlo
#
# `StationaryBootstrap` builds price paths by resampling blocks of historical
# returns instead of drawing from a parametric model. The paths follow the
# historical (real-world) distribution, so a bootstrap simulation needs the
# `RealWorld` measure; it reaches an option value through the cost of a hedge.
#
# Part 1 uses synthetic history simulated from GBM with the same volatility as
# the market data, so the bootstrap and parametric hedge costs should agree: a
# logic check. Part 2 uses real SPY closing prices from
# `examples/data/SPY_close.csv`.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using Motoro
using Printf
using Random
using Statistics

data = MarketData(100.0, 0.05, 0.20, 0.0)
call = EuropeanCall(100.0, 1.0)
real_world = RealWorld(0.10)   # 10% expected return; not the risk-free rate

bsm = price(call, BlackScholes(), data).price
println("Black-Scholes reference: $(round(bsm; digits=4))")

# ## Part 1: synthetic history
#
# Simulate five years of daily prices under the real-world measure with the
# package's own path generator: one path (`reps = 1`) of 252 steps a year, so the
# step is 1/252. `asset_paths` returns one path per column.

function synthetic_history(years; rng)
    sim = Simulation(252 * years, 1; measure=real_world)
    path = asset_paths(sim, data, years; rng)[:, 1]
    return HistoricalData(log_returns(path))
end

hist = synthetic_history(5; rng=Xoshiro(1))
println("History: $(length(hist.returns)) daily returns")

# ## Bootstrap vs parametric delta hedge
#
# Delta-hedge cost converges to the Black-Scholes price whatever the drift
# (example 04). With a GBM history of the same volatility, the bootstrap should
# give a similar cost; the remaining gap is sampling noise in the history.
#
# The bootstrap is chosen with the `dynamics` keyword. Each step takes one
# historical return, so `steps = 252` matches daily data over one year.

bs = StationaryBootstrap(hist, 20)   # mean block length of 20 days

gbm_model = HedgedMonteCarlo(252, 20_000, DeltaHedge(), real_world)
bs_model = HedgedMonteCarlo(252, 20_000, DeltaHedge(), real_world; dynamics=bs)

gbm_dh = price(call, gbm_model, data; rng=Xoshiro(2))
bs_dh = price(call, bs_model, data; rng=Xoshiro(2))

println("\nDelta hedge (steps = 252, reps = 20_000):")
@printf("  Black-Scholes:    %.4f\n", bsm)
@printf("  GBM delta hedge:  %.4f ± %.4f\n", gbm_dh.price, gbm_dh.se)
@printf("  Bootstrap:        %.4f ± %.4f\n", bs_dh.price, bs_dh.se)

# ## Effect of the mean block length
#
# The block length controls how much serial dependence the bootstrap keeps. GBM
# returns are serially uncorrelated, so short blocks suffice; a block length of 1
# is plain iid resampling. Longer blocks add variance without benefit here. Real
# returns with volatility clustering call for longer blocks.

println("\nMean block length (steps = 252, reps = 10_000):")
let
    for block_length in [1, 5, 20, 50, 100]
        model = HedgedMonteCarlo(252, 10_000, DeltaHedge(), real_world;
                                 dynamics=StationaryBootstrap(hist, block_length))
        r = price(call, model, data; rng=Xoshiro(3))
        @printf("  block length = %3d:  %.4f ± %.4f\n", block_length, r.price, r.se)
    end
end

# ## Effect of the history length
#
# A longer history samples the return distribution better, so the bootstrap cost
# moves toward the parametric result. A short history can only replay the few
# returns it has seen.

println("\nHistory length (steps = 252, reps = 10_000, block length = 20):")
let
    for years in [1, 2, 5, 10, 20]
        h = synthetic_history(years; rng=Xoshiro(years))
        model = HedgedMonteCarlo(252, 10_000, DeltaHedge(), real_world;
                                 dynamics=StationaryBootstrap(h, 20))
        r = price(call, model, data; rng=Xoshiro(4))
        @printf("  years = %2d:  %.4f ± %.4f\n", years, r.price, r.se)
    end
end

# ## Stop-loss with the bootstrap
#
# Any hedge strategy works with bootstrapped paths. The measure's `mu` does not
# affect bootstrap paths (they replay historical returns), but `RealWorld` is
# still required: it states that these are real-world paths.

gbm_sl = price(call, HedgedMonteCarlo(252, 20_000, StopLoss(), real_world), data;
               rng=Xoshiro(5))
bs_sl = price(call, HedgedMonteCarlo(252, 20_000, StopLoss(), real_world; dynamics=bs),
              data; rng=Xoshiro(5))

println("\nStop-loss (steps = 252, reps = 20_000):")
@printf("  Black-Scholes:    %.4f\n", bsm)
@printf("  GBM stop-loss:    %.4f ± %.4f\n", gbm_sl.price, gbm_sl.se)
@printf("  Bootstrap:        %.4f ± %.4f\n", bs_sl.price, bs_sl.se)

# The bootstrap cannot be used under the risk-neutral measure, or with antithetic
# pairing (mirrored historical returns are not a resample). Both are rejected
# when the simulation is built:

try
    Simulation(252, 1_000; dynamics=bs)   # RiskNeutral is the default measure
catch err
    println("\nExpected error: ", sprint(showerror, err))
end

# ## Part 2: real market data (SPY)
#
# `HistoricalData(path; col)` reads one column of prices from a CSV file and
# stores the log-returns. Column 2 holds the closes; column 1 is the date.
#
# The file holds five years of daily SPY closes. Two things set it apart from the
# synthetic history:
#
#  1. Its realized volatility differs from the 20% assumed below, so the
#     bootstrap hedge cost reflects what hedging actually cost, not a model.
#  2. Its returns show volatility clustering; a longer block length keeps more of
#     that dependence.

spy_csv = joinpath(@__DIR__, "data", "SPY_close.csv")
spy_hist = HistoricalData(spy_csv; col=2)

# Daily standard deviation × √252 annualizes under an iid assumption.
spy_vol = std(spy_hist.returns) * sqrt(252)

println("\n--- SPY ---")
println("Daily log-returns: $(length(spy_hist.returns))")
@printf("Realized vol:      %.4f annualized\n", spy_vol)

# A one-year at-the-money call on a 562 spot. Two market data objects separate two
# sources of model error: the assumed 20% volatility, and GBM itself.

spy_call = EuropeanCall(562.0, 1.0)
spy_assumed = MarketData(562.0, 0.045, 0.20, 0.0)
spy_realized = MarketData(562.0, 0.045, spy_vol, 0.0)

bsm_assumed = price(spy_call, BlackScholes(), spy_assumed).price
bsm_realized = price(spy_call, BlackScholes(), spy_realized).price

# Three delta hedges:
#   GBM, assumed vol   — parametric model with a 20% volatility
#   GBM, realized vol  — parametric model calibrated to the history
#   Bootstrap          — paths replayed from the SPY return history (the hedge
#                        still computes deltas with the assumed 20% volatility)

spy_world = RealWorld(0.10)
spy_bs = StationaryBootstrap(spy_hist, 20)
gbm_hedge = HedgedMonteCarlo(252, 20_000, DeltaHedge(), spy_world)
bs_hedge = HedgedMonteCarlo(252, 20_000, DeltaHedge(), spy_world; dynamics=spy_bs)

spy_gbm_assumed = price(spy_call, gbm_hedge, spy_assumed; rng=Xoshiro(6))
spy_gbm_realized = price(spy_call, gbm_hedge, spy_realized; rng=Xoshiro(6))
spy_bootstrap = price(spy_call, bs_hedge, spy_assumed; rng=Xoshiro(6))

println("\nDelta hedge (steps = 252, reps = 20_000):")
@printf("  Black-Scholes, 20%% vol:        %.4f\n", bsm_assumed)
@printf("  Black-Scholes, realized vol:   %.4f\n", bsm_realized)
let
    for (label, r) in [
        ("GBM hedge, 20% vol:", spy_gbm_assumed),
        ("GBM hedge, realized vol:", spy_gbm_realized),
        ("SPY bootstrap hedge:", spy_bootstrap),
    ]
        @printf("  %-30s %.4f ± %.4f\n", label, r.price, r.se)
    end
end
