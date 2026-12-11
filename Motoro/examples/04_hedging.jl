# # Hedging Strategies
#
# This example compares two ways to hedge a written European call: stop-loss and
# delta hedging. Paths are simulated under the real-world (P) measure, and each
# path is valued by the present value of what the hedge cost along it.
#
# Key insight: the Black-Scholes price is the cost of replicating the option by
# continuous delta hedging. A delta hedge's cost converges to it and its hedging
# error shrinks as rebalancing gets finer. A stop-loss hedge never replicates the
# option: its hedging error does not shrink, however often it trades.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using Motoro
using Printf
using Random

data = MarketData(50.0, 0.05, 0.40, 0.0)
call = EuropeanCall(52.0, 5 / 12)

bsm = price(call, BlackScholes(), data).price   # ≈ 4.7328, the replication cost

# ## Setting up a hedge simulation
#
# `HedgedMonteCarlo(steps, reps, strategy, measure)` simulates `reps` paths with
# one hedge rebalance per step. The measure `RealWorld(mu)` sets the stock's
# expected return `mu`; it is not the risk-free rate.

mu = 0.13
real_world = RealWorld(mu)

# The result's `price` is the mean hedge cost. The standard deviation of the cost
# across paths measures the hedging error:
#
#     sd = se * sqrt(n_samples)
#
# Hull's "performance measure" divides it by the Black-Scholes price; a perfect
# hedge would score 0.

hedge_error(r) = r.se * sqrt(r.n_samples) / bsm

# ## Stop-loss hedging
#
# Hold one share whenever S ≥ K and none otherwise, trading every time the price
# crosses the strike. Each crossing buys slightly high and sells slightly low, so
# the mean cost sits above the Black-Scholes price.

stop_loss = price(call, HedgedMonteCarlo(500, 20_000, StopLoss(), real_world), data;
                  rng=Xoshiro(1))
stop_loss.price          # above the Black-Scholes price
hedge_error(stop_loss)   # ≈ 0.85: large

# ### Finer rebalancing does not help
#
# The stop-loss hedging error stays roughly constant as steps increase.

println("Stop-loss (BSM = $(round(bsm; digits=4))):")
let
    for steps in [10, 50, 100, 500]
        model = HedgedMonteCarlo(steps, 10_000, StopLoss(), real_world)
        r = price(call, model, data; rng=Xoshiro(steps))
        @printf("  steps = %3d:  cost = %.4f,  hedge error = %.3f\n",
                steps, r.price, hedge_error(r))
    end
end

# ## Delta hedging
#
# At each step hold the Black-Scholes delta for the current spot and remaining
# time, financing trades at the risk-free rate; at expiry sell the shares and pay
# the payoff. `DeltaHedge()` works for calls and puts.

delta_hedge = price(call, HedgedMonteCarlo(100, 20_000, DeltaHedge(), real_world), data;
                    rng=Xoshiro(2))
delta_hedge.price          # close to the Black-Scholes price
hedge_error(delta_hedge)   # small

# ### Convergence with rebalancing frequency
#
# The mean cost approaches the Black-Scholes price and the hedging error falls
# roughly like 1/√steps: four times as many rebalances halve it.

println("\nDelta hedge (BSM = $(round(bsm; digits=4))):")
let
    for steps in [5, 20, 80, 320]
        model = HedgedMonteCarlo(steps, 10_000, DeltaHedge(), real_world)
        r = price(call, model, data; rng=Xoshiro(steps))
        @printf("  steps = %3d:  cost = %.4f ± %.4f,  hedge error = %.3f\n",
                steps, r.price, r.se, hedge_error(r))
    end
end

# ## Side by side
#
# Same paths for both strategies: the same seed gives the same simulated prices.

let steps = 100, reps = 20_000
    sl = price(call, HedgedMonteCarlo(steps, reps, StopLoss(), real_world), data;
               rng=Xoshiro(3))
    dh = price(call, HedgedMonteCarlo(steps, reps, DeltaHedge(), real_world), data;
               rng=Xoshiro(3))
    println("\nsteps = $steps, reps = $reps:")
    @printf("  Black-Scholes:     %.4f\n", bsm)
    @printf("  Stop-loss cost:    %.4f ± %.4f  (hedge error %.3f)\n",
            sl.price, sl.se, hedge_error(sl))
    @printf("  Delta-hedge cost:  %.4f ± %.4f  (hedge error %.3f)\n",
            dh.price, dh.se, hedge_error(dh))
end

# ## Delta hedging a put
#
# The same strategy hedges a put: the hedge is short shares instead of long.

put = EuropeanPut(52.0, 5 / 12)
price(put, BlackScholes(), data).price
price(put, HedgedMonteCarlo(100, 20_000, DeltaHedge(), real_world), data;
      rng=Xoshiro(4)).price

# ## The drift does not matter
#
# The expected delta-hedge cost does not depend on the real-world drift `mu`:
# replication cost is set by volatility, not by expected return. This is the
# economic content of risk-neutral pricing.

println("\nDrift invariance of the delta hedge (steps = 100, reps = 10_000):")
let
    for mu_test in [0.05, 0.10, 0.15, 0.20, 0.30]
        model = HedgedMonteCarlo(100, 10_000, DeltaHedge(), RealWorld(mu_test))
        r = price(call, model, data; rng=Xoshiro(5))
        @printf("  mu = %.2f:  cost = %.4f ± %.4f\n", mu_test, r.price, r.se)
    end
end

# The hedge can also be run under the risk-neutral measure; the cost converges to
# the same price.

price(call, HedgedMonteCarlo(100, 10_000, DeltaHedge(), RiskNeutral()), data;
      rng=Xoshiro(6)).price
