# # Pricing the McDonald European Call Four Ways
#
# The standard call from McDonald, *Derivatives Markets* (S = 41, K = 40, r = 8%,
# σ = 30%, T = 1), priced with four of Motoro's models:
#
#   1. Black-Scholes-Merton closed form      (exact, risk-neutral measure)
#   2. Binomial tree                         (lattice, risk-neutral measure)
#   3. Risk-neutral Monte Carlo              (simulated, risk-neutral measure)
#   4. Stationary bootstrap delta hedge      (empirical, real-world measure)
#
# The first three price the option directly under the risk-neutral measure. The
# fourth is different: `StationaryBootstrap` resamples historical returns, which
# follow the real-world measure, so it reaches the option value through the cost
# of a delta hedge. That cost converges to the Black-Scholes price as the hedge
# is rebalanced more often, whatever the drift.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using Motoro
using Printf
using Random

# Every random step takes an explicit generator, so the whole script is
# reproducible without touching the global random state.
rng = Xoshiro(20260603)

# ## The McDonald contract and market

data = MarketData(41.0, 0.08, 0.30, 0.0)
call = EuropeanCall(40.0, 1.0)

# ## 1. Black-Scholes-Merton
#
# The exact benchmark every other method is judged against.

bsm = price(call, BlackScholes(), data)
println("1. Black-Scholes-Merton")
@printf("   price = %.4f\n", bsm.price)   # ≈ 6.9610

# ## 2. Binomial tree
#
# McDonald's forward tree. Three steps reproduce the textbook figure (7.0739);
# 500 steps are within a cent of Black-Scholes.

tree_3 = price(call, BinomialModel(3, ForwardTree()), data)
tree_500 = price(call, BinomialModel(500, ForwardTree()), data)
println("\n2. Binomial tree (forward tree)")
@printf("   3 steps:   %.4f\n", tree_3.price)
@printf("   500 steps: %.4f\n", tree_500.price)

# ## 3. Risk-neutral Monte Carlo
#
# Simulate GBM paths with drift r - δ and average the discounted payoff. One step
# would be exact for a European option; 252 steps mirror the bootstrap below.

rnmc = price(call, RiskNeutralMonteCarlo(252, 50_000), data; rng)
println("\n3. Risk-neutral Monte Carlo (steps = 252, reps = 50_000)")
@printf("   price = %.4f ± %.4f\n", rnmc.price, rnmc.se)

# ## 4. Stationary bootstrap delta hedge
#
# There is no real price file for this textbook stock, so we manufacture five
# years of daily "history" from GBM at the same 30% volatility, simulated under
# the real-world measure with expected return `mu`. Delta-hedge cost does not
# depend on the drift, so `mu` does not bias the result; only the volatility needs
# to match.

real_world = RealWorld(0.10)   # real-world expected return, not the risk-free rate

n_years = 5
history_sim = Simulation(252 * n_years, 1; measure=real_world)   # one daily path
hist_path = asset_paths(history_sim, data, n_years; rng)[:, 1]

hist = HistoricalData(log_returns(hist_path))
bs = StationaryBootstrap(hist, 20)   # ~20-day mean block length

# The bootstrap needs the real-world measure; `RiskNeutralMonteCarlo` cannot use it
# (building such a simulation throws an `ArgumentError`). The price is the mean
# discounted cost of a daily-rebalanced delta hedge along bootstrapped paths.

boot_model = HedgedMonteCarlo(252, 20_000, DeltaHedge(), real_world; dynamics=bs)
boot = price(call, boot_model, data; rng)
println("\n4. Stationary bootstrap delta hedge (steps = 252, reps = 20_000)")
@printf("   price = %.4f ± %.4f\n", boot.price, boot.se)

# ## Summary
#
# The three risk-neutral methods agree with Black-Scholes to within simulation
# and tree error. The bootstrap can differ by more than its standard error: its
# `se` measures only the resampling noise given this one history, not the luck of
# the history itself. Five years of simulated returns never have a realized
# volatility of exactly 30%, and the hedge cost follows the realized volatility.
# A longer history narrows the gap (see `07_bootstrap.jl`).

println("\n--- Summary (McDonald call) ---")
@printf("  Black-Scholes-Merton:        %.4f\n", bsm.price)
@printf("  Binomial (500 steps):        %.4f\n", tree_500.price)
@printf("  Risk-neutral Monte Carlo:    %.4f ± %.4f\n", rnmc.price, rnmc.se)
@printf("  Stationary bootstrap hedge:  %.4f ± %.4f\n", boot.price, boot.se)
