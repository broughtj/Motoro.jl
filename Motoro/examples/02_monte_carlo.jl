# # Monte Carlo Pricing and Variance Reduction
#
# This example covers risk-neutral Monte Carlo pricing for European options and
# shows how stratified sampling and antithetic variates reduce the standard error
# for a fixed simulation budget.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using Motoro
using Printf
using Random

data = MarketData(100.0, 0.05, 0.20, 0.0)
call = EuropeanCall(100.0, 1.0)

bsm_price = price(call, BlackScholes(), data).price   # reference value ≈ 10.4506

# ## Baseline Monte Carlo
#
# `RiskNeutralMonteCarlo(steps, reps)` simulates `reps` independent replicates of
# `steps` time steps under the risk-neutral measure (drift `rate - div`) and
# averages the discounted payoff.
#
# For a European option only the terminal price matters, so `steps = 1` is exact
# (one GBM step to expiry). Path-dependent options need more steps.
#
# Pass a seeded random number generator with `rng=` to make a run reproducible.

mc = RiskNeutralMonteCarlo(1, 10_000)
result = price(call, mc, data; rng=Xoshiro(1))

result.price       # close to the Black-Scholes price
result.se          # standard error of the estimate
result.n_samples   # 10_000 independent samples
result.n_paths     # 10_000 simulated paths

# ## Variance reduction
#
# `VarianceReduction` combines a draw method (`PseudoRandom`, `Stratified`) with a
# pairing method (`NoPairing`, `Antithetic`). Use keywords to change either one;
# `VarianceReduction()` is the pseudo-random, unpaired default.

# ### Antithetic variates
#
# For each draw z, also simulate the path driven by -z, and average the pair into
# one sample. `reps` counts the pairs, so `reps = 10_000` simulates 20_000 paths.
# The result reports both numbers.

antithetic = VarianceReduction(; pairing=Antithetic())
result_av = price(call, RiskNeutralMonteCarlo(1, 10_000; method=antithetic), data;
                  rng=Xoshiro(1))

result_av.se        # lower than the baseline
result_av.n_paths   # 20_000: twice the baseline's simulation cost

# ### Stratified sampling
#
# Splits the replicates into independent batches (10 by default) and, within each
# batch, divides [0, 1] into one equal stratum per replicate with one
# standard-normal quantile per stratum, so the draws cover the distribution
# evenly.
#
# Stratified draws are not independent of each other, so the standard error is
# computed from the batch means, which are. (Treating them as independent would
# overstate the error about 100-fold for this one-step option.) Use
# `Stratified(; batches=20)` for a more stable standard error; `reps` must be a
# multiple of `batches`.

stratified = VarianceReduction(; draw=Stratified())
result_strat = price(call, RiskNeutralMonteCarlo(1, 10_000; method=stratified), data;
                     rng=Xoshiro(1))
result_strat.se      # far smaller than the baseline: stratification works well here

# ### Combined
#
# The two techniques are independent and can be used together.

combined = VarianceReduction(Stratified(), Antithetic())
result_combined = price(call, RiskNeutralMonteCarlo(1, 10_000; method=combined), data;
                        rng=Xoshiro(1))
result_combined.se

# ## Comparing methods at the same cost
#
# A fair comparison holds the number of simulated *paths* fixed. An antithetic
# replicate costs two paths, so antithetic methods get half as many replicates.

methods = [
    ("Pseudo-random", VarianceReduction()),
    ("Antithetic", VarianceReduction(; pairing=Antithetic())),
    ("Stratified", VarianceReduction(; draw=Stratified())),
    ("Stratified + antithetic", VarianceReduction(Stratified(), Antithetic())),
]

let n_paths = 10_000
    @printf("%-25s %9s %9s %9s\n", "method", "price", "se", "paths")
    for (label, method) in methods
        reps = n_paths ÷ paths_per_replicate(method.pairing)
        r = price(call, RiskNeutralMonteCarlo(1, reps; method), data; rng=Xoshiro(2))
        @printf("%-25s %9.4f %9.4f %9d\n", label, r.price, r.se, r.n_paths)
    end
end

# ## Convergence with the simulation budget
#
# The standard error falls like 1/√reps: four times the replicates halve it.

let
    for reps in [1_000, 4_000, 16_000, 64_000]
        r = price(call, RiskNeutralMonteCarlo(1, reps), data; rng=Xoshiro(3))
        @printf("reps = %6d:  se = %.5f\n", reps, r.se)
    end
end

# ## Simulating asset paths directly
#
# A `Simulation` describes how paths are generated. `asset_paths` returns a
# `(steps + 1) × n_paths` matrix with **one path per column**. Each row is a time
# step, moving top to bottom: row 1 is the initial spot and the last row holds
# the terminal prices. Julia stores matrices column by column, so keeping each
# path in a column keeps it contiguous in memory, which is faster.

sim = Simulation(52, 1_000)   # 52 weekly steps, 1_000 paths
paths = asset_paths(sim, data, call.expiry; rng=Xoshiro(4))

size(paths)     # (53, 1000)
paths[:, 1]     # the first simulated path
paths[end, :]   # terminal prices across all paths
paths[27, :]    # every path's price halfway through the year

# `RiskNeutralMonteCarlo` is a shortcut: the model it returns holds a `Simulation`,
# and `asset_paths(mc, data, expiry)` uses it. See `10_building_blocks.jl` for how
# models are assembled from a simulation, a path valuation and an estimator.

mc.simulation
