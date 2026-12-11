# # Exotic Options
#
# This example covers the three families of exotic options in Motoro: binary
# (cash-or-nothing), lookback and arithmetic Asian. Binary options have a
# closed-form price and can also be priced on a binomial tree; lookback and Asian
# options are path-dependent and need Monte Carlo simulation.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using Motoro
using Printf
using Random

data = MarketData(100.0, 0.05, 0.20, 0.0)
model = RiskNeutralMonteCarlo(252, 50_000)   # daily steps, 50_000 paths
rng = Xoshiro(2026)

# ## Binary (cash-or-nothing) options
#
# A cash-or-nothing call pays a fixed `cash` amount if S_T > K and nothing
# otherwise; the put pays if S_T < K. The payoff jumps at the strike.

con_call = CashOrNothingCall(100.0, 1.0, 1.0)   # pays $1 if S_T > 100
con_put = CashOrNothingPut(100.0, 1.0, 1.0)     # pays $1 if S_T < 100

payoff.(con_call, [90.0, 99.0, 100.0, 101.0, 110.0])   # 0, 0, 0, 1, 1
payoff.(con_put, [90.0, 99.0, 100.0, 101.0, 110.0])    # 1, 1, 0, 0, 0

# ### Closed-form prices
#
# Binary options have a Black-Scholes price: cash * exp(-rT) * N(±d2).

bsm_con_call = price(con_call, BlackScholes(), data)
bsm_con_put = price(con_put, BlackScholes(), data)

bsm_con_call.price   # ≈ 0.5323 (discounted risk-neutral probability of S_T > K)
bsm_con_put.price    # ≈ 0.4189

# Digital put-call parity: C + P = exp(-rT), the value of $1 for certain.
bsm_con_call.price + bsm_con_put.price   # ≈ exp(-0.05) ≈ 0.9512

# ### Monte Carlo and binomial checks
#
# Only the terminal price matters for a binary option, so one step is exact.
# Binary payoffs depend only on S_T, so the binomial tree prices them too; the
# discontinuous payoff makes tree prices oscillate with the step count.

price(con_call, RiskNeutralMonteCarlo(1, 50_000), data; rng)   # agrees with BSM
price(con_call, BinomialModel(500), data).price                # within ≈ 0.02

# The tree accepts binaries because of their `PayoffStyle` trait:

PayoffStyle(con_call)                     # TerminalPayoff()
PayoffStyle(FloatingStrikeLookbackCall(1.0))   # PathDependentPayoff()

# ## Lookback options
#
# Lookback payoffs depend on the running maximum or minimum of the price path.

# ### Floating-strike lookback
#
# The floating-strike call pays S_T - S_min (never negative: the holder buys at
# the lowest price observed). The put pays S_max - S_T.

lb_call = FloatingStrikeLookbackCall(1.0)
lb_put = FloatingStrikeLookbackPut(1.0)

price(lb_call, model, data; rng)
price(lb_put, model, data; rng)

# ### Fixed-strike ("floating price") lookback
#
# The call pays max(0, S_max - K); the put pays max(0, K - S_min): a vanilla
# option exercised at the best price in hindsight.

lb_fixed_call = FloatingPriceLookbackCall(100.0, 1.0)
lb_fixed_put = FloatingPriceLookbackPut(100.0, 1.0)

price(lb_fixed_call, model, data; rng)
price(lb_fixed_put, model, data; rng)

# The hindsight makes a lookback worth more than the vanilla option.

vanilla_call = EuropeanCall(100.0, 1.0)
price(vanilla_call, BlackScholes(), data).price          # ≈ 10.4506
price(lb_fixed_call, model, data; rng).price             # larger

# ## Arithmetic Asian options
#
# Asian payoffs depend on the arithmetic mean Ā of the price path. Averaging
# smooths out terminal fluctuations, which makes Asian options cheaper than
# vanilla options.

# ### Floating-strike Asian
#
# The call pays max(0, S_T - Ā): the holder gains if the final price beats the
# average.

as_call = FloatingStrikeArithmeticAsianCall(1.0)
as_put = FloatingStrikeArithmeticAsianPut(1.0)

price(as_call, model, data; rng)
price(as_put, model, data; rng)

# ### Fixed-strike ("floating price") Asian
#
# The call pays max(0, Ā - K), the common average-price contract (e.g. in
# commodity markets).

as_fixed_call = FloatingPriceArithmeticAsianCall(100.0, 1.0)
as_fixed_put = FloatingPriceArithmeticAsianPut(100.0, 1.0)

price(as_fixed_call, model, data; rng)
price(as_fixed_put, model, data; rng)

price(as_fixed_call, model, data; rng).price             # smaller than the vanilla
price(vanilla_call, BlackScholes(), data).price

# ## Monitoring frequency
#
# Lookback and Asian payoffs depend on the whole path, so the number of steps
# (how often the price is observed) changes the price: finer monitoring catches
# more extreme highs and lows, so lookbacks get more valuable.

let
    for steps in [12, 52, 252]
        m = RiskNeutralMonteCarlo(steps, 50_000)
        lb = price(lb_call, m, data; rng=Xoshiro(steps)).price
        as = price(as_fixed_call, m, data; rng=Xoshiro(steps)).price
        @printf("steps = %3d:  lookback call = %.3f,  Asian call = %.3f\n", steps, lb, as)
    end
end
