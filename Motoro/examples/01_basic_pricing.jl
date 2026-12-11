# # Basic Option Pricing
#
# This example introduces the core pricing API: constructing market data,
# defining vanilla option contracts, computing payoffs, and pricing with
# both the Black-Scholes-Merton formula and the binomial tree.
#
# Everything in Motoro is priced with one call:
#
#     price(option, model, data)
#
# where `model` is `BlackScholes()`, a `BinomialModel`, or a Monte Carlo model.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using Motoro

# ## Market data
#
# `MarketData(spot, rate, vol, div)` bundles the four parameters common to every
# model: spot price, risk-free rate, volatility and continuous dividend yield.
# Rates and volatility are annualised decimals. The dividend yield defaults to 0,
# and integers are accepted.

data = MarketData(100.0, 0.05, 0.20, 0.0)
MarketData(100, 0.05, 0.20)   # the same market

# ## Option contracts
#
# Options are plain structs parameterised by strike and time to expiry (in years).

call = EuropeanCall(100.0, 1.0)   # at-the-money call, 1 year
put = EuropeanPut(100.0, 1.0)     # at-the-money put, 1 year

# ## Payoffs
#
# `payoff` evaluates the intrinsic value at a given spot price. Every option
# broadcasts as a scalar, so `payoff.` works over a vector of spot prices.

payoff(call, 110.0)   # 10.0 (in the money)
payoff(call, 90.0)    # 0.0  (out of the money)
payoff(put, 90.0)     # 10.0

spot_grid = 80.0:5.0:120.0
payoff.(call, spot_grid)

# ## Black-Scholes-Merton pricing
#
# `BlackScholes()` is the exact closed-form model for European options.
# Every `price` call returns a `PricingResult`; `.price` extracts the number.

bsm_call = price(call, BlackScholes(), data)
bsm_put = price(put, BlackScholes(), data)

bsm_call.price   # ≈ 10.4506
bsm_put.price    # ≈ 5.5735

# ### Put-call parity
#
# For a non-dividend-paying stock: C - P = S - K exp(-rT).

parity_lhs = bsm_call.price - bsm_put.price
parity_rhs = data.spot - call.strike * exp(-data.rate * call.expiry)
isapprox(parity_lhs, parity_rhs; atol=1e-10)   # true

# ## Black-Scholes delta
#
# `delta` is the sensitivity of the option price to the spot.
# Call delta is in [0, 1]; put delta is in [-1, 0].

delta(call, BlackScholes(), data)   # ≈ 0.6368
delta(put, BlackScholes(), data)    # ≈ -0.3632

# ## Binomial tree pricing
#
# `BinomialModel(steps)` is a Cox-Ross-Rubinstein tree; it converges to the
# Black-Scholes price as the number of steps grows.

price(call, BinomialModel(10), data).price     # ≈ 10.2534, coarse
price(call, BinomialModel(100), data).price    # ≈ 10.4306
price(call, BinomialModel(1000), data).price   # very close to 10.4506

# The tree convention is the second argument. `ForwardTree()` is McDonald's
# convention; `LognormalTree()` and `CustomTree(u, d)` are also available.

price(call, BinomialModel(100, ForwardTree()), data).price
price(call, BinomialModel(100, LognormalTree()), data).price

# ### American options
#
# Trees also price American options, where early exercise can add value.
# An American put carries an early-exercise premium over the European put.

am_put = AmericanPut(100.0, 1.0)
eu_put = EuropeanPut(100.0, 1.0)

price(am_put, BinomialModel(200), data).price   # ≈ 6.0864
price(eu_put, BinomialModel(200), data).price   # ≈ 5.5635

# ### Convergence
#
# CRR prices oscillate around the Black-Scholes value as the step count changes.

[price(call, BinomialModel(n), data).price for n in [10, 25, 50, 100, 200, 500]]

# To look inside a tree (node values, deltas, bond positions, early-exercise
# nodes), build it once with `BinomialTree`; see `09_binomial_trees.jl`.
