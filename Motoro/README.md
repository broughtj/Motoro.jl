# Motoro.jl

Option pricing engine in Julia: Black-Scholes-Merton closed forms, binomial trees
(CRR, forward, lognormal and custom), and Monte Carlo pricing built from a
simulation, a path valuation and an estimator.

## Installation

```julia
using Pkg
Pkg.develop(path = "path/to/Motoro.jl/Motoro")
```

## Quick start

```julia
using Motoro, Random

data = MarketData(41.0, 0.08, 0.30, 0.0)       # spot, rate, vol, dividend yield

# Closed form
price(EuropeanCall(40.0, 1.0), BlackScholes(), data)

# Binomial trees: build once, query any node
model = BinomialModel(3, ForwardTree())
tree = BinomialTree(AmericanPut(40.0, 1.0), model, data)
price(tree)                         # 3.2929
tree[2, 0]                          # spot, payoff, Δ, B, continuation, value, exercised
delta(tree; step=1, ups=1)
bond_position(tree; step=1, ups=1)
print_tree(tree, :value)

# Monte Carlo: reps independent replicates (antithetic pairs here)
antithetic = VarianceReduction(; pairing=Antithetic())
mc = RiskNeutralMonteCarlo(100, 10_000; method=antithetic)
price(EuropeanCall(40.0, 1.0), mc, data; rng=Xoshiro(1))

# The same thing assembled from its parts
sim = Simulation(100, 10_000; method=antithetic, dynamics=GeometricBrownianMotion())
price(EuropeanCall(40.0, 1.0), MonteCarlo(sim), data; rng=Xoshiro(1))

# Hedging under the real-world measure
hedge = HedgedMonteCarlo(100, 10_000, DeltaHedge(), RealWorld(0.10))
price(EuropeanCall(40.0, 1.0), hedge, data)
```

## Tutorials

`examples/` has ten runnable tutorials, from basic pricing to assembling your own
Monte Carlo models; see `examples/README.md` for the list.

## Notes

- `SimulationResult` reports `price`, its standard error `se`, the number of
  independent samples and the number of simulated paths. With antithetic pairing,
  each pair is one sample, so compare methods at equal `n_paths`.
- `asset_paths` returns one path per **column**; rows are time steps. Julia stores
  matrices column by column, so each path is contiguous in memory.
- Hedged Monte Carlo does not model dividend income yet and requires `div = 0`.

## Running the tests

```julia
using Pkg
Pkg.test("Motoro")
```
