# Motoro tutorials

Each script is self-contained: it activates the package environment and can be
run top to bottom (`include("01_basic_pricing.jl")`) or line by line in the REPL.
Every simulation takes a seeded `rng`, so results are reproducible.

| Script | You will learn |
|---|---|
| `01_basic_pricing.jl` | `MarketData`, option contracts, `payoff`, Black-Scholes price and delta, `BinomialModel`, American options |
| `02_monte_carlo.jl` | `RiskNeutralMonteCarlo`, reading a `SimulationResult`, antithetic and stratified sampling compared at equal cost, `asset_paths` |
| `03_exotic_options.jl` | Binary, lookback and Asian options; binaries on a tree; monitoring frequency |
| `04_hedging.jl` | `HedgedMonteCarlo` with `StopLoss` and `DeltaHedge` under `RealWorld(mu)`; hedging error; drift invariance |
| `05_control_variate.jl` | `ControlVariate` and `ControlVariateMonteCarlo`; optimal vs fixed beta; a geometric Asian control for arithmetic Asians; combining with antithetic |
| `06_dynamics.jl` | `JumpDiffusion` vs GBM, jump parameters, the implied volatility smile, common random numbers |
| `07_bootstrap.jl` | `HistoricalData`, `StationaryBootstrap` hedges on synthetic and real SPY data |
| `08_mcdonald_call.jl` | One option priced four ways: Black-Scholes, tree, Monte Carlo, bootstrap hedge |
| `09_binomial_trees.jl` | `BinomialTree`: node values, Δ and B, early exercise, tree conventions, exporting nodes |
| `10_building_blocks.jl` | Assembling `MonteCarlo(simulation, valuation, estimator)` by hand; adding a new option type |

Start with 01 and 02; the rest can be read in any order. `10_building_blocks.jl`
is the place to look before extending the package.

`data/SPY_close.csv` holds five years of daily SPY closes used by
`07_bootstrap.jl`.
