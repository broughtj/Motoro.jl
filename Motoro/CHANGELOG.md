# Changelog

## 0.2.0 (unreleased)

Breaking redesign. The single API is unchanged: `price(option, model, data)`.

### Migration

| 0.1 | 0.2 |
|---|---|
| `Binomial(n)` / `Binomial(n, u, d)` | `BinomialModel(n)` / `BinomialModel(n, CustomTree(u, d))` |
| `price(opt, Binomial(n), data, ForwardTree())` | `price(opt, BinomialModel(n, ForwardTree()), data)` |
| `get_full_tree(opt, model, data, tree)` | `BinomialTree(opt, model, data)` |
| `price/delta/B(opt, model, data, tree; step, ups)` | `price/delta/bond_position(tree; step, ups)` |
| `B` | `bond_position` |
| `BinomialTree` (abstract tree selector) | `TreeConvention` |
| `extract_binomial_tree_parameters(tree, model, data, h)` | `TreeParams(convention, data, h)` |
| `node_at(t, i, j)`, `t[i, j]` | `node(tree, i, j)`, `tree[i, j]` |
| `TreeNode.price`, `.early_exercise` | `TreeNode.value`, `.exercised` |
| `to_dicts`, `to_namedtuples` | `node_table` (vector of NamedTuples) |
| `RiskNeutralMonteCarlo(steps, reps, method, dynamics)` | `RiskNeutralMonteCarlo(steps, reps; method, dynamics)` |
| `HedgedMonteCarlo(steps, reps, StopLoss(mu))` | `HedgedMonteCarlo(steps, reps, StopLoss(), RealWorld(mu))` |
| `ControlVariateMonteCarlo(steps, reps, cv, method)` | `ControlVariateMonteCarlo(steps, reps, cv; method)` |
| `VarianceReduction(PseudoRandom(), NoPairing())` | `VarianceReduction()` (positional form still works) |
| `asset_paths(model, spot, rate, vol, T)`, rows are paths | `asset_paths(sim_or_model, data, T)`, **columns** are paths |
| `SimulationResult.std` (standard error) | `SimulationResult.se`, plus `n_samples`, `n_paths` |
| `reps` = paths (even with antithetic) | `reps` = independent replicates; antithetic runs `2 * reps` paths |

### Monte Carlo architecture
- `MonteCarlo(simulation, valuation, estimator)` replaces the three model structs:
  - `Simulation(steps, reps; method, dynamics, measure)` generates paths;
  - `PathValuation` (`DiscountedPayoff`, `StopLoss`, `DeltaHedge`) values each path;
  - `Estimator` (`SampleMean`, `ControlVariate`) turns independent samples into a
    price.
- `Measure` (`RiskNeutral`, `RealWorld(mu)`) sets the drift; `mu` moved out of the
  hedge strategies.
- Antithetic pairs are averaged before any estimator sees them, so standard errors
  (and the control variate β) are always computed from independent samples.
- Invalid combinations are rejected by dispatch when the model is built:
  discounted payoff under `RealWorld`, control variate with non-GBM dynamics or a
  hedge valuation, `StationaryBootstrap` under `RiskNeutral` or with antithetic
  pairing.
- The jump-diffusion simulation draws the Brownian shocks first, so equally seeded
  GBM and jump-diffusion runs share them.
- Stationary bootstrap indices wrap at the history length (`n_hist`); the root
  `stationary_bootstrap.jl` script wrapped at the path length.
- `LinearAlgebra` is no longer a dependency.

### Options
- `AbstractOption` root type; `broadcastable` defined once on it.
- `PayoffStyle` (`TerminalPayoff`, `PathDependentPayoff`) and `ExerciseStyle`
  (`EuropeanExercise`, `AmericanExercise`) traits, with `path_payoff`.

- `GeometricAsianOption` with `FloatingPriceGeometricAsianCall` and
  `FloatingPriceGeometricAsianPut(strike, expiry, fixings)`: discretely monitored
  geometric Asians with Black-Scholes closed forms, usable as a `ControlVariate`
  for arithmetic Asians (≈ 1,000× variance reduction). The payoff checks that the
  path has `fixings` steps.

### Binomial trees
- `BinomialModel{C<:TreeConvention}`; custom `u`/`d` is the `CustomTree` convention
  (validated `0 < d < u`) instead of `Union{Float64, Nothing}` fields.
- `BinomialTree` is an immutable lattice of immutable `TreeNode{T}`s, built in one
  backward pass; European and American trees share one builder, and the exercise
  decision dispatches on `ExerciseStyle`.
- Trees price any terminal-payoff option, including cash-or-nothing binaries.
- Any `Real` step size `h` for `TreeParams`, `up_down_factors`,
  `risk_neutral_probability`.
- `nsteps`, `node`, `nodes`, `node_table`, `print_tree(io, ...)`, compact `show`.

### Stratified sampling
- `Stratified(; batches = 10)`: replicates are split into independent stratified
  batches and the standard error is computed from the batch means
  (`standard_error`). Treating stratified draws as independent overstated the
  error about 100-fold for a one-step European option. `reps` must be a multiple
  of `batches`.

### Tutorials
- All eight tutorials in `examples/` rewritten for the 0.2 API, with seeded RNGs;
  two new ones: `09_binomial_trees.jl` and `10_building_blocks.jl`.
- Corrected statements: doubling reps does not halve the standard error (4× does);
  antithetic doubles the path count; the Hull-style call is worth ≈ 4.73, not 5.18;
  stop-loss hedging error does not shrink with finer rebalancing, delta-hedging
  error falls like 1/√steps.

### Other
- Simulation memory: shocks are drawn into the path matrix itself, halving the
  memory of a simulation. `Simulation` accepts `reps = 1` (a single path);
  `MonteCarlo` requires `reps ≥ 2` for a standard error.
- `PricingModel` abstract type for `BlackScholes`, `BinomialModel`, `MonteCarlo`.
- Black-Scholes formulas share one `d1`/`d2` helper.

### Fixes (from the code review)
- Antithetic standard error used the correlated paths as if independent; odd path
  counts crashed with a `DimensionMismatch`.
- Risk-neutral paths drifted at `rate` instead of `rate - div`.
- The control variate was biased under jump diffusion, with a different control
  expiry, or with an American target.
- `StopLoss` silently mispriced puts; `DeltaHedge` only handled calls; hedging
  ignored dividend income (now rejected until modelled).
- Docstrings in `trees.jl` were detached from their definitions by blank lines.
- Package layout, explicit imports, `[compat]` (`julia = "1.10"`; the old
  `LinearAlgebra = "1.12.0"` bound required Julia 1.12), unused `YFinance` removed.
