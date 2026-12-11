# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository layout

The Julia package lives in `Motoro/`. The root holds repository files, teaching scripts (`jumps.jl`, `stationary_bootstrap.jl`) and an optional `Manifest.toml` for top-level script use. Note that `.gitignore` excludes `Manifest*.toml` everywhere, so a root manifest is not committed unless that rule is narrowed to `Motoro/Manifest*.toml`.

```
Motoro/
  Project.toml
  src/
    Motoro.jl          # Module entry point, imports and all exports
    data.jl            # MarketData
    results.jl         # PricingModel, PricingResult, AnalyticResult, SimulationResult
    options.jl         # AbstractOption, vanilla options, payoff, PayoffStyle/ExerciseStyle traits
    exotic.jl          # Exotic options (Binary, Lookback, Asian) and their traits
    trees.jl           # TreeConvention (CRR/Forward/Lognormal/Custom), TreeParams
    binomial.jl        # BinomialModel, BinomialTree, TreeNode, tree queries
    analytical.jl      # BlackScholes price/delta
    historical.jl      # HistoricalData, log_returns
    dynamics.jl        # AssetDynamics: GeometricBrownianMotion, JumpDiffusion, StationaryBootstrap
    simulation.jl      # DrawMethod, PairingMethod, VarianceReduction, Measure, Simulation, asset_paths
    montecarlo.jl      # PathValuation, Estimator, MonteCarlo, price, RiskNeutralMonteCarlo
    hedging.jl         # HedgeStrategy (StopLoss, DeltaHedge), HedgedMonteCarlo
    control_variate.jl # BetaMethod, ControlVariate estimator, ControlVariateMonteCarlo
  examples/            # numbered tutorials (01_basic_pricing.jl …), README.md index,
                       # data/SPY_close.csv; each activates the package env itself
  test/
    runtests.jl        # includes the files below
    mcdonald_ch09.jl   # parity / no-arbitrage exercises (arithmetic only)
    mcdonald_ch10.jl   # binomial trees through Motoro
    mcdonald_ch11.jl
    engine.jl          # Black-Scholes, Monte Carlo, variance reduction, hedging
```

Include order in `Motoro.jl` is load-order dependent; each file only uses names from the files before it (e.g. `options` before `binomial`, `dynamics` before `simulation`, `analytical` before `hedging` and `control_variate`).

Instructor-only scripts (`hedge_comparison.jl`, `convergence.jl`, `exam_q3.jl`) sit in `Motoro/` but are not part of the package. They need updating for the 0.2 API (see `Motoro/CHANGELOG.md`).

## Common commands

All commands run from `Motoro/` with the package environment active.

```julia
using Pkg; Pkg.activate(".")
using Motoro

# Quick sanity check after changes
data = MarketData(100.0, 0.05, 0.2, 0.0)
call = EuropeanCall(100.0, 1.0)
price(call, BlackScholes(), data)
price(call, RiskNeutralMonteCarlo(100, 10_000), data)

# Run the test suite
Pkg.test()

# Format (BlueStyle, from .JuliaFormatter.toml at the repository root)
using JuliaFormatter; format("..")

# Add a dependency
Pkg.add("PackageName")   # never edit [deps] in Project.toml by hand
```

## Branch structure

- `main` — student-facing. Vanilla options, exotic options, `RiskNeutralMonteCarlo`, `StopLoss`, BSM/Binomial pricing. Still uses the older two-file layout (`options.jl` + `models.jl`).
- `instructor` — extends `main` with `DeltaHedge`, `ControlVariateMonteCarlo`, and teaching scripts. Uses the split-file layout described above. Not merged to main intentionally.

## Architecture

### The one API

`price(option, model, data)` for every model; it always returns a `PricingResult` (`AnalyticResult` or `SimulationResult`), never a raw number. `model` is a `PricingModel`: `BlackScholes()`, `BinomialModel(...)` or a `MonteCarlo` model.

### Type hierarchies

```
AbstractOption
├── VanillaOption
│   ├── EuropeanOption → EuropeanCall, EuropeanPut
│   └── AmericanOption → AmericanCall, AmericanPut
└── ExoticOption
    ├── BinaryOption          → CashOrNothingCall, CashOrNothingPut
    ├── LookbackOption        → FloatingStrike{Call,Put}, FloatingPrice{Call,Put}
    ├── ArithmeticAsianOption → FloatingStrike{Call,Put}, FloatingPrice{Call,Put}
    └── GeometricAsianOption  → FloatingPrice{Call,Put}(strike, expiry, fixings)

PricingModel → BlackScholes, BinomialModel{C<:TreeConvention}, MonteCarlo{S,V,E}
TreeConvention → CRRTree, ForwardTree, LognormalTree, CustomTree(u, d)
AssetDynamics → GeometricBrownianMotion, JumpDiffusion, StationaryBootstrap
Measure → RiskNeutral, RealWorld(mu)
PathValuation → DiscountedPayoff, HedgeStrategy → StopLoss, DeltaHedge
Estimator → SampleMean, ControlVariate{O,B}
PricingResult → AnalyticResult(price), SimulationResult(price, se, n_samples, n_paths)
```

### Traits (orthogonal to the option hierarchy)

- `PayoffStyle(option)`: `TerminalPayoff()` (vanilla, binary) → `payoff(option, spot)`; `PathDependentPayoff()` (lookback, Asian, the `ExoticOption` default) → `payoff(option, path)`. `path_payoff(option, path)` dispatches on it. **Do not branch on `BinaryOption` vs `ExoticOption` anywhere else; declare the trait.**
- `ExerciseStyle(option)`: `AmericanExercise()` for `AmericanOption`, `EuropeanExercise()` otherwise. The binomial tree uses it for the early-exercise decision; Monte Carlo rejects `AmericanExercise`.

Geometric Asians carry `fixings` (averaging dates after today) because their closed form depends on it; their payoff throws if a path has a different number of steps, so a mismatched control variate cannot silently bias a price.

### Binomial trees

`BinomialModel(steps, convention = CRRTree())`. Build once with `tree = BinomialTree(option, model, data)`, then query: `price(tree; step, ups)`, `delta(tree; ...)`, `bond_position(tree; ...)`, `tree[step, ups]` / `node(tree, step, ups)` (zero-based, textbook notation), `nodes(tree)`, `node_table(tree)`, `print_tree(tree, :value)`. `price(option, model, data)` is the root-price convenience. Trees price any `TerminalPayoff` option (including binaries); path-dependent options throw.

### Monte Carlo = Simulation + PathValuation + Estimator

`MonteCarlo(simulation, valuation, estimator)`:

1. `Simulation(steps, reps; method, dynamics, measure)` generates paths. `asset_paths(sim, data, expiry; rng)` returns a `(steps + 1) × npaths` matrix, **one column per path** (Julia is column-major, so each path is contiguous). Simulation loops run paths outer, time inner. Drift comes from the measure (`drift(measure, data)`).
2. `path_values(valuation, option, paths, sim, data)` values each path.
3. `collapse_pairs(pairing, values)` turns paths into independent samples (antithetic pairs are averaged). **Every estimator works on these samples only**, so standard errors are always correct.
4. `estimate(estimator, samples, option, paths, model, data)` returns the `SimulationResult`.

`reps` is the number of independent replicates; with `Antithetic` each replicate is two paths (`npaths == 2 * reps`). Standard errors go through `standard_error(draw, samples)`: plain for `PseudoRandom`, batch means for `Stratified` (whose draws are not independent). Any new draw method that correlates replicates needs its own `standard_error` method.

Convenience constructors: `RiskNeutralMonteCarlo(steps, reps; method, dynamics)`, `HedgedMonteCarlo(steps, reps, strategy, measure; method, dynamics)`, `ControlVariateMonteCarlo(steps, reps, control; method)`.

Invalid combinations are rejected by dispatch at construction (`_check_dynamics`, `_check_measure`, `_check_estimator`) or before simulating (`_check_supported`, `_check_estimator_option`): e.g. `DiscountedPayoff` needs `RiskNeutral`; `ControlVariate` needs `DiscountedPayoff` + `GeometricBrownianMotion`; `StationaryBootstrap` needs `RealWorld` and no antithetic pairing; `StopLoss` is calls only; hedging needs `div = 0`.

Every Monte Carlo `price` takes `rng::AbstractRNG = Random.default_rng()`; tests always pass a seeded `Xoshiro`.

### Extending

- **New option**: struct + `payoff` in `options.jl` / `exotic.jl`; declare `PayoffStyle` if it is a terminal-payoff exotic; add `price(::NewOption, ::BlackScholes, ::MarketData)` if a closed form exists; export.
- **New dynamics**: subtype `AssetDynamics` in `dynamics.jl`; add `_simulate(rng, ::NewDynamics, sim, data, drift, expiry)` in `simulation.jl` returning `(steps + 1) × npaths`; add `_check_dynamics` methods for unsupported measures or pairings.
- **New hedge or path valuation**: subtype `PathValuation` (or `HedgeStrategy`); add `path_values` and `_check_supported` methods.
- **New estimator**: subtype `Estimator`; add `estimate` and, if needed, `_check_estimator` / `_check_estimator_option`.

## Code style

All source files follow [BlueStyle](https://github.com/JuliaDiff/BlueStyle) (`.JuliaFormatter.toml`: `style = "blue"`). Key rules to enforce on every change:

- **Line length**: 92-character limit. Split long lines at operators or with an intermediate variable.
- **No alignment padding**: do not add spaces to vertically align `=`, `::`, or argument lists across lines.
- **Short-form functions**: use `f(x) = ...` for single-expression methods; `function ... end` only when the body spans multiple lines.
- **Operators**: use `&&` / `||`, never `&` / `|` for boolean logic.
- **Arithmetic spacing**: spaces around binary operators (`j - 1`, `steps + 1`), not `j-1`.
- **Range literals**: parenthesise non-trivial endpoints — `2:(steps + 1)`, not `2:steps+1`.
- **Variable names**: ASCII only — no Greek letters (`beta` not `β`, `tau` not `τ`, `delta_t` not `Δ`). Greek is fine in docstrings and comments.
- **Errors**: throw typed exceptions (`ArgumentError`, `DomainError`), never `error("...")`.
- **Example scripts**: wrap every `for` loop in a `let` block to avoid Julia soft-scope warnings when the file is `include`d from the REPL.
- **Tutorials** (`examples/`): every error a tutorial shows on purpose is caught with `try`/`catch` and printed as `Expected error: …`; any other error is a bug. CI runs every tutorial (`examples` job). Pass a seeded `rng=Xoshiro(n)` to every simulation; compare variance reduction methods at equal `n_paths`; keep comment values (`# ≈ 10.4506`) in sync with the code. When the API changes, update the tutorials in the same change.

### Parametric structs and constructors

All option structs are parametric `{T<:AbstractFloat}`. When defining convenience constructors (e.g. a 2-argument version that fills in a default), call the inner constructor explicitly (`StructName{T}(...)`) rather than the outer one to avoid method overwrite warnings during precompilation. `Base.broadcastable` is defined once on `AbstractOption`, so new option types broadcast automatically.
