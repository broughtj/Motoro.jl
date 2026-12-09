"""
    Motoro

Option pricing engine: closed-form (Black-Scholes-Merton), binomial trees (CRR,
forward, lognormal, custom) and Monte Carlo pricing for vanilla and exotic options.

The whole API is `price(option, model, data)`, where `model` is a
[`BlackScholes`](@ref), a [`BinomialModel`](@ref) or a [`MonteCarlo`](@ref) model.
"""
module Motoro

# Explicit imports: no name enters the module by accident. In particular
# `Distributions.Binomial` is not imported.
using DelimitedFiles: readdlm
using Distributions: Normal, Poisson, cdf, quantile
using Random: AbstractRNG, default_rng, rand!, randn!, shuffle!
using Statistics: cov, mean, std, var

# Load order matters: each file only uses names defined in the files before it.
include("data.jl")             # MarketData
include("results.jl")          # PricingModel, PricingResult
include("options.jl")          # AbstractOption, vanilla options, traits
include("exotic.jl")           # binary, lookback and Asian options
include("trees.jl")            # TreeConvention, TreeParams
include("binomial.jl")         # BinomialModel, BinomialTree
include("analytical.jl")       # BlackScholes
include("historical.jl")       # HistoricalData
include("dynamics.jl")         # AssetDynamics
include("simulation.jl")       # VarianceReduction, Measure, Simulation, asset_paths
include("montecarlo.jl")       # PathValuation, Estimator, MonteCarlo, price
include("hedging.jl")          # HedgeStrategy, HedgedMonteCarlo
include("control_variate.jl")  # ControlVariate, ControlVariateMonteCarlo

# Market data and results
export MarketData
export PricingModel, PricingResult, AnalyticResult, SimulationResult

# Options and traits
export AbstractOption, VanillaOption, EuropeanOption, AmericanOption
export EuropeanCall, EuropeanPut, AmericanCall, AmericanPut
export ExoticOption, BinaryOption, LookbackOption
export ArithmeticAsianOption, GeometricAsianOption
export CashOrNothingCall, CashOrNothingPut
export FloatingStrikeLookbackCall, FloatingStrikeLookbackPut
export FloatingPriceLookbackCall, FloatingPriceLookbackPut
export FloatingStrikeArithmeticAsianCall, FloatingStrikeArithmeticAsianPut
export FloatingPriceArithmeticAsianCall, FloatingPriceArithmeticAsianPut
export FloatingPriceGeometricAsianCall, FloatingPriceGeometricAsianPut
export payoff, path_payoff
export PayoffStyle, TerminalPayoff, PathDependentPayoff
export ExerciseStyle, EuropeanExercise, AmericanExercise

# Primary API
export price, delta

# Black-Scholes
export BlackScholes

# Binomial trees
export TreeConvention, CRRTree, ForwardTree, LognormalTree, CustomTree
export TreeParams, up_down_factors, risk_neutral_probability
export BinomialModel, BinomialTree, TreeNode
export nsteps, node, nodes, node_table, print_tree, bond_position

# Simulation
export HistoricalData, log_returns
export AssetDynamics, GeometricBrownianMotion, JumpDiffusion, StationaryBootstrap
export DrawMethod, PseudoRandom, Stratified, standard_error
export PairingMethod, NoPairing, Antithetic, paths_per_replicate
export VarianceReduction
export Measure, RiskNeutral, RealWorld, drift
export Simulation, npaths, asset_paths, stationary_bootstrap_indices!

# Monte Carlo
export PathValuation, DiscountedPayoff, path_values
export Estimator, SampleMean, estimate
export MonteCarlo, RiskNeutralMonteCarlo
export HedgeStrategy, StopLoss, DeltaHedge, HedgedMonteCarlo
export BetaMethod, FixedBeta, OptimalBeta, ControlVariate, ControlVariateMonteCarlo

end # module Motoro
