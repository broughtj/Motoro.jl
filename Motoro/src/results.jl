"""
    PricingModel

Abstract type for every pricing model passed to [`price`](@ref).

Concrete subtypes: [`BlackScholes`](@ref), [`BinomialModel`](@ref), [`MonteCarlo`](@ref)
"""
abstract type PricingModel end

"""
    PricingResult

Abstract type for option pricing results. Every `price` method returns one.

See also: [`AnalyticResult`](@ref), [`SimulationResult`](@ref)
"""
abstract type PricingResult end

"""
    AnalyticResult(price)

Result from an analytic pricing model (e.g., [`BlackScholes`](@ref),
[`BinomialModel`](@ref)).

# Fields
- `price`: Option price
"""
struct AnalyticResult{T<:Real} <: PricingResult
    price::T
end

"""
    SimulationResult(price, se, n_samples, n_paths)

Result from a simulation-based pricing model ([`MonteCarlo`](@ref)).

# Fields
- `price`: Estimated option price (mean of the independent samples)
- `se`: Standard error of the estimate: standard deviation of the independent
  samples divided by `√n_samples`
- `n_samples::Int`: Number of independent samples (replicates)
- `n_paths::Int`: Number of simulated paths. With [`Antithetic`](@ref) pairing each
  sample averages two paths, so `n_paths == 2 * n_samples`. Compare variance
  reduction methods at equal `n_paths`, since that is the simulation cost.
"""
struct SimulationResult{T<:Real} <: PricingResult
    price::T
    se::T
    n_samples::Int
    n_paths::Int
end

function SimulationResult(price::Real, se::Real, n_samples::Integer, n_paths::Integer)
    p, s = promote(price, se)
    return SimulationResult{typeof(p)}(p, s, n_samples, n_paths)
end

function Base.show(io::IO, ::MIME"text/plain", result::SimulationResult)
    print(io, "SimulationResult: ", result.price, " ± ", result.se, " (standard error; ")
    print(io, result.n_samples, " samples from ", result.n_paths, " paths)")
    return nothing
end
