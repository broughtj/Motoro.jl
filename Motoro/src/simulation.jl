## Draw methods

"""
    DrawMethod

Abstract type for how standard-normal shocks are drawn.

Concrete subtypes: [`PseudoRandom`](@ref), [`Stratified`](@ref)
"""
abstract type DrawMethod end

"""
    PseudoRandom <: DrawMethod

Standard pseudo-random normal draws via `randn`. Baseline draw method.
"""
struct PseudoRandom <: DrawMethod end

"""
    Stratified(; batches = 10) <: DrawMethod

Stratified sampling. The replicates are split into `batches` independent batches
of equal size. Within each batch, at each time step, `[0, 1]` is divided into one
equal stratum per replicate with one draw per stratum (shuffled), so every batch
covers the full distribution.

Stratified draws are deliberately not independent, so the usual standard error
would overstate the error, by two orders of magnitude for a one-step European
option. Instead the standard error is computed from the `batches` batch means,
which are independent. `reps` must be a multiple of `batches`, and at least 2
batches are needed.

Each step is stratified separately, so for multi-step paths the terminal value is
only weakly stratified; the reduction is largest with `steps = 1`.
"""
struct Stratified <: DrawMethod
    batches::Int

    function Stratified(batches::Integer)
        batches >= 2 || throw(ArgumentError("batches must be at least 2, got $batches"))
        return new(batches)
    end
end

Stratified(; batches::Integer=10) = Stratified(batches)

## Pairing methods

"""
    PairingMethod

Abstract type for how draws are grouped into independent replicates.

Concrete subtypes: [`NoPairing`](@ref), [`Antithetic`](@ref)
"""
abstract type PairingMethod end

"""
    NoPairing <: PairingMethod

Each path is its own independent replicate.
"""
struct NoPairing <: PairingMethod end

"""
    Antithetic <: PairingMethod

Antithetic variates. Each replicate is a pair of paths driven by shocks `z` and
`-z`; the two discounted values are averaged into one sample before the mean and
standard error are computed. A simulation with `reps` replicates therefore runs
`2 * reps` paths.
"""
struct Antithetic <: PairingMethod end

"""
    paths_per_replicate(pairing::PairingMethod) -> Int

Number of simulated paths that make up one independent replicate: 1 for
[`NoPairing`](@ref), 2 for [`Antithetic`](@ref).
"""
paths_per_replicate(::NoPairing) = 1
paths_per_replicate(::Antithetic) = 2

# Internal: complete a steps × n_paths shock matrix whose first `reps` columns are
# filled. Antithetic: column reps + k is the mirror of column k.
_mirror_pairs!(::NoPairing, shocks, reps) = shocks
function _mirror_pairs!(::Antithetic, shocks, reps)
    shocks[:, (reps + 1):(2 * reps)] .= .-view(shocks, :, 1:reps)
    return shocks
end

# Internal: turn per-path values into one value per independent replicate.
collapse_pairs(::NoPairing, values) = values
function collapse_pairs(::Antithetic, values)
    reps = length(values) ÷ 2
    return (view(values, 1:reps) .+ view(values, (reps + 1):(2 * reps))) ./ 2
end

"""
    VarianceReduction(draw, pairing)
    VarianceReduction(; draw = PseudoRandom(), pairing = NoPairing())

Combines a [`DrawMethod`](@ref) and a [`PairingMethod`](@ref).

# Examples
```julia
VarianceReduction()                                  # baseline
VarianceReduction(; pairing=Antithetic())            # antithetic variates
VarianceReduction(; draw=Stratified())               # stratified sampling
VarianceReduction(Stratified(), Antithetic())        # both combined
```
"""
struct VarianceReduction{D<:DrawMethod,P<:PairingMethod}
    draw::D
    pairing::P
end

function VarianceReduction(;
    draw::DrawMethod=PseudoRandom(), pairing::PairingMethod=NoPairing()
)
    return VarianceReduction(draw, pairing)
end

## Measures

"""
    Measure

Abstract type for the probability measure paths are simulated under. The measure
sets the drift of the price process.

Concrete subtypes: [`RiskNeutral`](@ref), [`RealWorld`](@ref)
"""
abstract type Measure end

"""
    RiskNeutral <: Measure

Risk-neutral (Q) measure: the price drifts at `rate - div`. Required for pricing by
discounted expected payoff.
"""
struct RiskNeutral <: Measure end

"""
    RealWorld(mu) <: Measure

Real-world (P) measure with expected return `mu`: the price drifts at `mu - div`.
Used to study hedging strategies and with [`StationaryBootstrap`](@ref).
"""
struct RealWorld <: Measure
    mu::Float64
end

"""
    drift(measure::Measure, data::MarketData)

Drift of the price process under `measure`: `rate - div` for [`RiskNeutral`](@ref),
`mu - div` for [`RealWorld`](@ref).
"""
drift(::RiskNeutral, data::MarketData) = data.rate - data.div
drift(measure::RealWorld, data::MarketData) = measure.mu - data.div

## Simulation

"""
    Simulation(steps, reps; method = VarianceReduction(),
               dynamics = GeometricBrownianMotion(), measure = RiskNeutral())

Everything needed to generate price paths: the time grid (`steps`), the number of
independent replicates (`reps`), the [`VarianceReduction`](@ref) method, the
[`AssetDynamics`](@ref) and the [`Measure`](@ref).

The number of simulated paths is `reps * paths_per_replicate(method.pairing)`; see
[`npaths`](@ref).

Invalid combinations are rejected when the simulation is built:
[`StationaryBootstrap`](@ref) needs [`RealWorld`](@ref) and no antithetic pairing,
and [`Stratified`](@ref) draws need `reps` to be a multiple of their `batches`.

# Examples
```julia
sim = Simulation(252, 10_000)
sim = Simulation(252, 10_000; method=VarianceReduction(; pairing=Antithetic()))
sim = Simulation(252, 10_000; dynamics=JumpDiffusion(3.0, -0.02, 0.05))
sim = Simulation(100, 5_000; measure=RealWorld(0.10))
```

See also: [`asset_paths`](@ref), [`MonteCarlo`](@ref)
"""
struct Simulation{V<:VarianceReduction,D<:AssetDynamics,M<:Measure}
    steps::Int
    reps::Int
    method::V
    dynamics::D
    measure::M

    function Simulation(
        steps::Integer, reps::Integer, method::V, dynamics::D, measure::M
    ) where {V<:VarianceReduction,D<:AssetDynamics,M<:Measure}
        steps >= 1 || throw(ArgumentError("steps must be at least 1, got $steps"))
        reps >= 1 || throw(ArgumentError("reps must be at least 1, got $reps"))
        _check_dynamics(dynamics, measure, method.pairing)
        _check_draws(method.draw, reps)
        return new{V,D,M}(steps, reps, method, dynamics, measure)
    end
end

function Simulation(
    steps::Integer,
    reps::Integer;
    method::VarianceReduction=VarianceReduction(),
    dynamics::AssetDynamics=GeometricBrownianMotion(),
    measure::Measure=RiskNeutral(),
)
    return Simulation(steps, reps, method, dynamics, measure)
end

"""
    npaths(simulation::Simulation) -> Int

Number of simulated paths: `reps * paths_per_replicate(method.pairing)`.
"""
npaths(sim::Simulation) = sim.reps * paths_per_replicate(sim.method.pairing)

# Internal: which dynamics, measure and pairing combinations are valid.
_check_dynamics(::AssetDynamics, ::Measure, ::PairingMethod) = nothing
function _check_dynamics(::StationaryBootstrap, ::RiskNeutral, ::PairingMethod)
    throw(ArgumentError(
        "StationaryBootstrap resamples historical (real-world) returns and cannot " *
        "be used under RiskNeutral; use measure = RealWorld(mu)",
    ))
end
function _check_dynamics(::StationaryBootstrap, ::RealWorld, ::Antithetic)
    throw(ArgumentError("Antithetic pairing is not supported with StationaryBootstrap"))
end

"""
    asset_paths(simulation::Simulation, data::MarketData, expiry;
                rng = Random.default_rng())

Simulate price paths from `data.spot` over `expiry` years.

# Returns
A `(steps + 1) × npaths(simulation)` matrix: **each column is one path** and each
row one time step, moving top to bottom: row 1 is the initial spot and row
`steps + 1` the terminal price. Julia stores matrices column by column, so each
path is contiguous in memory. With [`Antithetic`](@ref) pairing, columns `k` and
`reps + k` form a pair.

# Examples
```julia
data = MarketData(100.0, 0.05, 0.20, 0.0)
paths = asset_paths(Simulation(252, 1_000), data, 1.0)
size(paths)        # (253, 1000)
paths[:, 1]        # the first path
paths[end, :]      # terminal prices
```
"""
function asset_paths(
    sim::Simulation, data::MarketData, expiry::Real; rng::AbstractRNG=default_rng()
)
    return _simulate(rng, sim.dynamics, sim, data, drift(sim.measure, data), expiry)
end

# Internal: fill `shocks` (steps × n_paths) with standard-normal draws for the
# first `reps` columns and their antithetic mirrors, if any, for the rest.
function _fill_shocks!(rng::AbstractRNG, method::VarianceReduction, shocks, reps::Integer)
    _draws!(rng, method.draw, view(shocks, :, 1:reps))
    return _mirror_pairs!(method.pairing, shocks, reps)
end

_draws!(rng::AbstractRNG, ::PseudoRandom, shocks) = randn!(rng, shocks)

# Each time step (row) is stratified across the replicates (columns) of each batch.
function _draws!(rng::AbstractRNG, draw::Stratified, shocks)
    batch_size = size(shocks, 2) ÷ draw.batches
    for b in 1:(draw.batches), j in axes(shocks, 1)
        columns = ((b - 1) * batch_size + 1):(b * batch_size)
        shocks[j, columns] = _stratified_normals(rng, batch_size)
    end
    return shocks
end

# Internal: draw-method constraints on the number of replicates.
_check_draws(::DrawMethod, reps::Integer) = nothing
function _check_draws(draw::Stratified, reps::Integer)
    reps % draw.batches == 0 || throw(ArgumentError(
        "Stratified draws need reps to be a multiple of batches = $(draw.batches), " *
        "got reps = $reps",
    ))
    return nothing
end

"""
    standard_error(draw::DrawMethod, samples)

Standard error of the mean of independent-replicate `samples`. For
[`PseudoRandom`](@ref) draws it is `std(samples) / √n`. For [`Stratified`](@ref)
draws the samples within a batch are not independent, so it is computed from the
batch means: `std(batch_means) / √batches`.
"""
standard_error(::PseudoRandom, samples) = std(samples) / sqrt(length(samples))

function standard_error(draw::Stratified, samples)
    batch_size = length(samples) ÷ draw.batches
    batch_means = [
        mean(view(samples, ((b - 1) * batch_size + 1):(b * batch_size))) for
        b in 1:(draw.batches)
    ]
    return std(batch_means) / sqrt(draw.batches)
end

function _stratified_normals(rng::AbstractRNG, n::Integer)
    u = rand(rng, n)
    z = [quantile(Normal(), (i - 1 + u[i]) / n) for i in 1:n]
    return shuffle!(rng, z)
end

# Internal: a (steps + 1) × n_paths path matrix with row 1 set to `spot`, plus a
# steps × n_paths shock matrix. For floating-point paths the shocks are stored in
# rows 2:end of the path matrix itself (each one is read just before it is
# overwritten by the price), which halves the memory of a simulation.
function _paths_and_shocks(::Type{T}, spot, sim::Simulation) where {T}
    n_paths = npaths(sim)
    paths = Matrix{T}(undef, sim.steps + 1, n_paths)
    paths[1, :] .= spot
    shocks = _shock_storage(paths, sim.steps, n_paths)
    return paths, shocks
end

function _shock_storage(paths::Matrix{<:AbstractFloat}, steps, n_paths)
    return view(paths, 2:(steps + 1), :)
end
_shock_storage(::Matrix, steps, n_paths) = Matrix{Float64}(undef, steps, n_paths)

# The loops below run over paths in the outer loop and through time in the inner
# one: Julia stores matrices column by column, so each path (a column) is
# contiguous in memory and filled in one sweep.

# Geometric Brownian motion
function _simulate(
    rng::AbstractRNG, ::GeometricBrownianMotion, sim::Simulation, data::MarketData, mu,
    expiry,
)
    dt = expiry / sim.steps
    nudt = (mu - data.vol^2 / 2) * dt
    sidt = data.vol * sqrt(dt)
    T = typeof(data.spot * exp(nudt + sidt))
    paths, shocks = _paths_and_shocks(T, data.spot, sim)
    _fill_shocks!(rng, sim.method, shocks, sim.reps)
    return _gbm_paths!(paths, shocks, nudt, sidt)
end

function _gbm_paths!(paths, shocks, nudt, sidt)
    for col in axes(paths, 2), j in axes(shocks, 1)
        paths[j + 1, col] = paths[j, col] * exp(nudt + sidt * shocks[j, col])
    end
    return paths
end

# Merton (1976) jump diffusion. Diffusion shocks are drawn first, so equally seeded
# GBM and jump-diffusion simulations share the same Brownian shocks.
function _simulate(
    rng::AbstractRNG, jd::JumpDiffusion, sim::Simulation, data::MarketData, mu, expiry
)
    (; lambda, alpha_j, sigma_j) = jd
    dt = expiry / sim.steps
    mean_jump = exp(alpha_j) - 1
    nudt = (mu - lambda * mean_jump - data.vol^2 / 2) * dt
    sidt = data.vol * sqrt(dt)
    T = typeof(data.spot * exp(nudt + sidt))
    paths, shocks = _paths_and_shocks(T, data.spot, sim)
    _fill_shocks!(rng, sim.method, shocks, sim.reps)
    return _jump_paths!(rng, paths, shocks, nudt, sidt, Poisson(lambda * dt), jd)
end

function _jump_paths!(rng, paths, shocks, nudt, sidt, jump_counts, jd::JumpDiffusion)
    (; alpha_j, sigma_j) = jd
    for col in axes(paths, 2), j in axes(shocks, 1)
        m = rand(rng, jump_counts)
        log_jump = m * (alpha_j - sigma_j^2 / 2) + sigma_j * sqrt(m) * randn(rng)
        paths[j + 1, col] = paths[j, col] * exp(nudt + sidt * shocks[j, col] + log_jump)
    end
    return paths
end

# Stationary bootstrap (Politis & Romano 1994): one historical return per step.
function _simulate(
    rng::AbstractRNG, bs::StationaryBootstrap, sim::Simulation, data::MarketData, mu,
    expiry,
)
    (; steps, reps) = sim
    returns = bs.data.returns
    n_hist = length(returns)
    p = 1 / bs.mean_block_length
    indices = Vector{Int}(undef, steps)
    u = Vector{Float64}(undef, steps)
    paths = Matrix{Float64}(undef, steps + 1, reps)
    paths[1, :] .= data.spot
    for col in 1:reps
        rand!(rng, indices, 1:n_hist)
        rand!(rng, u)
        stationary_bootstrap_indices!(indices, u, p, n_hist)
        for j in 1:steps
            paths[j + 1, col] = paths[j, col] * exp(returns[indices[j]])
        end
    end
    return paths
end

"""
    stationary_bootstrap_indices!(indices, u, p, n_hist)

Turn independent draws into stationary-bootstrap indices, in place.

`indices` starts as uniform draws from `1:n_hist` (one candidate block start per
step) and `u` as standard uniforms of the same length. At each step after the
first, the current block continues (`indices[i] = indices[i - 1] + 1`, wrapping
from `n_hist` back to 1) with probability `1 - p`, or a new block starts at the
pre-drawn index with probability `p = 1 / mean_block_length`.

Wrapping uses `n_hist`, the length of the history, not the number of steps.
"""
function stationary_bootstrap_indices!(
    indices::AbstractVector{<:Integer}, u::AbstractVector{<:Real}, p::Real, n_hist::Integer
)
    for i in 2:length(indices)
        if u[i] > p
            indices[i] = indices[i - 1] == n_hist ? 1 : indices[i - 1] + 1
        end
    end
    return indices
end
