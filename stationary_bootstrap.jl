# Standalone version of the stationary bootstrap index step. The package version
# is `Motoro.stationary_bootstrap_indices!`, used by `StationaryBootstrap` paths.

"""
    stationary_bootstrap_sample!(indices, u, p, n_hist)

Generate indices for sampling from the stationary bootstrap (in-place).

# Arguments
- `indices::Vector{Int}`: Initial draw indices in the range `1:n_hist` (1-based), one
  per simulated step.
- `u::Vector{Float64}`: Standard uniform draws, same length as `indices`.
- `p::Float64`: Probability that a new block starts. Equal to `1 / mean_block_length`.
- `n_hist::Int`: Length of the historical return series. A block that runs past the
  last observation wraps around to the first one.

# Returns
The modified `indices` vector.
"""
function stationary_bootstrap_sample!(
    indices::Vector{Int}, u::Vector{Float64}, p::Float64, n_hist::Int
)
    for i in 2:length(indices)
        if u[i] > p
            indices[i] = indices[i - 1] == n_hist ? 1 : indices[i - 1] + 1
        end
    end
    return indices
end
