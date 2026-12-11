"""
    TreeConvention

Abstract type for the parameterization of a binomial tree: how the up factor `u`,
the down factor `d` and the risk-neutral probability p* are chosen for a step of
length `h`.

Concrete subtypes: [`CRRTree`](@ref), [`ForwardTree`](@ref), [`LognormalTree`](@ref),
[`CustomTree`](@ref)

See also: [`BinomialModel`](@ref), [`TreeParams`](@ref)
"""
abstract type TreeConvention end

"""
    CRRTree <: TreeConvention

Cox-Ross-Rubinstein tree:

- u = exp(σ√h)
- d = exp(-σ√h)
- p* = (exp((r-δ)h) - d) / (u - d)
"""
struct CRRTree <: TreeConvention end

"""
    ForwardTree <: TreeConvention

Forward tree (McDonald's convention):

- u = exp((r-δ)h + σ√h)
- d = exp((r-δ)h - σ√h)
- p* = 1 / (1 + exp(σ√h))
"""
struct ForwardTree <: TreeConvention end

"""
    LognormalTree <: TreeConvention

Lognormal (Jarrow-Rudd) tree:

- u = exp((r-δ-σ²/2)h + σ√h)
- d = exp((r-δ-σ²/2)h - σ√h)
- p* = (exp(σ²h/2) - exp(-σ√h)) / (exp(σ√h) - exp(-σ√h))
"""
struct LognormalTree <: TreeConvention end

"""
    CustomTree(u, d) <: TreeConvention

Tree with user-supplied per-step factors `u` and `d` (requires `0 < d < u`), priced
with the general p* = (exp((r-δ)h) - d) / (u - d).

# Examples
```julia
data = MarketData(41.0, 0.08, 0.30, 0.0)
price(EuropeanCall(40.0, 1.0), BinomialModel(1, CustomTree(1.3, 0.8)), data)
```
"""
struct CustomTree <: TreeConvention
    u::Float64
    d::Float64

    function CustomTree(u::Real, d::Real)
        0 < d < u || throw(ArgumentError("need 0 < d < u, got u = $u, d = $d"))
        return new(u, d)
    end
end

"""
    up_down_factors(convention::TreeConvention, data::MarketData, h) -> (u, d)

Up and down factors for one step of length `h`.

- [`CRRTree`](@ref): u = e^{σ√h}, d = e^{-σ√h}
- [`ForwardTree`](@ref): u = e^{(r-δ)h + σ√h}, d = e^{(r-δ)h - σ√h}
- [`LognormalTree`](@ref): u = e^{(r-δ-σ²/2)h + σ√h}, d = e^{(r-δ-σ²/2)h - σ√h}
- [`CustomTree`](@ref): the supplied u and d

# Examples
```julia
data = MarketData(41.0, 0.08, 0.30, 0.0)
up_down_factors(ForwardTree(), data, 1 / 3)
```
"""
function up_down_factors(::CRRTree, data::MarketData, h::Real)
    move = data.vol * sqrt(h)
    return exp(move), exp(-move)
end

function up_down_factors(::ForwardTree, data::MarketData, h::Real)
    (; rate, vol, div) = data
    drift = (rate - div) * h
    move = vol * sqrt(h)
    return exp(drift + move), exp(drift - move)
end

function up_down_factors(::LognormalTree, data::MarketData, h::Real)
    (; rate, vol, div) = data
    drift = (rate - div - vol^2 / 2) * h
    move = vol * sqrt(h)
    return exp(drift + move), exp(drift - move)
end

up_down_factors(convention::CustomTree, ::MarketData, ::Real) = (convention.u, convention.d)

"""
    risk_neutral_probability(convention::TreeConvention, data::MarketData, h)
    risk_neutral_probability(u, d, data::MarketData, h)

Risk-neutral probability p* of an up move.

The general formula is p* = (e^{(r-δ)h} - d) / (u - d). The forward and lognormal
trees build the drift into u and d, so r and δ cancel and p* depends only on σ√h:

- [`ForwardTree`](@ref): p* = 1 / (1 + e^{σ√h})
- [`LognormalTree`](@ref): p* = (e^{σ²h/2} - e^{-σ√h}) / (e^{σ√h} - e^{-σ√h})

# Examples
```julia
data = MarketData(41.0, 0.08, 0.30, 0.0)
risk_neutral_probability(ForwardTree(), data, 1.0)  # ≈ 0.4256
```
"""
function risk_neutral_probability(u::Real, d::Real, data::MarketData, h::Real)
    return (exp((data.rate - data.div) * h) - d) / (u - d)
end

function risk_neutral_probability(convention::TreeConvention, data::MarketData, h::Real)
    u, d = up_down_factors(convention, data, h)
    return risk_neutral_probability(u, d, data, h)
end

risk_neutral_probability(::ForwardTree, data::MarketData, h::Real) =
    1 / (1 + exp(data.vol * sqrt(h)))

function risk_neutral_probability(::LognormalTree, data::MarketData, h::Real)
    move = data.vol * sqrt(h)
    return (exp(data.vol^2 * h / 2) - exp(-move)) / (exp(move) - exp(-move))
end

"""
    TreeParams(convention::TreeConvention, data::MarketData, h)

Per-step parameters of a binomial tree: up factor `u`, down factor `d`, risk-neutral
up probability `pu` (p*) and down probability `pd` (1 - p*).

Throws an `ArgumentError` unless 0 < p* < 1, i.e. d < e^{(r-δ)h} < u; otherwise
the tree admits arbitrage.

# Examples
```julia
data = MarketData(41.0, 0.08, 0.30, 0.0)
TreeParams(CRRTree(), data, 1 / 100)
TreeParams(ForwardTree(), data, 1 / 3)
```
"""
struct TreeParams{T<:Real}
    u::T
    d::T
    pu::T
    pd::T
end

function TreeParams(convention::TreeConvention, data::MarketData, h::Real)
    u, d = up_down_factors(convention, data, h)
    pu = risk_neutral_probability(convention, data, h)
    0 < pu < 1 || throw(
        ArgumentError("no arbitrage-free p* exists (p* = $pu); need d < e^((r-δ)h) < u"),
    )
    u, d, pu = promote(u, d, pu)
    return TreeParams{typeof(u)}(u, d, pu, 1 - pu)
end
