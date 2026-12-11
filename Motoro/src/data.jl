"""
    MarketData(spot, rate, vol, div = 0)

Market parameters for option pricing.

Arguments may be any `Real`s; they are converted to floating point and promoted to a
common type, so `MarketData(100, 0.05, 0.2, 0)` works. Any `Real` element type is
kept (e.g. `ForwardDiff.Dual`), which allows automatic differentiation of prices.

# Fields
- `spot::T`: Current spot price of the underlying asset (must be positive)
- `rate::T`: Risk-free interest rate (annualized, as decimal, e.g., 0.05 for 5%)
- `vol::T`: Volatility (annualized standard deviation, as decimal; must be non-negative)
- `div::T`: Continuous dividend yield (annualized, as decimal; use 0.0 for
  non-dividend paying assets)

# Examples
```julia
# Non-dividend paying stock
data = MarketData(100.0, 0.05, 0.2, 0.0)

# Stock with 2% dividend yield
data = MarketData(100.0, 0.05, 0.2, 0.02)

# Integers and mixed types are promoted
data = MarketData(100, 0.05, 0.2)
```
"""
struct MarketData{T<:Real}
    spot::T
    rate::T
    vol::T
    div::T

    function MarketData{T}(spot, rate, vol, div) where {T<:Real}
        spot > 0 || throw(DomainError(spot, "spot must be positive"))
        vol >= 0 || throw(DomainError(vol, "vol must be non-negative"))
        return new{T}(spot, rate, vol, div)
    end
end

function MarketData(spot::Real, rate::Real, vol::Real, div::Real = 0)
    args = promote(float(spot), float(rate), float(vol), float(div))
    return MarketData{eltype(args)}(args...)
end
