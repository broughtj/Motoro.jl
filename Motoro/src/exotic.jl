"""
    ExoticOption <: AbstractOption

Abstract base type for all exotic option contracts.

See also: [`BinaryOption`](@ref), [`LookbackOption`](@ref), [`ArithmeticAsianOption`](@ref)
"""
abstract type ExoticOption <: AbstractOption end

# Exotic payoffs are path-dependent unless a subtype says otherwise.
PayoffStyle(::Type{<:ExoticOption}) = PathDependentPayoff()

"""
    BinaryOption <: ExoticOption

Abstract type for binary (digital) options whose payoff is a fixed cash amount
contingent on the terminal asset price relative to the strike.

Unlike [`LookbackOption`](@ref) and [`ArithmeticAsianOption`](@ref), binary option
payoffs depend only on the terminal spot price, not the full path.

See also: [`CashOrNothingCall`](@ref), [`CashOrNothingPut`](@ref)
"""
abstract type BinaryOption <: ExoticOption end

# Binary payoffs depend only on the terminal spot.
PayoffStyle(::Type{<:BinaryOption}) = TerminalPayoff()

"""
    CashOrNothingCall(strike, expiry, cash)

A cash-or-nothing call that pays a fixed amount `cash` if the asset price
finishes above `strike` at expiration, and zero otherwise.

# Fields
- `strike::AbstractFloat`: Strike price
- `expiry::AbstractFloat`: Time to expiration in years
- `cash::AbstractFloat`: Fixed payout if the option finishes in the money (default: 1.0)

# Payoff
`cash  if  S_T > K,  else  0`

# Examples
```julia
opt = CashOrNothingCall(100.0, 1.0, 1.0)   # pays \$1 if S_T > 100
```

See also: [`CashOrNothingPut`](@ref), [`payoff`](@ref)
"""
struct CashOrNothingCall{T<:AbstractFloat} <: BinaryOption
    strike::T
    expiry::T
    cash::T
end

CashOrNothingCall(strike::T, expiry::T) where {T<:AbstractFloat} =
    CashOrNothingCall{T}(strike, expiry, one(T))

CashOrNothingCall(strike::Real, expiry::Real, cash::Real) =
    CashOrNothingCall(promote(float(strike), float(expiry), float(cash))...)
CashOrNothingCall(strike::Real, expiry::Real) = CashOrNothingCall(strike, expiry, 1.0)

"""
    CashOrNothingPut(strike, expiry, cash)

A cash-or-nothing put that pays a fixed amount `cash` if the asset price
finishes below `strike` at expiration, and zero otherwise.

# Fields
- `strike::AbstractFloat`: Strike price
- `expiry::AbstractFloat`: Time to expiration in years
- `cash::AbstractFloat`: Fixed payout if the option finishes in the money (default: 1.0)

# Payoff
`cash  if  S_T < K,  else  0`

# Examples
```julia
opt = CashOrNothingPut(100.0, 1.0, 1.0)   # pays \$1 if S_T < 100
```

See also: [`CashOrNothingCall`](@ref), [`payoff`](@ref)
"""
struct CashOrNothingPut{T<:AbstractFloat} <: BinaryOption
    strike::T
    expiry::T
    cash::T
end

CashOrNothingPut(strike::T, expiry::T) where {T<:AbstractFloat} =
    CashOrNothingPut{T}(strike, expiry, one(T))

CashOrNothingPut(strike::Real, expiry::Real, cash::Real) =
    CashOrNothingPut(promote(float(strike), float(expiry), float(cash))...)
CashOrNothingPut(strike::Real, expiry::Real) = CashOrNothingPut(strike, expiry, 1.0)

"""
    payoff(option::BinaryOption, spot)

Compute the payoff of a binary option at a given terminal spot price.

# Returns
- `CashOrNothingCall`: `option.cash` if `spot > option.strike`, else `0.0`
- `CashOrNothingPut`:  `option.cash` if `spot < option.strike`, else `0.0`
"""
payoff(option::CashOrNothingCall, spot) =
    spot > option.strike ? option.cash : zero(option.cash)

payoff(option::CashOrNothingPut, spot) =
    spot < option.strike ? option.cash : zero(option.cash)


"""
    LookbackOption <: ExoticOption

Abstract type for lookback options, whose payoff depends on the extremum
(maximum or minimum) of the asset price over the life of the contract.

See also: [`FloatingStrikeLookbackCall`](@ref), [`FloatingStrikeLookbackPut`](@ref),
[`FloatingPriceLookbackCall`](@ref), [`FloatingPriceLookbackPut`](@ref)
"""
abstract type LookbackOption <: ExoticOption end

"""
    ArithmeticAsianOption <: ExoticOption

Abstract type for arithmetic Asian options, whose payoff depends on the arithmetic
mean of the asset price over the life of the contract.

See also: [`FloatingStrikeArithmeticAsianCall`](@ref),
[`FloatingStrikeArithmeticAsianPut`](@ref), [`FloatingPriceArithmeticAsianCall`](@ref),
[`FloatingPriceArithmeticAsianPut`](@ref)
"""
abstract type ArithmeticAsianOption <: ExoticOption end


## Lookback Options

"""
    FloatingStrikeLookbackCall(expiry)

A lookback call with a floating strike equal to the minimum asset price over the
life of the option. At expiration the holder effectively buys at the lowest observed price.

# Fields
- `expiry::AbstractFloat`: Time to expiration in years

# Payoff
`S_T - S_min`  (always non-negative; no `max` needed)

# Examples
```julia
opt = FloatingStrikeLookbackCall(1.0)
```

See also: [`FloatingStrikeLookbackPut`](@ref), [`payoff`](@ref)
"""
struct FloatingStrikeLookbackCall{T<:AbstractFloat} <: LookbackOption
    expiry::T
end

FloatingStrikeLookbackCall(expiry::Real) = FloatingStrikeLookbackCall(float(expiry))

"""
    FloatingStrikeLookbackPut(expiry)

A lookback put with a floating strike equal to the maximum asset price over the
life of the option. At expiration the holder effectively sells at the highest
observed price.

# Fields
- `expiry::AbstractFloat`: Time to expiration in years

# Payoff
`S_max - S_T`  (always non-negative; no `max` needed)

# Examples
```julia
opt = FloatingStrikeLookbackPut(1.0)
```

See also: [`FloatingStrikeLookbackCall`](@ref), [`payoff`](@ref)
"""
struct FloatingStrikeLookbackPut{T<:AbstractFloat} <: LookbackOption
    expiry::T
end

FloatingStrikeLookbackPut(expiry::Real) = FloatingStrikeLookbackPut(float(expiry))

"""
    FloatingPriceLookbackCall(strike, expiry)

A lookback call with a fixed strike and a floating price equal to the maximum asset
price over the life of the option.

# Fields
- `strike::AbstractFloat`: Fixed strike price
- `expiry::AbstractFloat`: Time to expiration in years

# Payoff
`max(0, S_max - K)`

# Examples
```julia
opt = FloatingPriceLookbackCall(100.0, 1.0)
```

See also: [`FloatingPriceLookbackPut`](@ref), [`payoff`](@ref)
"""
struct FloatingPriceLookbackCall{T<:AbstractFloat} <: LookbackOption
    strike::T
    expiry::T
end

FloatingPriceLookbackCall(strike::Real, expiry::Real) =
    FloatingPriceLookbackCall(promote(float(strike), float(expiry))...)

"""
    FloatingPriceLookbackPut(strike, expiry)

A lookback put with a fixed strike and a floating price equal to the minimum asset
price over the life of the option.

# Fields
- `strike::AbstractFloat`: Fixed strike price
- `expiry::AbstractFloat`: Time to expiration in years

# Payoff
`max(0, K - S_min)`

# Examples
```julia
opt = FloatingPriceLookbackPut(100.0, 1.0)
```

See also: [`FloatingPriceLookbackCall`](@ref), [`payoff`](@ref)
"""
struct FloatingPriceLookbackPut{T<:AbstractFloat} <: LookbackOption
    strike::T
    expiry::T
end

FloatingPriceLookbackPut(strike::Real, expiry::Real) =
    FloatingPriceLookbackPut(promote(float(strike), float(expiry))...)

"""
    payoff(option::LookbackOption, path)

Compute the payoff of a lookback option from a simulated asset price path.

# Arguments
- `option::LookbackOption`: The lookback option contract
- `path`: Vector of asset prices along one simulated path (first element is spot at
  inception)

# Returns
- `FloatingStrikeLookbackCall`: `S_T - S_min`
- `FloatingStrikeLookbackPut`: `S_max - S_T`
- `FloatingPriceLookbackCall`: `max(0, S_max - K)`
- `FloatingPriceLookbackPut`: `max(0, K - S_min)`
"""
payoff(::FloatingStrikeLookbackCall, path) =
    max(zero(eltype(path)), path[end] - minimum(path))

payoff(::FloatingStrikeLookbackPut, path) =
    max(zero(eltype(path)), maximum(path) - path[end])

payoff(option::FloatingPriceLookbackCall, path) =
    max(zero(eltype(path)), maximum(path) - option.strike)

payoff(option::FloatingPriceLookbackPut, path) =
    max(zero(eltype(path)), option.strike - minimum(path))


## Arithmetic Asian Options

"""
    FloatingStrikeArithmeticAsianCall(expiry)

An arithmetic Asian call with a floating strike equal to the arithmetic mean of the
asset price over the life of the option.

# Fields
- `expiry::AbstractFloat`: Time to expiration in years

# Payoff
`max(0, S_T - Ā)`  where `Ā` is the arithmetic mean of the path

# Examples
```julia
opt = FloatingStrikeArithmeticAsianCall(1.0)
```

See also: [`FloatingStrikeArithmeticAsianPut`](@ref), [`payoff`](@ref)
"""
struct FloatingStrikeArithmeticAsianCall{T<:AbstractFloat} <: ArithmeticAsianOption
    expiry::T
end

FloatingStrikeArithmeticAsianCall(expiry::Real) =
    FloatingStrikeArithmeticAsianCall(float(expiry))

"""
    FloatingStrikeArithmeticAsianPut(expiry)

An arithmetic Asian put with a floating strike equal to the arithmetic mean of the
asset price over the life of the option.

# Fields
- `expiry::AbstractFloat`: Time to expiration in years

# Payoff
`max(0, Ā - S_T)`  where `Ā` is the arithmetic mean of the path

# Examples
```julia
opt = FloatingStrikeArithmeticAsianPut(1.0)
```

See also: [`FloatingStrikeArithmeticAsianCall`](@ref), [`payoff`](@ref)
"""
struct FloatingStrikeArithmeticAsianPut{T<:AbstractFloat} <: ArithmeticAsianOption
    expiry::T
end

FloatingStrikeArithmeticAsianPut(expiry::Real) =
    FloatingStrikeArithmeticAsianPut(float(expiry))

"""
    FloatingPriceArithmeticAsianCall(strike, expiry)

An arithmetic Asian call with a fixed strike and a floating price equal to the
arithmetic mean of the asset price over the life of the option.

# Fields
- `strike::AbstractFloat`: Fixed strike price
- `expiry::AbstractFloat`: Time to expiration in years

# Payoff
`max(0, Ā - K)`  where `Ā` is the arithmetic mean of the path

# Examples
```julia
opt = FloatingPriceArithmeticAsianCall(100.0, 1.0)
```

See also: [`FloatingPriceArithmeticAsianPut`](@ref), [`payoff`](@ref)
"""
struct FloatingPriceArithmeticAsianCall{T<:AbstractFloat} <: ArithmeticAsianOption
    strike::T
    expiry::T
end

FloatingPriceArithmeticAsianCall(strike::Real, expiry::Real) =
    FloatingPriceArithmeticAsianCall(promote(float(strike), float(expiry))...)

"""
    FloatingPriceArithmeticAsianPut(strike, expiry)

An arithmetic Asian put with a fixed strike and a floating price equal to the
arithmetic mean of the asset price over the life of the option.

# Fields
- `strike::AbstractFloat`: Fixed strike price
- `expiry::AbstractFloat`: Time to expiration in years

# Payoff
`max(0, K - Ā)`  where `Ā` is the arithmetic mean of the path

# Examples
```julia
opt = FloatingPriceArithmeticAsianPut(100.0, 1.0)
```

See also: [`FloatingPriceArithmeticAsianCall`](@ref), [`payoff`](@ref)
"""
struct FloatingPriceArithmeticAsianPut{T<:AbstractFloat} <: ArithmeticAsianOption
    strike::T
    expiry::T
end

FloatingPriceArithmeticAsianPut(strike::Real, expiry::Real) =
    FloatingPriceArithmeticAsianPut(promote(float(strike), float(expiry))...)

"""
    payoff(option::ArithmeticAsianOption, path)

Compute the payoff of an arithmetic Asian option from a simulated asset price path.

# Arguments
- `option::ArithmeticAsianOption`: The Asian option contract
- `path`: Vector of asset prices along one simulated path

# Returns
- `FloatingStrikeArithmeticAsianCall`: `max(0, S_T - Ā)`
- `FloatingStrikeArithmeticAsianPut`: `max(0, Ā - S_T)`
- `FloatingPriceArithmeticAsianCall`: `max(0, Ā - K)`
- `FloatingPriceArithmeticAsianPut`: `max(0, K - Ā)`
"""
payoff(::FloatingStrikeArithmeticAsianCall, path) =
    max(zero(eltype(path)), path[end] - mean(path))

payoff(::FloatingStrikeArithmeticAsianPut, path) =
    max(zero(eltype(path)), mean(path) - path[end])

payoff(option::FloatingPriceArithmeticAsianCall, path) =
    max(zero(eltype(path)), mean(path) - option.strike)

payoff(option::FloatingPriceArithmeticAsianPut, path) =
    max(zero(eltype(path)), option.strike - mean(path))


## Geometric Asian Options

"""
    GeometricAsianOption <: ExoticOption

Abstract type for geometric Asian options, whose payoff depends on the geometric
mean of the asset price at `fixings + 1` equally spaced dates from today to expiry
(today included, the same points the arithmetic Asian options average).

The number of fixings is part of the contract because the closed-form price
depends on it. A simulated path must have exactly `fixings` steps; otherwise the
payoff throws an `ArgumentError`. Their Black-Scholes prices make them the
standard [`ControlVariate`](@ref) for arithmetic Asian options.

See also: [`FloatingPriceGeometricAsianCall`](@ref),
[`FloatingPriceGeometricAsianPut`](@ref)
"""
abstract type GeometricAsianOption <: ExoticOption end

"""
    FloatingPriceGeometricAsianCall(strike, expiry, fixings)

A fixed-strike geometric Asian call: pays `max(0, G - K)`, where `G` is the
geometric mean of the price at `fixings + 1` equally spaced dates, today included.

# Fields
- `strike::AbstractFloat`: Fixed strike price
- `expiry::AbstractFloat`: Time to expiration in years
- `fixings::Int`: Number of averaging dates after today (at least 1); simulate with
  `steps == fixings`

# Examples
```julia
geo = FloatingPriceGeometricAsianCall(100.0, 1.0, 252)   # daily averaging
price(geo, BlackScholes(), MarketData(100.0, 0.05, 0.2, 0.0))
```

See also: [`FloatingPriceGeometricAsianPut`](@ref),
[`FloatingPriceArithmeticAsianCall`](@ref)
"""
struct FloatingPriceGeometricAsianCall{T<:AbstractFloat} <: GeometricAsianOption
    strike::T
    expiry::T
    fixings::Int

    function FloatingPriceGeometricAsianCall{T}(
        strike, expiry, fixings::Integer
    ) where {T<:AbstractFloat}
        return new{T}(strike, expiry, _check_fixings(fixings))
    end
end

function FloatingPriceGeometricAsianCall(strike::Real, expiry::Real, fixings::Integer)
    s, e = promote(float(strike), float(expiry))
    return FloatingPriceGeometricAsianCall{typeof(s)}(s, e, fixings)
end

"""
    FloatingPriceGeometricAsianPut(strike, expiry, fixings)

A fixed-strike geometric Asian put: pays `max(0, K - G)`, where `G` is the
geometric mean of the price at `fixings + 1` equally spaced dates, today included.

See also: [`FloatingPriceGeometricAsianCall`](@ref)
"""
struct FloatingPriceGeometricAsianPut{T<:AbstractFloat} <: GeometricAsianOption
    strike::T
    expiry::T
    fixings::Int

    function FloatingPriceGeometricAsianPut{T}(
        strike, expiry, fixings::Integer
    ) where {T<:AbstractFloat}
        return new{T}(strike, expiry, _check_fixings(fixings))
    end
end

function FloatingPriceGeometricAsianPut(strike::Real, expiry::Real, fixings::Integer)
    s, e = promote(float(strike), float(expiry))
    return FloatingPriceGeometricAsianPut{typeof(s)}(s, e, fixings)
end

function _check_fixings(fixings::Integer)
    fixings >= 1 || throw(ArgumentError("fixings must be at least 1, got $fixings"))
    return Int(fixings)
end

# Internal: geometric mean of a path, checking it has the option's fixings.
function _geometric_mean(option::GeometricAsianOption, path)
    length(path) == option.fixings + 1 || throw(ArgumentError(
        "the path has $(length(path) - 1) steps but the option has " *
        "$(option.fixings) fixings; simulate with steps = $(option.fixings)",
    ))
    return exp(sum(log, path) / length(path))
end

"""
    payoff(option::GeometricAsianOption, path)

Payoff of a geometric Asian option along a simulated path of `fixings + 1` prices.

# Returns
- `FloatingPriceGeometricAsianCall`: `max(0, G - K)`
- `FloatingPriceGeometricAsianPut`: `max(0, K - G)`
"""
payoff(option::FloatingPriceGeometricAsianCall, path) =
    max(zero(eltype(path)), _geometric_mean(option, path) - option.strike)

payoff(option::FloatingPriceGeometricAsianPut, path) =
    max(zero(eltype(path)), option.strike - _geometric_mean(option, path))
