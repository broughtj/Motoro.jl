"""
    AbstractOption

Root of every option contract type. All options are treated as scalars in
broadcasting, so `payoff.(option, spots)` works for any option.

See also: [`VanillaOption`](@ref), [`ExoticOption`](@ref), [`PayoffStyle`](@ref),
[`ExerciseStyle`](@ref)
"""
abstract type AbstractOption end

Base.broadcastable(option::AbstractOption) = Ref(option)

"""
    VanillaOption <: AbstractOption

Abstract base type for all vanilla option contracts.

See also: [`EuropeanOption`](@ref), [`AmericanOption`](@ref)
"""
abstract type VanillaOption <: AbstractOption end

"""
    EuropeanOption <: VanillaOption

Abstract type for European-style options that can only be exercised at expiration.

See also: [`EuropeanCall`](@ref), [`EuropeanPut`](@ref)
"""
abstract type EuropeanOption <: VanillaOption end

"""
    AmericanOption <: VanillaOption

Abstract type for American-style options that can be exercised at any time up to
and including expiration.

See also: [`AmericanCall`](@ref), [`AmericanPut`](@ref)
"""
abstract type AmericanOption <: VanillaOption end

## Traits

"""
    PayoffStyle(option)

Trait describing what an option's [`payoff`](@ref) needs:

- [`TerminalPayoff`](@ref): only the terminal spot, `payoff(option, spot)`
- [`PathDependentPayoff`](@ref): the whole price path, `payoff(option, path)`

Vanilla and binary options are `TerminalPayoff`; lookback and Asian options are
`PathDependentPayoff`. A new option type declares its style with a one-line method,
e.g. `PayoffStyle(::Type{<:MyOption}) = TerminalPayoff()`.
"""
abstract type PayoffStyle end

"Payoff depends only on the terminal spot. See [`PayoffStyle`](@ref)."
struct TerminalPayoff <: PayoffStyle end

"Payoff depends on the whole price path. See [`PayoffStyle`](@ref)."
struct PathDependentPayoff <: PayoffStyle end

PayoffStyle(option::AbstractOption) = PayoffStyle(typeof(option))
PayoffStyle(::Type{<:VanillaOption}) = TerminalPayoff()

"""
    path_payoff(option, path)

Payoff of `option` along a simulated price `path`, whatever its [`PayoffStyle`](@ref):
terminal-payoff options receive `last(path)`, path-dependent options the full path.
"""
path_payoff(option::AbstractOption, path) = path_payoff(PayoffStyle(option), option, path)
path_payoff(::TerminalPayoff, option, path) = payoff(option, last(path))
path_payoff(::PathDependentPayoff, option, path) = payoff(option, path)

"""
    ExerciseStyle(option)

Trait describing when an option can be exercised:

- [`EuropeanExercise`](@ref): at expiry only (the default for every option)
- [`AmericanExercise`](@ref): at any time up to expiry ([`AmericanOption`](@ref)s)

Binomial trees use it to decide whether to compare continuation with early
exercise; Monte Carlo pricing rejects `AmericanExercise`.
"""
abstract type ExerciseStyle end

"Exercise at expiry only. See [`ExerciseStyle`](@ref)."
struct EuropeanExercise <: ExerciseStyle end

"Exercise at any time up to expiry. See [`ExerciseStyle`](@ref)."
struct AmericanExercise <: ExerciseStyle end

ExerciseStyle(option::AbstractOption) = ExerciseStyle(typeof(option))
ExerciseStyle(::Type{<:AbstractOption}) = EuropeanExercise()
ExerciseStyle(::Type{<:AmericanOption}) = AmericanExercise()

## European Options

"""
    EuropeanCall(strike, expiry)

A European call option that gives the holder the right (but not the obligation)
to buy the underlying asset at the strike price at expiration.

# Fields
- `strike::AbstractFloat`: Strike price (exercise price)
- `expiry::AbstractFloat`: Time to expiration in years

# Payoff
The payoff at expiration is `max(0, S - K)` where `S` is the spot price and `K`
is the strike.

# Examples
```julia
# At-the-money call with 1 year to expiration
call = EuropeanCall(100.0, 1.0)

# Out-of-the-money call with 6 months to expiration
call = EuropeanCall(110.0, 0.5)
```

See also: [`EuropeanPut`](@ref), [`payoff`](@ref)
"""
struct EuropeanCall{T<:AbstractFloat} <: EuropeanOption
    strike::T
    expiry::T
end

EuropeanCall(strike::Real, expiry::Real) =
    EuropeanCall(promote(float(strike), float(expiry))...)

"""
    payoff(option::VanillaOption, spot)

Compute the intrinsic payoff of a vanilla option at a given terminal spot price.

# Arguments
- `option::VanillaOption`: The option contract
- `spot`: Terminal spot price of the underlying asset (scalar)

# Returns
The non-negative payoff: `max(0, S - K)` for calls, `max(0, K - S)` for puts.

# Examples
```julia
call = EuropeanCall(100.0, 1.0)
payoff(call, 110.0)  # 10.0
payoff(call, 90.0)   # 0.0

put = EuropeanPut(100.0, 1.0)
payoff(put, 90.0)    # 10.0

# Broadcast over a vector of spot prices:
payoff.(put, [85.0, 90.0, 95.0, 100.0, 105.0])
```

See also: [`price`](@ref)
"""
payoff(option::EuropeanCall, spot) = max(zero(spot), spot - option.strike)


"""
    EuropeanPut(strike, expiry)

A European put option that gives the holder the right (but not the obligation)
to sell the underlying asset at the strike price at expiration.

# Fields
- `strike::AbstractFloat`: Strike price (exercise price)
- `expiry::AbstractFloat`: Time to expiration in years

# Payoff
The payoff at expiration is `max(0, K - S)` where `S` is the spot price and `K`
is the strike.

# Examples
```julia
# At-the-money put with 1 year to expiration
put = EuropeanPut(100.0, 1.0)

# In-the-money put with 6 months to expiration
put = EuropeanPut(110.0, 0.5)
```

See also: [`EuropeanCall`](@ref), [`payoff`](@ref)
"""
struct EuropeanPut{T<:AbstractFloat} <: EuropeanOption
    strike::T
    expiry::T
end

EuropeanPut(strike::Real, expiry::Real) =
    EuropeanPut(promote(float(strike), float(expiry))...)

payoff(option::EuropeanPut, spot) = max(zero(spot), option.strike - spot)


## American Options

"""
    AmericanCall(strike, expiry)

An American call option that can be exercised at any time up to and including expiration.

# Fields
- `strike::AbstractFloat`: Strike price (exercise price)
- `expiry::AbstractFloat`: Time to expiration in years

# Payoff
The payoff at exercise is `max(0, S - K)` where `S` is the spot price and `K` is the strike.

# Notes
For non-dividend paying stocks, American calls have the same value as European calls
since early exercise is never optimal.

# Examples
```julia
call = AmericanCall(100.0, 1.0)
```

See also: [`AmericanPut`](@ref), [`EuropeanCall`](@ref)
"""
struct AmericanCall{T<:AbstractFloat} <: AmericanOption
    strike::T
    expiry::T
end

AmericanCall(strike::Real, expiry::Real) =
    AmericanCall(promote(float(strike), float(expiry))...)

payoff(option::AmericanCall, spot) = max(zero(spot), spot - option.strike)


"""
    AmericanPut(strike, expiry)

An American put option that can be exercised at any time up to and including expiration.

# Fields
- `strike::AbstractFloat`: Strike price (exercise price)
- `expiry::AbstractFloat`: Time to expiration in years

# Payoff
The payoff at exercise is `max(0, K - S)` where `S` is the spot price and `K` is the strike.

# Notes
American puts always trade at a premium to European puts due to the early exercise feature.
This early exercise option is particularly valuable when interest rates are high or
the option is deep in-the-money.

# Examples
```julia
put = AmericanPut(100.0, 1.0)
```

See also: [`AmericanCall`](@ref), [`EuropeanPut`](@ref)
"""
struct AmericanPut{T<:AbstractFloat} <: AmericanOption
    strike::T
    expiry::T
end

AmericanPut(strike::Real, expiry::Real) =
    AmericanPut(promote(float(strike), float(expiry))...)

payoff(option::AmericanPut, spot) = max(zero(spot), option.strike - spot)


# Internal: the same contract with a different time to expiry. Used when
# re-hedging, where delta is needed for the remaining life of the option.
_with_expiry(option::EuropeanCall, tau) = EuropeanCall(option.strike, tau)
_with_expiry(option::EuropeanPut, tau) = EuropeanPut(option.strike, tau)
