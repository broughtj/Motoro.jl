# Standard normal CDF; generic so it also works with dual numbers.
norm_cdf(x) = cdf(Normal(), x)

"""
    BlackScholes() <: PricingModel

Black-Scholes-Merton analytical pricing model for European options.

Provides exact closed-form solutions under the BSM assumptions (constant
volatility, log-normal price distribution, continuous dividend yield).

# Examples
```julia
data = MarketData(100.0, 0.05, 0.2, 0.0)
price(EuropeanCall(100.0, 1.0), BlackScholes(), data)
price(EuropeanPut(100.0, 1.0), BlackScholes(), data)
delta(EuropeanCall(100.0, 1.0), BlackScholes(), data)
```

See also: [`price`](@ref), [`delta`](@ref), [`BinomialModel`](@ref)
"""
struct BlackScholes <: PricingModel end

# Internal: d1 and d2 of the BSM formula.
function _bsm_d1_d2(strike, expiry, data::MarketData)
    (; spot, rate, vol, div) = data
    vol_sqrt_t = vol * sqrt(expiry)
    d1 = (log(spot / strike) + (rate - div + vol^2 / 2) * expiry) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t
end

"""
    price(option::EuropeanCall, model::BlackScholes, data::MarketData)

Price a European call using the Black-Scholes-Merton closed-form formula.

# Returns
An [`AnalyticResult`](@ref) with the BSM call price.
"""
function price(option::EuropeanCall, ::BlackScholes, data::MarketData)
    (; strike, expiry) = option
    (; spot, rate, div) = data
    d1, d2 = _bsm_d1_d2(strike, expiry, data)
    forward_part = spot * exp(-div * expiry) * norm_cdf(d1)
    p = forward_part - strike * exp(-rate * expiry) * norm_cdf(d2)
    return AnalyticResult(p)
end

"""
    price(option::EuropeanPut, model::BlackScholes, data::MarketData)

Price a European put using the Black-Scholes-Merton closed-form formula.
"""
function price(option::EuropeanPut, ::BlackScholes, data::MarketData)
    (; strike, expiry) = option
    (; spot, rate, div) = data
    d1, d2 = _bsm_d1_d2(strike, expiry, data)
    strike_part = strike * exp(-rate * expiry) * norm_cdf(-d2)
    p = strike_part - spot * exp(-div * expiry) * norm_cdf(-d1)
    return AnalyticResult(p)
end

"""
    price(option::CashOrNothingCall, model::BlackScholes, data::MarketData)

Price a cash-or-nothing call: `cash * exp(-r*T) * N(d2)`.
"""
function price(option::CashOrNothingCall, ::BlackScholes, data::MarketData)
    (; strike, expiry, cash) = option
    _, d2 = _bsm_d1_d2(strike, expiry, data)
    return AnalyticResult(cash * exp(-data.rate * expiry) * norm_cdf(d2))
end

"""
    price(option::CashOrNothingPut, model::BlackScholes, data::MarketData)

Price a cash-or-nothing put: `cash * exp(-r*T) * N(-d2)`.
"""
function price(option::CashOrNothingPut, ::BlackScholes, data::MarketData)
    (; strike, expiry, cash) = option
    _, d2 = _bsm_d1_d2(strike, expiry, data)
    return AnalyticResult(cash * exp(-data.rate * expiry) * norm_cdf(-d2))
end

"""
    delta(option::EuropeanCall, model::BlackScholes, data::MarketData)

Black-Scholes-Merton delta `∂V/∂S` of a European call, in `[0, 1]`.

# Examples
```julia
data = MarketData(100.0, 0.05, 0.2, 0.0)
delta(EuropeanCall(100.0, 1.0), BlackScholes(), data)  # ≈ 0.637
```
"""
function delta(option::EuropeanCall, ::BlackScholes, data::MarketData)
    d1, _ = _bsm_d1_d2(option.strike, option.expiry, data)
    return exp(-data.div * option.expiry) * norm_cdf(d1)
end

"""
    delta(option::EuropeanPut, model::BlackScholes, data::MarketData)

Black-Scholes-Merton delta `∂V/∂S` of a European put, in `[-1, 0]`.
"""
function delta(option::EuropeanPut, ::BlackScholes, data::MarketData)
    d1, _ = _bsm_d1_d2(option.strike, option.expiry, data)
    return -exp(-data.div * option.expiry) * norm_cdf(-d1)
end

# Internal: mean and standard deviation of the log of the geometric average of the
# price at t_i = i T / n, i = 0, …, n (today included):
#     mean = ln S + (r - δ - σ²/2) T / 2
#     var  = σ² T (2n + 1) / (6 (n + 1))
function _geometric_average_moments(expiry, fixings, data::MarketData)
    (; spot, rate, vol, div) = data
    mean_log = log(spot) + (rate - div - vol^2 / 2) * expiry / 2
    sd_log = vol * sqrt(expiry * (2 * fixings + 1) / (6 * (fixings + 1)))
    return mean_log, sd_log
end

# Internal: d1, d2, the forward of the geometric average and the discount factor.
function _geometric_asian_terms(option::GeometricAsianOption, data::MarketData)
    (; strike, expiry, fixings) = option
    mean_log, sd_log = _geometric_average_moments(expiry, fixings, data)
    d1 = (mean_log - log(strike) + sd_log^2) / sd_log
    forward = exp(mean_log + sd_log^2 / 2)
    return d1, d1 - sd_log, forward, exp(-data.rate * expiry)
end

"""
    price(option::FloatingPriceGeometricAsianCall, model::BlackScholes, data::MarketData)

Closed-form price of a discretely monitored geometric Asian call. The log of the
geometric average G is normal, so

    C = e^{-rT} (F_G N(d1) - K N(d2))

with F_G the forward of G, and d1, d2 from its log mean and variance.
"""
function price(option::FloatingPriceGeometricAsianCall, ::BlackScholes, data::MarketData)
    d1, d2, forward, disc = _geometric_asian_terms(option, data)
    return AnalyticResult(disc * (forward * norm_cdf(d1) - option.strike * norm_cdf(d2)))
end

"""
    price(option::FloatingPriceGeometricAsianPut, model::BlackScholes, data::MarketData)

Closed-form price of a discretely monitored geometric Asian put:
`P = e^{-rT} (K N(-d2) - F_G N(-d1))`.
"""
function price(option::FloatingPriceGeometricAsianPut, ::BlackScholes, data::MarketData)
    d1, d2, forward, disc = _geometric_asian_terms(option, data)
    return AnalyticResult(disc * (option.strike * norm_cdf(-d2) - forward * norm_cdf(-d1)))
end
