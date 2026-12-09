# # Asset Price Dynamics
#
# This example compares two price models: geometric Brownian motion
# (`GeometricBrownianMotion`, the default) and Merton (1976) jump diffusion
# (`JumpDiffusion`). Any Monte Carlo model accepts either through its `dynamics`
# keyword.
#
# The key question: when does the choice of dynamics matter, and how much?

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using Motoro
using Printf
using Random

data = MarketData(100.0, 0.05, 0.20, 0.0)

# ## Vanilla prices: GBM vs jump diffusion
#
# For a European option only the terminal price matters. One step is exact under
# both models: the jump count over the whole year is Poisson(lambda * T). The
# difference between the models grows for deep out-of-the-money options, where
# the tails of the terminal distribution dominate.

jd = JumpDiffusion(3.0, -0.02, 0.05)   # ~3 jumps a year, small negative mean jump

options = [
    ("ATM  K=100", EuropeanCall(100.0, 1.0)),
    ("OTM  K=115", EuropeanCall(115.0, 1.0)),
    ("DOTM K=130", EuropeanCall(130.0, 1.0)),
]

let reps = 100_000
    println("Call prices (reps = $reps):")
    @printf("  %-11s %8s %8s %8s\n", "strike", "BSM", "GBM-MC", "JD-MC")
    for (label, option) in options
        bsm = price(option, BlackScholes(), data).price
        gbm = price(option, RiskNeutralMonteCarlo(1, reps), data; rng=Xoshiro(1)).price
        jdp = price(option, RiskNeutralMonteCarlo(1, reps; dynamics=jd), data;
                    rng=Xoshiro(1)).price
        @printf("  %-11s %8.3f %8.3f %8.3f\n", label, bsm, gbm, jdp)
    end
end

# ## Jump parameter sensitivity
#
# `JumpDiffusion(lambda, alpha_j, sigma_j)`:
#   - `lambda`: jump intensity, the expected number of jumps per year.
#   - `alpha_j`: log of the mean jump factor, log E[e^J]. Negative values bias
#     jumps downward, as in equity markets where crashes outnumber rallies.
#   - `sigma_j`: dispersion of the log-jump size. Larger values fatten the tails.
#
# The drift is compensated for the jumps, so the risk-neutral forward price is
# the same for every parameter choice; only the shape of the distribution changes.

call_otm = EuropeanCall(115.0, 1.0)
otm_price(dynamics) =
    price(call_otm, RiskNeutralMonteCarlo(1, 100_000; dynamics), data; rng=Xoshiro(2)).price

bsm_otm = price(call_otm, BlackScholes(), data).price
@printf("\nOTM call (K = 115), BSM = %.4f\n", bsm_otm)

println("  Varying lambda (alpha_j = -0.02, sigma_j = 0.05):")
let
    for lambda in [0.5, 1.0, 3.0, 5.0, 10.0]
        p = otm_price(JumpDiffusion(lambda, -0.02, 0.05))
        @printf("    lambda = %4.1f:  %.4f\n", lambda, p)
    end
end

println("  Varying alpha_j (lambda = 3, sigma_j = 0.05):")
let
    for alpha_j in [-0.10, -0.05, -0.02, 0.0, 0.05]
        p = otm_price(JumpDiffusion(3.0, alpha_j, 0.05))
        @printf("    alpha_j = %5.2f:  %.4f\n", alpha_j, p)
    end
end

println("  Varying sigma_j (lambda = 3, alpha_j = -0.02):")
let
    for sigma_j in [0.01, 0.05, 0.10, 0.20, 0.30]
        p = otm_price(JumpDiffusion(3.0, -0.02, sigma_j))
        @printf("    sigma_j = %4.2f:  %.4f\n", sigma_j, p)
    end
end

# ## The implied volatility smile
#
# Under GBM, inverting the Black-Scholes formula recovers the same volatility at
# every strike. Under jump diffusion the terminal distribution has fat tails and,
# with downward jumps, negative skew. Inverting jump-diffusion prices through
# Black-Scholes gives a volatility that varies with the strike: the smile or skew
# seen in option markets.

# Black-Scholes implied volatility by bisection
function implied_vol(option::EuropeanCall, target_price, data::MarketData;
                     lo=1e-4, hi=5.0, tol=1e-6)
    for _ in 1:100
        mid = (lo + hi) / 2
        trial = MarketData(data.spot, data.rate, mid, data.div)
        if price(option, BlackScholes(), trial).price > target_price
            hi = mid
        else
            lo = mid
        end
        hi - lo < tol && break
    end
    return (lo + hi) / 2
end

jd_smile = JumpDiffusion(5.0, -0.05, 0.10)   # stronger jumps make the smile visible
smile_model = RiskNeutralMonteCarlo(1, 200_000; dynamics=jd_smile)

println("\nImplied volatility under JumpDiffusion(5.0, -0.05, 0.10), reps = 200_000:")
@printf("  %7s %10s %12s\n", "strike", "JD price", "implied vol")
let
    for strike in 80.0:5.0:120.0
        option = EuropeanCall(strike, 1.0)
        jd_price = price(option, smile_model, data; rng=Xoshiro(3)).price
        iv = implied_vol(option, jd_price, data)
        @printf("  %7.1f %10.4f %11.2f%%\n", strike, jd_price, 100 * iv)
    end
end

# Using the same seed for every strike (common random numbers) keeps the smile
# smooth: each strike is priced on the same simulated paths.

# ## Path-dependent options under jump diffusion
#
# Lookback and Asian payoffs depend on the whole path, so these need many steps.
# A large downward jump sets a new minimum, which helps a floating-strike lookback
# call, and pulls down the average used by an Asian call.

model_gbm = RiskNeutralMonteCarlo(252, 50_000)
model_jd = RiskNeutralMonteCarlo(252, 50_000; dynamics=jd)

lb_call = FloatingStrikeLookbackCall(1.0)
as_call = FloatingPriceArithmeticAsianCall(100.0, 1.0)

println("\nPath-dependent options (steps = 252, reps = 50_000):")
let
    lb_gbm = price(lb_call, model_gbm, data; rng=Xoshiro(4)).price
    lb_jd = price(lb_call, model_jd, data; rng=Xoshiro(4)).price
    as_gbm = price(as_call, model_gbm, data; rng=Xoshiro(5)).price
    as_jd = price(as_call, model_jd, data; rng=Xoshiro(5)).price
    @printf("  Floating-strike lookback call:  GBM = %.3f,  JD = %.3f\n", lb_gbm, lb_jd)
    @printf("  Arithmetic Asian call (K=100):  GBM = %.3f,  JD = %.3f\n", as_gbm, as_jd)
end

# ## Same seed, same Brownian shocks
#
# Jump diffusion draws its Brownian shocks first, so equally seeded GBM and
# jump-diffusion simulations differ only by the jumps. That makes side-by-side
# path plots (and price differences) far less noisy.

sim_gbm = Simulation(252, 1)
sim_jd = Simulation(252, 1; dynamics=JumpDiffusion(3.0, -0.10, 0.10))
path_gbm = asset_paths(sim_gbm, data, 1.0; rng=Xoshiro(6))[:, 1]
path_jd = asset_paths(sim_jd, data, 1.0; rng=Xoshiro(6))[:, 1]
log_gap = log.(path_jd ./ path_gbm)   # a drift trend plus steps at the jump dates

# ## Jump diffusion with antithetic variates
#
# `JumpDiffusion` combines with any `VarianceReduction`. Antithetic pairing mirrors
# the Brownian shocks; jumps are drawn independently for both paths of a pair.
# Compare at the same number of paths: antithetic replicates are pairs.

call_atm = EuropeanCall(100.0, 1.0)
antithetic = VarianceReduction(; pairing=Antithetic())

plain = price(call_atm, RiskNeutralMonteCarlo(1, 20_000; dynamics=jd), data; rng=Xoshiro(7))
anti = price(call_atm, RiskNeutralMonteCarlo(1, 10_000; dynamics=jd, method=antithetic),
             data; rng=Xoshiro(7))

println("\nJump diffusion, ATM call, 20_000 paths each:")
@printf("  Plain:       %.4f ± %.5f\n", plain.price, plain.se)
@printf("  Antithetic:  %.4f ± %.5f\n", anti.price, anti.se)
