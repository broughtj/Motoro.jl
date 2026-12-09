# # Control Variate Monte Carlo
#
# A control variate corrects a plain Monte Carlo estimate with a second option, the
# control, whose price is known exactly. Both are valued on the same simulated
# paths, and the estimator is
#
#     V̂_cv = mean(V - beta * (C - C_BSM))
#
# where V is the simulated target value, C the simulated control value, C_BSM the
# control's Black-Scholes price, and `beta` a coefficient chosen to minimise the
# variance. The more closely target and control move together, the more the
# variance drops: modestly for a loose match, by orders of magnitude for a close
# one
# sharply.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using Motoro
using Printf
using Random

data = MarketData(100.0, 0.05, 0.20, 0.0)

# Variance reduction factor of a method over plain Monte Carlo at the same cost
variance_ratio(plain, improved) = (plain.se / improved.se)^2

# ## Pricing a binary option with a European call control
#
# A cash-or-nothing call is noisy to price by plain Monte Carlo because its payoff
# is all or nothing. A European call with the same strike and expiry pays off on
# the same paths, so the two are correlated, but only loosely: the binary pays a
# fixed amount while the call grows with S_T. Expect a modest gain (≈ 1.6×).

target = CashOrNothingCall(100.0, 1.0, 1.0)
control = ControlVariate(EuropeanCall(100.0, 1.0))   # optimal beta by default

bsm_target = price(target, BlackScholes(), data).price   # ≈ 0.5323

# ### Optimal beta
#
# `OptimalBeta()` estimates beta* = Cov(V, C) / Var(C) from the same samples used
# for pricing. The in-sample bias this causes vanishes as reps grows and is
# negligible for reps in the thousands.

plain = price(target, RiskNeutralMonteCarlo(1, 10_000), data; rng=Xoshiro(1))
cv = price(target, ControlVariateMonteCarlo(1, 10_000, control), data; rng=Xoshiro(1))

@printf("Black-Scholes:    %.5f\n", bsm_target)
@printf("Plain MC:         %.5f ± %.5f\n", plain.price, plain.se)
@printf("Control variate:  %.5f ± %.5f\n", cv.price, cv.se)
@printf("Variance ratio:   %.1f×\n", variance_ratio(plain, cv))

# ### Fixed beta
#
# A known coefficient can be supplied directly; the second argument becomes a
# `FixedBeta`.

control_fixed = ControlVariate(EuropeanCall(100.0, 1.0), 1.0)
cv_fixed = price(target, ControlVariateMonteCarlo(1, 10_000, control_fixed), data;
                 rng=Xoshiro(1))
cv_fixed.se   # worse than the optimal beta unless 1 happens to be close to beta*

# ## Pricing a path-dependent option
#
# Control variates pay off most when the target is expensive to simulate. An
# arithmetic Asian call has a path-dependent payoff; a vanilla call with the same
# strike and expiry is a useful control. The control must have the same expiry
# as the target, or `price` throws an `ArgumentError`.

asian = FloatingPriceArithmeticAsianCall(100.0, 1.0)

plain_asian = price(asian, RiskNeutralMonteCarlo(252, 10_000), data; rng=Xoshiro(2))
cv_asian = price(asian, ControlVariateMonteCarlo(252, 10_000, control), data;
                 rng=Xoshiro(2))

println("\nAsian call:")
@printf("Plain MC:         %.5f ± %.5f\n", plain_asian.price, plain_asian.se)
@printf("Control variate:  %.5f ± %.5f\n", cv_asian.price, cv_asian.se)
@printf("Variance ratio:   %.1f×\n", variance_ratio(plain_asian, cv_asian))

# ## A better control for Asian options: the geometric average
#
# The vanilla call only roughly tracks the Asian payoff. The textbook control is
# the geometric Asian: it averages the same prices, so its payoff moves almost
# one-for-one with the arithmetic Asian's, and it has a closed-form price because
# the log of a geometric average is normal.
#
# Its closed form depends on how many prices are averaged, so the number of
# fixings is part of the contract and must equal the simulation's steps. Each
# averages `fixings + 1` prices, today included, the same points as the
# arithmetic Asian.

steps = 252
geometric = FloatingPriceGeometricAsianCall(100.0, 1.0, steps)
price(geometric, BlackScholes(), data).price   # ≈ 5.5418, exact

geometric_control = ControlVariate(geometric)
cv_geo = price(asian, ControlVariateMonteCarlo(steps, 10_000, geometric_control), data;
               rng=Xoshiro(2))

println("\nAsian call with a geometric Asian control:")
@printf("Plain MC:              %.5f ± %.5f\n", plain_asian.price, plain_asian.se)
@printf("European call control: %.5f ± %.5f\n", cv_asian.price, cv_asian.se)
@printf("Geometric control:     %.5f ± %.5f\n", cv_geo.price, cv_geo.se)
@printf("Variance ratio:        %.0f×\n", variance_ratio(plain_asian, cv_geo))
# The variance ratio is in the thousands: plain Monte Carlo would need that many
# times more paths for the same precision.

# With a different number of steps the control's closed form would no longer be
# its true mean, so the price would be biased. Motoro refuses instead:

try
    price(asian, ControlVariateMonteCarlo(52, 10_000, geometric_control), data)
catch err
    println("\nExpected error: ", sprint(showerror, err))
end

# ## Effect of the simulation budget
#
# Both standard errors fall like 1/√reps, so the variance ratio stays roughly
# constant: it is a good one-number summary of the control's value.

println("\nBinary call, plain vs control variate:")
let
    for reps in [1_000, 5_000, 10_000, 50_000]
        p = price(target, RiskNeutralMonteCarlo(1, reps), data; rng=Xoshiro(reps))
        c = price(target, ControlVariateMonteCarlo(1, reps, control), data;
                  rng=Xoshiro(reps))
        @printf("  reps = %6d:  plain se = %.5f,  cv se = %.5f,  ratio = %.1f×\n",
                reps, p.se, c.se, variance_ratio(p, c))
    end
end

# ## Combining with antithetic variates
#
# `ControlVariateMonteCarlo` takes a `method` keyword, so control variates stack
# with antithetic or stratified sampling. Antithetic pairs are averaged before
# beta is estimated. For a fair comparison, use half as many replicates: each
# antithetic replicate is two paths.

antithetic = VarianceReduction(; pairing=Antithetic())
cv_av = price(target, ControlVariateMonteCarlo(1, 5_000, control; method=antithetic), data;
              rng=Xoshiro(3))

println("\nControl variate + antithetic ($(cv_av.n_paths) paths):")
@printf("  price = %.5f ± %.5f\n", cv_av.price, cv_av.se)

# ## What a control variate cannot do
#
# The control's Black-Scholes price is its exact mean only under geometric
# Brownian motion. Building a control-variate model with jump diffusion fails
# immediately rather than returning a biased price:

jumps = Simulation(1, 10_000; dynamics=JumpDiffusion(3.0, -0.02, 0.05))
try
    MonteCarlo(jumps; estimator=control)
catch err
    println("\nExpected error: ", sprint(showerror, err))
end
