# Engine-level tests: market data, Black-Scholes, simulation, variance reduction,
# control variates and hedging. Every simulation uses a seeded RNG, so results are
# reproducible.

const ANTITHETIC = VarianceReduction(; pairing=Antithetic())

@testset "MarketData" begin
    @test MarketData(100, 0.05, 0.2, 0) isa MarketData{Float64}
    @test MarketData(100, 0.05, 0.2).div == 0.0
    @test_throws DomainError MarketData(-1.0, 0.05, 0.2, 0.0)
    @test_throws DomainError MarketData(100.0, 0.05, -0.2, 0.0)
end

@testset "Payoffs and traits" begin
    @test payoff.(EuropeanPut(100.0, 1.0), [90.0, 110.0]) == [10.0, 0.0]
    @test payoff.(FloatingStrikeLookbackCall(1.0), [[1.0, 2.0], [2.0, 1.0]]) == [1.0, 0.0]
    @test PayoffStyle(EuropeanCall(1.0, 1.0)) == TerminalPayoff()
    @test PayoffStyle(CashOrNothingCall(1.0, 1.0)) == TerminalPayoff()
    @test PayoffStyle(FloatingStrikeLookbackCall(1.0)) == PathDependentPayoff()
    @test ExerciseStyle(AmericanPut(1.0, 1.0)) == AmericanExercise()
    @test ExerciseStyle(CashOrNothingPut(1.0, 1.0)) == EuropeanExercise()
    @test path_payoff(EuropeanCall(100.0, 1.0), [100.0, 90.0, 105.0]) == 5.0
end

@testset "Black-Scholes" begin
    data = MarketData(42.0, 0.10, 0.20, 0.0)    # Hull's standard example
    call_price = price(EuropeanCall(40.0, 0.5), BlackScholes(), data).price
    put_price = price(EuropeanPut(40.0, 0.5), BlackScholes(), data).price
    @test isapprox(call_price, 4.7594; atol=1e-4)
    @test isapprox(put_price, 0.8086; atol=1e-4)

    # Put-call parity with dividends
    d = MarketData(100.0, 0.05, 0.25, 0.03)
    c = price(EuropeanCall(95.0, 0.75), BlackScholes(), d).price
    p = price(EuropeanPut(95.0, 0.75), BlackScholes(), d).price
    @test c - p ≈ 100.0 * exp(-0.03 * 0.75) - 95.0 * exp(-0.05 * 0.75)
end

@testset "Simulation and paths" begin
    data = MarketData(100.0, 0.05, 0.20, 0.0)
    sim = Simulation(10, 50; method=ANTITHETIC)
    @test npaths(sim) == 100
    paths = asset_paths(sim, data, 1.0; rng=Xoshiro(1))
    @test size(paths) == (11, 100)             # one column per path, one row per step
    @test all(==(100.0), paths[1, :])
    # Antithetic pairs: column k and column 50 + k mirror each other's log-returns
    lr = log.(paths[2:end, :] ./ paths[1:(end - 1), :])
    nudt = (0.05 - 0.2^2 / 2) * 0.1
    @test lr[:, 3] .- nudt ≈ -(lr[:, 53] .- nudt)

    # Same seed, same shocks: GBM and jump diffusion share the Brownian part
    gbm = asset_paths(Simulation(5, 4), data, 1.0; rng=Xoshiro(2))
    jd0 = asset_paths(Simulation(5, 4; dynamics=JumpDiffusion(0.0, 0.0, 0.0)), data, 1.0;
                      rng=Xoshiro(2))
    @test gbm ≈ jd0

    @test drift(RiskNeutral(), MarketData(100.0, 0.05, 0.2, 0.02)) ≈ 0.03
    @test drift(RealWorld(0.10), MarketData(100.0, 0.05, 0.2, 0.02)) ≈ 0.08
    @test_throws ArgumentError Simulation(0, 100)
    @test_throws ArgumentError Simulation(10, 0)
    @test size(asset_paths(Simulation(10, 1), data, 1.0)) == (11, 1)   # a single path
    @test_throws ArgumentError MonteCarlo(Simulation(10, 1))   # no standard error
end

@testset "Risk-neutral Monte Carlo" begin
    data = MarketData(100.0, 0.05, 0.20, 0.03)    # non-zero dividend yield
    call = EuropeanCall(100.0, 1.0)
    bsm = price(call, BlackScholes(), data).price

    r = price(call, RiskNeutralMonteCarlo(1, 100_000), data; rng=Xoshiro(1))
    @test abs(r.price - bsm) < 4 * r.se
    @test r.n_samples == r.n_paths == 100_000

    # Same seed, same answer
    model = RiskNeutralMonteCarlo(10, 1_000)
    @test price(call, model, data; rng=Xoshiro(7)).price ==
        price(call, model, data; rng=Xoshiro(7)).price

    # Path-dependent and binary options
    @test price(FloatingStrikeLookbackCall(1.0), RiskNeutralMonteCarlo(50, 1_000), data;
                rng=Xoshiro(2)).price > 0
    digital = CashOrNothingPut(100.0, 1.0)
    rd = price(digital, RiskNeutralMonteCarlo(1, 50_000), data; rng=Xoshiro(3))
    @test abs(rd.price - price(digital, BlackScholes(), data).price) < 4 * rd.se

    # American options are rejected before simulating
    american = AmericanPut(100.0, 1.0)
    @test_throws ArgumentError price(american, RiskNeutralMonteCarlo(1, 100), data)
    # Discounted payoffs are only a price under the risk-neutral measure
    @test_throws ArgumentError MonteCarlo(Simulation(1, 100; measure=RealWorld(0.1)))
end

@testset "Jump diffusion is a martingale under Q" begin
    data = MarketData(100.0, 0.05, 0.20, 0.02)
    jd = JumpDiffusion(3.0, -0.05, 0.10)
    strike = 1e-8                                       # payoff ≈ S_T
    model = RiskNeutralMonteCarlo(50, 20_000; dynamics=jd)
    r = price(EuropeanCall(strike, 1.0), model, data; rng=Xoshiro(4))
    @test abs(r.price - 100.0 * exp(-0.02)) < 4 * r.se
    @test_throws DomainError JumpDiffusion(-1.0, 0.0, 0.1)
end

@testset "Antithetic standard error" begin
    data = MarketData(100.0, 0.05, 0.20, 0.0)
    call = EuropeanCall(100.0, 1.0)

    # 1,000 antithetic pairs = 2,000 paths
    model = RiskNeutralMonteCarlo(1, 1_000; method=ANTITHETIC)
    results = [price(call, model, data; rng=Xoshiro(seed)) for seed in 1:300]
    @test all(r -> r.n_samples == 1_000 && r.n_paths == 2_000, results)

    # The reported SE matches the actual spread of the estimate across runs
    spread = std([r.price for r in results])
    @test isapprox(mean([r.se for r in results]), spread; rtol=0.15)

    # Antithetic beats plain sampling at the same number of paths
    plain = RiskNeutralMonteCarlo(1, 2_000)
    plain_prices = [price(call, plain, data; rng=Xoshiro(seed)).price for seed in 1:300]
    plain_spread = std(plain_prices)
    @test spread < plain_spread

    # Odd replicate counts are fine: each replicate is a pair
    odd = RiskNeutralMonteCarlo(1, 1_001; method=ANTITHETIC)
    @test price(call, odd, data).n_paths == 2_002
end

@testset "Stratified sampling" begin
    data = MarketData(100.0, 0.05, 0.20, 0.0)
    call = EuropeanCall(100.0, 1.0)
    bsm = price(call, BlackScholes(), data).price
    stratified = VarianceReduction(; draw=Stratified())
    model = RiskNeutralMonteCarlo(1, 10_000; method=stratified)
    r = price(call, model, data; rng=Xoshiro(5))
    @test abs(r.price - bsm) < 0.05

    # The reported SE matches the actual spread of the estimate across runs.
    # (Treating stratified draws as independent overstated it about 100-fold.)
    for method in (stratified, VarianceReduction(Stratified(), Antithetic()))
        model = RiskNeutralMonteCarlo(1, 2_000; method)
        results = [price(call, model, data; rng=Xoshiro(seed)) for seed in 1:300]
        spread = std([r.price for r in results])
        @test isapprox(mean([r.se for r in results]), spread; rtol=0.25)
    end

    # Batches must divide the replicates evenly
    @test_throws ArgumentError Simulation(1, 1_005; method=stratified)
    @test_throws ArgumentError Stratified(; batches=1)
    @test Stratified(; batches=20).batches == 20
end

@testset "Control variate" begin
    data = MarketData(100.0, 0.05, 0.25, 0.01)
    target = CashOrNothingCall(100.0, 1.0, 1.0)
    bsm = price(target, BlackScholes(), data).price
    cv = ControlVariate(EuropeanCall(100.0, 1.0))

    r = price(target, ControlVariateMonteCarlo(1, 20_000, cv), data; rng=Xoshiro(6))
    @test abs(r.price - bsm) < 4 * r.se
    plain = price(target, RiskNeutralMonteCarlo(1, 20_000), data; rng=Xoshiro(6))
    @test r.se < plain.se

    ra = price(target, ControlVariateMonteCarlo(1, 10_000, cv; method=ANTITHETIC), data;
               rng=Xoshiro(6))
    @test abs(ra.price - bsm) < 4 * ra.se

    # Invalid combinations fail loudly instead of returning a biased price
    jumps = Simulation(1, 1_000; dynamics=JumpDiffusion(3.0, -0.02, 0.05))
    @test_throws ArgumentError MonteCarlo(jumps; estimator=cv)
    @test_throws ArgumentError MonteCarlo(Simulation(1, 1_000; measure=RealWorld(0.1)),
                                          DeltaHedge(), cv)
    short_cv = ControlVariate(EuropeanCall(100.0, 0.5))
    short_model = ControlVariateMonteCarlo(1, 1_000, short_cv)
    @test_throws ArgumentError price(target, short_model, data)
    @test_throws ArgumentError ControlVariate(AmericanPut(100.0, 1.0))
    # No Black-Scholes price for a lookback
    @test_throws ArgumentError ControlVariate(FloatingStrikeLookbackCall(1.0))
end

@testset "Geometric Asian options" begin
    data = MarketData(100.0, 0.05, 0.30, 0.02)
    call = FloatingPriceGeometricAsianCall(95.0, 1.0, 12)
    put = FloatingPriceGeometricAsianPut(95.0, 1.0, 12)

    # Closed form (checked against a 2-million-path simulation)
    c = price(call, BlackScholes(), data).price
    p = price(put, BlackScholes(), data).price
    @test isapprox(c, 9.3728578568; atol=1e-8)
    @test isapprox(p, 3.9558824434; atol=1e-8)

    # Put-call parity on the geometric average: C - P = e^{-rT} (F_G - K)
    mean_log = log(100.0) + (0.05 - 0.02 - 0.30^2 / 2) / 2
    var_log = 0.30^2 * (2 * 12 + 1) / (6 * 13)
    @test c - p ≈ exp(-0.05) * (exp(mean_log + var_log / 2) - 95.0)

    # Monte Carlo agrees when the simulation steps equal the fixings
    r = price(call, RiskNeutralMonteCarlo(12, 100_000), data; rng=Xoshiro(12))
    @test abs(r.price - c) < 4 * r.se

    # A path with a different number of steps is rejected, not silently mispriced
    @test_throws ArgumentError price(call, RiskNeutralMonteCarlo(10, 100), data)
    @test_throws ArgumentError FloatingPriceGeometricAsianCall(95.0, 1.0, 0)
    @test PayoffStyle(call) == PathDependentPayoff()
    @test_throws ArgumentError BinomialTree(call, BinomialModel(12), data)
end

@testset "Geometric control for an arithmetic Asian" begin
    data = MarketData(100.0, 0.05, 0.20, 0.0)
    steps = 52
    target = FloatingPriceArithmeticAsianCall(100.0, 1.0)
    control = ControlVariate(FloatingPriceGeometricAsianCall(100.0, 1.0, steps))

    plain = price(target, RiskNeutralMonteCarlo(steps, 5_000), data; rng=Xoshiro(13))
    cv = price(target, ControlVariateMonteCarlo(steps, 5_000, control), data;
               rng=Xoshiro(13))
    @test abs(cv.price - plain.price) < 4 * plain.se
    @test (plain.se / cv.se)^2 > 100     # about 1,000× less variance

    # The control's fixings must match the simulation's steps
    mismatched = ControlVariateMonteCarlo(12, 1_000, control)
    @test_throws ArgumentError price(target, mismatched, data)
end

@testset "Hedged Monte Carlo" begin
    data = MarketData(50.0, 0.05, 0.40, 0.0)
    for option in (EuropeanCall(52.0, 5 / 12), EuropeanPut(52.0, 5 / 12))
        bsm = price(option, BlackScholes(), data).price
        model = HedgedMonteCarlo(200, 2_000, DeltaHedge(), RealWorld(0.10))
        r = price(option, model, data; rng=Xoshiro(8))
        @test abs(r.price - bsm) < 4 * r.se + 0.05
    end

    stop_loss = HedgedMonteCarlo(100, 1_000, StopLoss(), RealWorld(0.10))
    @test isfinite(price(EuropeanCall(52.0, 5 / 12), stop_loss, data; rng=Xoshiro(9)).price)

    # Stop-loss is a call strategy; dividends on the hedge are not modelled
    @test_throws ArgumentError price(EuropeanPut(52.0, 5 / 12), stop_loss, data)
    @test_throws ArgumentError price(EuropeanCall(52.0, 5 / 12), stop_loss,
                                     MarketData(50.0, 0.05, 0.40, 0.02))
end

@testset "Stationary bootstrap" begin
    hist = HistoricalData(0.01 .* randn(Xoshiro(10), 500))
    bs = StationaryBootstrap(hist, 5)
    data = MarketData(100.0, 0.05, 0.20, 0.0)
    call = EuropeanCall(100.0, 20 / 252)

    model = HedgedMonteCarlo(20, 200, DeltaHedge(), RealWorld(0.10); dynamics=bs)
    @test isfinite(price(call, model, data; rng=Xoshiro(11)).price)

    # Bootstrap paths are real-world paths, and mirrored returns are not a resample
    @test_throws ArgumentError Simulation(20, 200; dynamics=bs)
    @test_throws ArgumentError Simulation(20, 200; dynamics=bs, measure=RealWorld(0.1),
                                          method=ANTITHETIC)
    @test_throws ArgumentError StationaryBootstrap(hist, 0)
    @test_throws ArgumentError HistoricalData(Float64[])
    @test log_returns([100.0, 110.0]) ≈ [log(1.1)]

    # Indices continue blocks and wrap at the history length, not the path length
    indices = [7, 3, 9, 2]
    u = [0.0, 0.9, 0.9, 0.0]
    @test stationary_bootstrap_indices!(indices, u, 0.5, 8) == [7, 8, 1, 2]
end
