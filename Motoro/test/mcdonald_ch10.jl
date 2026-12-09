# Binomial pricing (McDonald Ch. 10), run through Motoro's tree code.
# Running example: S = 41, K = 40, σ = 0.30, r = 0.08, δ = 0, T = 1, forward tree.

const MCD10 = MarketData(41.0, 0.08, 0.30, 0.0)

@testset "McDonald 10: one-period forward tree" begin
    tree = BinomialTree(EuropeanCall(40.0, 1.0), BinomialModel(1, ForwardTree()), MCD10)
    @test isapprox(price(tree).price, 7.8386; atol=1e-4)
    @test isapprox(delta(tree), 0.7376; atol=1e-4)
    @test isapprox(bond_position(tree), -22.4050; atol=1e-4)
end

@testset "McDonald 10: three-period forward tree" begin
    model = BinomialModel(3, ForwardTree())
    @test isapprox(price(EuropeanCall(40.0, 1.0), model, MCD10).price, 7.0739; atol=1e-4)

    tree = BinomialTree(AmericanPut(40.0, 1.0), model, MCD10)
    @test isapprox(price(tree).price, 3.2929; atol=1e-4)
    @test tree[2, 0].exercised                       # early exercise at the bottom node
    @test count(n -> n.exercised && n.step < 3, nodes(tree)) == 1
end

@testset "Tree identities" begin
    h = 1 / 3
    for convention in (CRRTree(), ForwardTree(), LognormalTree(), CustomTree(1.25, 0.85))
        # Closed-form p* equals the general formula with the tree's own u and d
        u, d = up_down_factors(convention, MCD10, h)
        @test risk_neutral_probability(convention, MCD10, h) ≈
            risk_neutral_probability(u, d, MCD10, h)

        # Δ S + B replicates the continuation value at every interior node
        tree = BinomialTree(AmericanPut(40.0, 1.0), BinomialModel(3, convention), MCD10)
        for n in nodes(tree)
            n.step < 3 || continue
            @test n.delta * n.spot + n.bond ≈ n.continuation
            @test n.value >= n.continuation
        end

        # A European option is never exercised before expiry
        model = BinomialModel(3, convention)
        european = BinomialTree(EuropeanCall(40.0, 1.0), model, MCD10)
        @test !any(n -> n.exercised && n.step < 3, nodes(european))
    end
end

@testset "Querying a tree" begin
    tree = BinomialTree(AmericanPut(40.0, 1.0), BinomialModel(3, ForwardTree()), MCD10)
    @test nsteps(tree) == 3
    @test node(tree, 2, 1) === tree[2, 1]
    @test tree[3, 3].spot ≈ 41.0 * tree.params.u^3
    @test price(tree; step=2, ups=1).price == tree[2, 1].value
    @test_throws ArgumentError tree[4, 0]
    @test_throws ArgumentError tree[2, 3]
    @test_throws ArgumentError delta(tree; step=3, ups=0)    # undefined at expiry
    @test_throws ArgumentError bond_position(tree; step=3, ups=0)
    @test length(node_table(tree)) == 10
    @test node_table(tree)[1].value == price(tree).price
    @test occursin("BinomialTree", sprint(show, tree))
    @test length(split(sprint(print_tree, tree), '\n'; keepempty=false)) == 4
end

@testset "Convergence to Black-Scholes" begin
    data = MarketData(100.0, 0.05, 0.20, 0.02)
    call = EuropeanCall(100.0, 1.0)
    digital = CashOrNothingCall(100.0, 1.0)
    for convention in (CRRTree(), ForwardTree(), LognormalTree())
        model = BinomialModel(500, convention)
        @test isapprox(
            price(call, model, data).price, price(call, BlackScholes(), data).price;
            atol=1e-2,
        )
        # Digital payoffs converge slowly and oscillate with the number of steps
        @test isapprox(
            price(digital, model, data).price, price(digital, BlackScholes(), data).price;
            atol=2e-2,
        )
    end
    # CRR is the default convention
    @test price(call, BinomialModel(50), data).price ==
        price(call, BinomialModel(50, CRRTree()), data).price
end

@testset "Tree input validation" begin
    @test_throws ArgumentError BinomialModel(0)
    @test_throws ArgumentError CustomTree(0.9, 1.1)     # d > u
    # u and d too close together for r = 8%: p* > 1, so the tree admits arbitrage
    @test_throws ArgumentError price(
        EuropeanCall(40.0, 1.0), BinomialModel(1, CustomTree(1.01, 0.99)), MCD10
    )
    # Path-dependent payoffs cannot be priced on the tree
    @test_throws ArgumentError BinomialTree(
        FloatingStrikeLookbackCall(1.0), BinomialModel(3), MCD10
    )
    # User-supplied u and d use the general p* formula
    p = price(EuropeanCall(40.0, 1.0), BinomialModel(1, CustomTree(1.3, 0.8)), MCD10).price
    pstar = (exp(0.08) - 0.8) / 0.5
    @test p ≈ exp(-0.08) * pstar * (41.0 * 1.3 - 40.0)
    # Any real step size
    @test TreeParams(CRRTree(), MCD10, 1 // 4).u ≈ exp(0.30 * sqrt(0.25))
end
