# # Inside a Binomial Tree
#
# `price(option, BinomialModel(...), data)` returns the root price. To study the
# tree itself (node prices, replicating portfolios, early exercise), build it
# once with `BinomialTree` and query it. This follows McDonald, *Derivatives
# Markets*, Ch. 10-11: S = 41, K = 40, σ = 30%, r = 8%, T = 1.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using Motoro

data = MarketData(41.0, 0.08, 0.30, 0.0)

# ## Tree conventions
#
# A `BinomialModel` has a number of steps and a `TreeConvention` that sets the up
# factor u, the down factor d and the risk-neutral probability p*:
#
#   - `CRRTree()` (default): u = e^{σ√h}, d = e^{-σ√h}
#   - `ForwardTree()`: u = e^{(r-δ)h ± σ√h}
#   - `LognormalTree()`: u = e^{(r-δ-σ²/2)h ± σ√h}
#   - `CustomTree(u, d)`: your own factors

h = 1 / 3
up_down_factors(ForwardTree(), data, h)             # (u, d)
risk_neutral_probability(ForwardTree(), data, h)    # p* = 1 / (1 + e^{σ√h})
TreeParams(ForwardTree(), data, h)                  # u, d, pu, pd together

# p* must lie strictly between 0 and 1, or the tree admits arbitrage. Bad factors
# are rejected:

try
    TreeParams(CustomTree(1.01, 0.99), data, 1.0)   # e^{0.08} > u: arbitrage
catch err
    println("Expected error: ", sprint(showerror, err))
end

# ## A one-period tree
#
# One step: the call is replicated by Δ shares and a bond holding B.

one_step = BinomialTree(EuropeanCall(40.0, 1.0), BinomialModel(1, ForwardTree()), data)
price(one_step).price     # ≈ 7.8386
delta(one_step)           # ≈ 0.7376 shares
bond_position(one_step)   # ≈ -22.4050 (borrowing)

# The replicating portfolio costs exactly the option price:
delta(one_step) * data.spot + bond_position(one_step)

# ## A three-period European call
#
# Nodes are indexed `tree[step, ups]`, zero-based as in the textbook: step i runs
# from 0 (today) to N (expiry) and ups j from 0 to i.

call_tree = BinomialTree(EuropeanCall(40.0, 1.0), BinomialModel(3, ForwardTree()), data)
call_tree                 # BinomialTree(EuropeanCall, ForwardTree, 3 steps, value = 7.0739)

call_tree[0, 0]           # the root: every field of the node
call_tree[2, 1].spot      # spot after one up and one down move
call_tree[3, 3].value     # payoff at the top expiry node

# `print_tree` shows one field per step, bottom node first:

print_tree(call_tree, :spot)
print_tree(call_tree, :value)
print_tree(call_tree, :delta)   # NaN at expiry: no portfolio is formed there

# `price`, `delta` and `bond_position` read any node before expiry:

price(call_tree; step=1, ups=1).price
delta(call_tree; step=1, ups=1)
bond_position(call_tree; step=1, ups=1)

# ## A three-period American put
#
# American options compare exercising now with the continuation value at every
# node. The node's `exercised` flag records where exercise wins.

put_tree = BinomialTree(AmericanPut(40.0, 1.0), BinomialModel(3, ForwardTree()), data)
price(put_tree).price     # ≈ 3.2929

print_tree(put_tree, :exercised)

# Early exercise happens only at the bottom node of step 2:

[(n.step, n.ups) for n in nodes(put_tree) if n.exercised && n.step < nsteps(put_tree)]

# At that node the value is the payoff, which beats holding on:

put_tree[2, 0].payoff, put_tree[2, 0].continuation

# Δ and B always replicate the continuation value, even where exercise is optimal:

let n = put_tree[2, 0]
    n.delta * n.spot + n.bond ≈ n.continuation   # true
end

# The European put on the same tree is worth less: the difference is the
# early-exercise premium.

price(EuropeanPut(40.0, 1.0), BinomialModel(3, ForwardTree()), data).price

# ## Exporting a tree
#
# `node_table` returns one NamedTuple per node, which any table package accepts,
# e.g. `using DataFrames; DataFrame(node_table(put_tree))`.

table = node_table(put_tree)
table[1]

# ## Comparing conventions
#
# The three conventions give different prices for a few steps and converge to
# Black-Scholes as the step count grows.

bsm = price(EuropeanCall(40.0, 1.0), BlackScholes(), data).price   # ≈ 6.9610

let call = EuropeanCall(40.0, 1.0)
    for convention in (CRRTree(), ForwardTree(), LognormalTree())
        coarse = price(call, BinomialModel(3, convention), data).price
        fine = price(call, BinomialModel(500, convention), data).price
        println(rpad(nameof(typeof(convention)), 14), "3 steps: ", round(coarse; digits=4),
                "  500 steps: ", round(fine; digits=4))
    end
end

# ## Binary options on a tree
#
# Any option whose payoff depends only on the final price can go on a tree,
# including cash-or-nothing binaries. Path-dependent options (lookback, Asian)
# are rejected; price those with Monte Carlo.

price(CashOrNothingCall(40.0, 1.0), BinomialModel(500), data).price
price(CashOrNothingCall(40.0, 1.0), BlackScholes(), data).price
