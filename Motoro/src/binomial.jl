"""
    BinomialModel(steps, convention = CRRTree()) <: PricingModel

Binomial tree pricing model with `steps` time steps, parameterized by a
[`TreeConvention`](@ref) ([`CRRTree`](@ref), [`ForwardTree`](@ref),
[`LognormalTree`](@ref) or [`CustomTree`](@ref)).

Prices options whose [`PayoffStyle`](@ref) is [`TerminalPayoff`](@ref) (vanilla and
binary), with early exercise for [`AmericanExercise`](@ref) options. Prices converge
to the Black-Scholes-Merton value as `steps → ∞`.

# Examples
```julia
data = MarketData(41.0, 0.08, 0.30, 0.0)

price(EuropeanCall(40.0, 1.0), BinomialModel(100), data)   # CRR tree
price(AmericanPut(40.0, 1.0), BinomialModel(3, ForwardTree()), data)

# Build the tree once, then read any node
tree = BinomialTree(AmericanPut(40.0, 1.0), BinomialModel(3, ForwardTree()), data)
price(tree)
delta(tree; step = 1, ups = 1)
bond_position(tree; step = 1, ups = 1)
```

See also: [`BinomialTree`](@ref), [`price`](@ref), [`BlackScholes`](@ref)
"""
struct BinomialModel{C<:TreeConvention} <: PricingModel
    steps::Int
    convention::C

    function BinomialModel(steps::Integer, convention::C) where {C<:TreeConvention}
        steps >= 1 || throw(ArgumentError("steps must be at least 1, got $steps"))
        return new{C}(steps, convention)
    end
end

BinomialModel(steps::Integer) = BinomialModel(steps, CRRTree())

"""
    TreeNode

One node of a [`BinomialTree`](@ref).

# Fields
- `step::Int`: time step `i` (0 = today, N = expiry)
- `ups::Int`: number of up moves `j` (0 ≤ j ≤ i)
- `time::Float64`: calendar time `i * h`
- `spot`: underlying price `S₀ uʲ dⁱ⁻ʲ`
- `payoff`: intrinsic (immediate exercise) value
- `continuation`: discounted risk-neutral value of holding (`NaN` at expiry)
- `value`: option value at this node
- `delta`: shares Δ in the replicating portfolio (`NaN` at expiry)
- `bond`: bond holding B in the replicating portfolio (`NaN` at expiry)
- `exercised::Bool`: true if the holder exercises here: at an interior node when
  early exercise beats continuation (American only); at expiry when in the money

For American options Δ and B replicate the *continuation* value, so at nodes where
early exercise is optimal `delta * spot + bond == continuation`, not `value`.
"""
struct TreeNode{T<:Real}
    step::Int
    ups::Int
    time::Float64
    spot::T
    payoff::T
    continuation::T
    value::T
    delta::T
    bond::T
    exercised::Bool
end

"""
    BinomialTree(option, model::BinomialModel, data::MarketData)

Build the full binomial tree for `option`: every node's spot, payoff, replicating
portfolio (Δ, B), continuation value and option value. Whether early exercise is
checked is decided by the option's [`ExerciseStyle`](@ref).

Build the tree once, then query it with [`price`](@ref), [`delta`](@ref),
[`bond_position`](@ref), [`node`](@ref), `tree[step, ups]` (zero-based, as in the
textbook), [`nodes`](@ref), [`node_table`](@ref) or [`print_tree`](@ref).

# Examples
```julia
data = MarketData(41.0, 0.08, 0.30, 0.0)
tree = BinomialTree(AmericanPut(40.0, 1.0), BinomialModel(3, ForwardTree()), data)
price(tree).price          # 3.2929
tree[2, 0].exercised       # true: early exercise is optimal at this node
print_tree(tree, :value)
```
"""
struct BinomialTree{T<:Real,P<:TreeParams,O<:AbstractOption,C<:TreeConvention}
    option::O
    convention::C
    params::P
    h::Float64
    levels::Vector{Vector{TreeNode{T}}}
end

function BinomialTree(option::AbstractOption, model::BinomialModel, data::MarketData)
    _check_tree_payoff(PayoffStyle(option))
    steps = model.steps
    h = option.expiry / steps
    params = TreeParams(model.convention, data, h)
    disc = exp(-data.rate * h)
    divdisc = exp(-data.div * h)
    style = ExerciseStyle(option)
    T = promote_type(typeof(data.spot), typeof(params.u), typeof(disc))

    spot_at(i, j) = data.spot * params.u^j * params.d^(i - j)

    levels = Vector{Vector{TreeNode{T}}}(undef, steps + 1)
    levels[steps + 1] = [
        _terminal_node(T, option, steps, j, steps * h, spot_at(steps, j)) for j in 0:steps
    ]
    for i in (steps - 1):-1:0
        next = levels[i + 2]
        levels[i + 1] = [
            _interior_node(
                T, style, option, (i, j, i * h, spot_at(i, j)), next[j + 2], next[j + 1],
                params, disc, divdisc,
            ) for j in 0:i
        ]
    end

    return BinomialTree(option, model.convention, params, Float64(h), levels)
end

_check_tree_payoff(::TerminalPayoff) = nothing
function _check_tree_payoff(::PathDependentPayoff)
    throw(ArgumentError(
        "binomial trees price terminal-payoff options only; " *
        "use Monte Carlo for path-dependent options",
    ))
end

function _terminal_node(::Type{T}, option, step, ups, time, spot) where {T}
    value = payoff(option, spot)
    undefined = T(NaN)
    return TreeNode{T}(
        step, ups, time, spot, value, undefined, value, undefined, undefined, value > 0
    )
end

# Δ, B and continuation from the two children; the node value depends on the
# exercise style.
#
#     Δ = e^{-δh} (V_u - V_d) / (S_u - S_d)
#     B = e^{-rh} (u V_d - d V_u) / (u - d)
#     continuation = e^{-rh} (p* V_u + (1 - p*) V_d) = Δ S + B
function _interior_node(::Type{T}, style, option, position, up, down, params, disc,
                        divdisc) where {T}
    step, ups, time, spot = position
    (; u, d, pu, pd) = params
    shares = divdisc * (up.value - down.value) / (up.spot - down.spot)
    bond = disc * (u * down.value - d * up.value) / (u - d)
    continuation = disc * (pu * up.value + pd * down.value)
    exercise_value = payoff(option, spot)
    value, exercised = _node_value(style, exercise_value, continuation)
    return TreeNode{T}(
        step, ups, time, spot, exercise_value, continuation, value, shares, bond, exercised
    )
end

_node_value(::EuropeanExercise, exercise_value, continuation) = (continuation, false)
function _node_value(::AmericanExercise, exercise_value, continuation)
    return exercise_value > continuation ? (exercise_value, true) : (continuation, false)
end

# Tree access

"""
    nsteps(tree::BinomialTree)

Number of time steps in the tree.
"""
nsteps(tree::BinomialTree) = length(tree.levels) - 1

"""
    node(tree::BinomialTree, step, ups) -> TreeNode

Node at time step `step` with `ups` up moves (both zero-based, as in the textbook),
checking that it exists (0 ≤ step ≤ N and 0 ≤ ups ≤ step). `tree[step, ups]` is
the same.
"""
function node(tree::BinomialTree, step::Integer, ups::Integer)
    N = nsteps(tree)
    0 <= step <= N || throw(ArgumentError("step must be between 0 and $N, got $step"))
    0 <= ups <= step ||
        throw(ArgumentError("ups must be between 0 and step = $step, got $ups"))
    return tree.levels[step + 1][ups + 1]
end

Base.getindex(tree::BinomialTree, step::Integer, ups::Integer) = node(tree, step, ups)

root(tree::BinomialTree) = tree.levels[1][1]

"""
    nodes(tree::BinomialTree)

Iterator over every node, step by step; within each step nodes run j = 0 … i.
"""
nodes(tree::BinomialTree) = Iterators.flatten(tree.levels)

function _replicating_node(
    tree::BinomialTree, step::Integer, ups::Integer, quantity::Symbol
)
    N = nsteps(tree)
    step < N || throw(ArgumentError(
        "$quantity is not defined at expiry (step $N); use step ≤ $(N - 1)",
    ))
    return node(tree, step, ups)
end

"""
    price(tree::BinomialTree; step = 0, ups = 0) -> AnalyticResult

Option value at a node of a built tree (the root by default).
"""
price(tree::BinomialTree; step::Integer=0, ups::Integer=0) =
    AnalyticResult(node(tree, step, ups).value)

"""
    delta(tree::BinomialTree; step = 0, ups = 0)

Shares Δ of the replicating portfolio at a node before expiry (the root by default),
Δ = e^{-δh} (V_u - V_d) / (S(u - d)). For a call Δ is in `[0, 1]`; for a put, in
`[-1, 0]`.
"""
delta(tree::BinomialTree; step::Integer=0, ups::Integer=0) =
    _replicating_node(tree, step, ups, :delta).delta

"""
    bond_position(tree::BinomialTree; step = 0, ups = 0)

Bond holding B of the replicating portfolio at a node before expiry (the root by
default), B = e^{-rh} (u V_d - d V_u) / (u - d). B is negative for calls (borrowing)
and positive for puts (lending).
"""
bond_position(tree::BinomialTree; step::Integer=0, ups::Integer=0) =
    _replicating_node(tree, step, ups, :bond_position).bond

"""
    price(option, model::BinomialModel, data::MarketData) -> AnalyticResult

Root price of `option` on a binomial tree. To read other nodes, Δ or B, build the
tree once with [`BinomialTree`](@ref) and query it.

# Examples
```julia
data = MarketData(41.0, 0.08, 0.30, 0.0)
price(EuropeanCall(40.0, 1.0), BinomialModel(3, ForwardTree()), data)   # 7.0739
```
"""
price(option::AbstractOption, model::BinomialModel, data::MarketData) =
    price(BinomialTree(option, model, data))

# Export and display

"""
    node_table(tree::BinomialTree)

Every node as a `NamedTuple`, step by step. The result is a table that works
directly with `DataFrame(node_table(tree))`.
"""
node_table(tree::BinomialTree) = [_namedtuple(n) for n in nodes(tree)]

function _namedtuple(n::TreeNode)
    names = fieldnames(typeof(n))
    return NamedTuple{names}(ntuple(i -> getfield(n, i), length(names)))
end

"""
    print_tree([io::IO = stdout,] tree::BinomialTree, field::Symbol = :value; digits = 4)

Print one [`TreeNode`](@ref) field step by step; within each step nodes run
j = 0 … i (down to up).
"""
function print_tree(io::IO, tree::BinomialTree, field::Symbol=:value; digits::Integer=4)
    for level in tree.levels
        values = (getfield(n, field) for n in level)
        shown = (v isa AbstractFloat ? round(v; digits) : v for v in values)
        println(io, join(shown, "  "))
    end
    return nothing
end

print_tree(tree::BinomialTree, field::Symbol=:value; kwargs...) =
    print_tree(stdout, tree, field; kwargs...)

function Base.show(io::IO, tree::BinomialTree)
    print(io, "BinomialTree(", nameof(typeof(tree.option)), ", ")
    print(io, nameof(typeof(tree.convention)), ", ", nsteps(tree), " steps, value = ")
    print(io, root(tree).value, ")")
    return nothing
end
