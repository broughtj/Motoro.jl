using Test
using Motoro
using Random: Xoshiro
using Statistics: mean, std

@testset "Motoro.jl" begin
    include("mcdonald_ch09.jl")
    include("mcdonald_ch10.jl")
    include("mcdonald_ch11.jl")
    include("engine.jl")
end
