"""
Dual active set method of Goldfarb and Idnani (1982, 1983) for strictly convex quadratic programs

    minimize   -dᵀx + ½ xᵀD x
    subject to A₁ᵀx = b₁,  A₂ᵀx ≥ b₂

`solveQP` takes the constraints as a dense matrix, `solveQPcompact` in the compact sparse format of the
R package quadprog, which `convertSparse` builds from a Julia sparse matrix.
"""
module GoldfarbIdnaniSolver

using LinearAlgebra, SparseArrays

export solveQP, solveQP!, solveQPcompact, solveQPcompact!, convertSparse

include("constraints.jl")
include("linpack.jl")
include("dualactiveset.jl")
include("interface.jl")

end # module
