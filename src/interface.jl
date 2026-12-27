"""
    solveQP(dmat, dvec, Amat, bvec; meq=0, factorized=false) -> (sol, lagr, crval, iact, nact, iter)

Solve the strictly convex quadratic program

    minimize   -dᵀx + ½ xᵀD x
    subject to A₁ᵀx = b₁,  A₂ᵀx ≥ b₂

by the dual method of Goldfarb and Idnani (1982, 1983). The arguments are not modified, see [`solveQP!`](@ref) otherwise.

# Arguments
- `dmat`: the `n×n` symmetric positive definite matrix `D`. Only its upper triangle is used.
- `dvec`: the vector `d` of size `n`.
- `Amat`: the `n×q` matrix `A = (A₁ A₂)`, with one constraint per column.
- `bvec`: the vector `b = (b₁, b₂)` of size `q`.
- `meq`: the number of equality constraints, which are the first ones.
- `factorized`: if true, `dmat` contains `R⁻¹` where `D = RᵀR`, instead of `D`. This is useful when `R⁻¹` is cheap to obtain,
  for example with a diagonal `D`.

# Returns
1. `sol`: the solution `x`.
2. `lagr`: the `q` Lagrange multipliers.
3. `crval`: the criterion at the solution.
4. `iact`: a vector of size `q`, starting with the indices of the constraints active at the solution.
5. `nact`: the number of active constraints.
6. `iter`: the number of main iterations, and the number of constraints dropped after they became active.

An `ErrorException` is thrown when the constraints are inconsistent, or when `D` is not positive definite.
"""
solveQP(dmat::AbstractMatrix{T}, dvec::AbstractArray{T}, Amat::AbstractMatrix{T}, bvec::AbstractArray{T}; meq::Int=0, factorized::Bool=false) where {T} =
    solveQP!(Matrix(dmat), Vector(dvec), Matrix(Amat), Vector(bvec); meq=meq, factorized=factorized)

"""
    solveQP!(dmat, dvec, Amat, bvec; meq=0, factorized=false)

Same as [`solveQP`](@ref) without copy of the arguments: `dmat` is overwritten, `dvec` contains the unconstrained solution on exit,
and the entries of `Amat` and `bvec` corresponding to equality constraints may have their sign changed.
"""
function solveQP!(dmat::AbstractMatrix{T}, dvec::AbstractArray{T}, Amat::AbstractMatrix{T}, bvec::AbstractArray{T};
    meq::Int=0, factorized::Bool=false) where {T}
    size(Amat, 1) == length(dvec) || throw(DimensionMismatch("Amat must have as many rows as the length of dvec, $(length(dvec)), got $(size(Amat, 1))"))
    return solve!(dmat, dvec, DenseConstraints(Amat), bvec, meq, factorized)
end

"""
    solveQPcompact(dmat, dvec, Amat, Aind, bvec; meq=0, factorized=false) -> (sol, lagr, crval, iact, nact, iter)

Same as [`solveQP`](@ref) for sparse constraints. The constraint matrix `A` is given in compact form by

- `Amat`: an `l×q` matrix, where `Amat[k, i]` is the `k`-th non-zero element of the column `i` of `A`.
- `Aind`: an `(l+1)×q` matrix, where `Aind[1, i]` is the number of non-zero elements in the column `i` of `A`,
  and `Aind[k+1, i]` is the row of the `k`-th one.

Both are created from a Julia sparse matrix by [`convertSparse`](@ref).
"""
solveQPcompact(dmat::AbstractMatrix{T}, dvec::AbstractArray{T}, Amat::AbstractMatrix{T}, Aind::AbstractMatrix{Int}, bvec::AbstractArray{T};
    meq::Int=0, factorized::Bool=false) where {T} =
    solveQPcompact!(Matrix(dmat), Vector(dvec), Matrix(Amat), Aind, Vector(bvec); meq=meq, factorized=factorized)

"""
    solveQPcompact!(dmat, dvec, Amat, Aind, bvec; meq=0, factorized=false)

Same as [`solveQPcompact`](@ref) without copy of the arguments, which are modified as described in [`solveQP!`](@ref). `Aind` is not modified.
"""
function solveQPcompact!(dmat::AbstractMatrix{T}, dvec::AbstractArray{T}, Amat::AbstractMatrix{T}, Aind::AbstractMatrix{Int}, bvec::AbstractArray{T};
    meq::Int=0, factorized::Bool=false) where {T}
    size(Aind) == (size(Amat, 1) + 1, size(Amat, 2)) ||
        throw(DimensionMismatch("Aind must have one more row than Amat and the same number of columns, got sizes $(size(Aind)) and $(size(Amat))"))
    return solve!(dmat, dvec, CompactConstraints(Amat, Aind), bvec, meq, factorized)
end

function solve!(dmat, dvec, C::ConstraintMatrix, bvec, meq::Int, factorized::Bool)
    n = length(dvec)
    q = nconstraints(C)
    size(dmat) == (n, n) || throw(DimensionMismatch("dmat must be square, of the size of dvec, $n, got $(size(dmat))"))
    length(bvec) == q || throw(DimensionMismatch("bvec must have one entry per constraint, got $(length(bvec)) for $q constraints"))
    0 <= meq <= q || throw(ArgumentError("the number of equalities meq must be between 0 and $q, got $meq"))

    status, S = dualActiveSet!(dmat, dvec, C, bvec, meq, factorized)
    status == QP_INFEASIBLE && error("constraints are inconsistent, no solution!")
    status == QP_NOT_POSITIVE_DEFINITE && error("matrix D in quadratic function is not positive definite!")
    return S.x, multipliers(S), S.value, S.active, S.nactive, [S.additions, S.deletions]
end
