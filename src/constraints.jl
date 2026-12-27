# Storage of the constraint normals, the columns of A. The solver only accesses A through
# `nconstraints`, `sumabs2column`, `dotcolumn` and `negatecolumn!`.

abstract type ConstraintMatrix{T} end

"Constraint normals stored as the columns of a dense `n×q` matrix."
struct DenseConstraints{T,M<:AbstractMatrix{T}} <: ConstraintMatrix{T}
    A::M
end

"""
Constraint normals in the compact format of quadprog: `index[1, i]` is the number `l` of non-zero elements of column `i`,
`index[2:l+1, i]` are their rows and `A[1:l, i]` their values.
"""
struct CompactConstraints{T,M<:AbstractMatrix{T},MI<:AbstractMatrix{Int}} <: ConstraintMatrix{T}
    A::M
    index::MI
end

nconstraints(C::ConstraintMatrix) = size(C.A, 2)

# number of stored elements of column i, and the row of the k-th one
@inline nstored(C::DenseConstraints, i::Int) = size(C.A, 1)
@inline row(::DenseConstraints, k::Int, i::Int) = k
@inline nstored(C::CompactConstraints, i::Int) = C.index[1, i]
@inline row(C::CompactConstraints, k::Int, i::Int) = C.index[k+1, i]

"Squared Euclidean norm of the normal of constraint `i`."
function sumabs2column(C::ConstraintMatrix{T}, i::Int) where {T}
    s = zero(T)
    for k = 1:nstored(C, i)
        s += C.A[k, i]^2
    end
    return s
end

"`init` plus the dot product of the normal of constraint `i` with the vector `v`."
function dotcolumn(C::ConstraintMatrix{T}, i::Int, v::AbstractVector{T}, init::T=zero(T)) where {T}
    s = init
    for k = 1:nstored(C, i)
        s += C.A[k, i] * v[row(C, k, i)]
    end
    return s
end

"Change the sign of the normal of constraint `i`."
function negatecolumn!(C::ConstraintMatrix, i::Int)
    for k = 1:nstored(C, i)
        C.A[k, i] = -C.A[k, i]
    end
    return C
end

"""
    convertSparse(A) -> (amat, aind)

Convert the sparse matrix `A`, whose columns are the constraint normals, to the compact format used by [`solveQPcompact`](@ref).
"""
function convertSparse(A::AbstractMatrix{T})::Tuple{Matrix{T},Matrix{Int}} where {T}
    rows = rowvals(A)
    vals = nonzeros(A)
    q = size(A, 2)
    maxnnz = maximum(i -> length(nzrange(A, i)), 1:q; init=0)
    amat = zeros(T, maxnnz, q)
    aind = zeros(Int, maxnnz + 1, q)
    for i = 1:q
        range = nzrange(A, i)
        aind[1, i] = length(range)
        for (k, p) in enumerate(range)
            aind[k+1, i] = rows[p]
            amat[k, i] = vals[p]
        end
    end
    return amat, aind
end
