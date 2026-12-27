# Dense kernels on the upper triangle, after the LINPACK routines dpofa, dposl and dpodi.
# They are generic in the element type, for high precision floats.

"dot product of the first `n` elements of the columns `j1` and `j2` of `A`"
@inline function dotcolumns(n::Int, A::AbstractMatrix{T}, j1::Int, j2::Int) where {T}
    s = zero(T)
    @inbounds @simd for i = 1:n
        s += A[i, j1] * A[i, j2]
    end
    return s
end

"""
    choleskyUpper!(A) -> Bool

Overwrite the upper triangle of the symmetric matrix `A` with `R` such that `A = RᵀR`.
Return false if `A` is not positive definite.
"""
function choleskyUpper!(A::AbstractMatrix{T}) where {T}
    for j in axes(A, 2)
        s = zero(T)
        for k = 1:j-1
            t = (A[k, j] - dotcolumns(k - 1, A, k, j)) / A[k, k]
            A[k, j] = t
            s += t^2
        end
        s = A[j, j] - s
        s > zero(T) || return false
        A[j, j] = sqrt(s)
    end
    return true
end

"Overwrite `b` with the solution of `RᵀR x = b`, `R` being the upper triangle of `A`."
function solveCholesky!(A::AbstractMatrix{T}, b::AbstractVector{T}) where {T}
    n = length(b)
    for k = 1:n
        s = zero(T)
        @inbounds @simd for i = 1:k-1
            s += A[i, k] * b[i]
        end
        b[k] = (b[k] - s) / A[k, k]
    end
    for k = n:-1:1
        b[k] /= A[k, k]
        t = b[k]
        @inbounds @simd for i = 1:k-1
            b[i] -= t * A[i, k]
        end
    end
    return b
end

"Overwrite the upper triangle `R` of `A` with its inverse."
function invertUpper!(A::AbstractMatrix{T}) where {T}
    n = size(A, 1)
    for k = 1:n
        A[k, k] = one(T) / A[k, k]
        t = -A[k, k]
        @inbounds @simd for i = 1:k-1
            A[i, k] *= t
        end
        for j = k+1:n
            t = A[k, j]
            A[k, j] = zero(T)
            @inbounds @simd for i = 1:k
                A[i, j] += t * A[i, k]
            end
        end
    end
    return A
end
