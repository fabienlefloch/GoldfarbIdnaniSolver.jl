# Dual active set algorithm, a port of the Fortran routines qpgen1 and qpgen2 of quadprog.
#
# Julia port
#   Copyright (C) 2021 Fabien Le Floc'h <fabien@2ipi.com>
# Original Fortran code
#   Copyright (C) 1995-2010 Berwin A. Turlach <Berwin.Turlach@gmail.com>

@enum QPStatus QP_SOLVED QP_INFEASIBLE QP_NOT_POSITIVE_DEFINITE

"""
State of the dual active set iterations.

With `N` the normals of the active constraints and `D = LLᵀ`, the algorithm maintains the factorization `L⁻¹N = Q [R; 0]`
through `J = L⁻ᵀQ` and the upper triangular `R`.
"""
mutable struct ActiveSet{T,MT<:AbstractMatrix{T}}
    J::MT
    R::Matrix{T}
    x::Vector{T}      # primal solution
    u::Vector{T}      # multipliers of the active constraints, followed by the one of the entering constraint
    active::Vector{Int}
    nactive::Int
    slack::Vector{T}  # aᵢᵀx - bᵢ, non-positive for an equality
    norms::Vector{T}  # Euclidean norms of the constraint normals
    d::Vector{T}      # Jᵀn⁺, with n⁺ the normal of the entering constraint
    z::Vector{T}      # step direction in the primal space
    r::Vector{T}      # step direction in the dual space (negated)
    value::T                # criterion at x
    additions::Int          # number of main iterations
    deletions::Int          # number of constraints dropped after they became active
end

function ActiveSet(J::AbstractMatrix{T}, x::Vector{T}, value::T, C::ConstraintMatrix{T}) where {T}
    n = length(x)
    q = nconstraints(C)
    m = min(n, q)
    norms = T[sqrt(checknan(sumabs2column(C, i))) for i = 1:q]
    return ActiveSet{T,typeof(J)}(J, zeros(T, m, m), x, zeros(T, m + 1), zeros(Int, q), 0, zeros(T, q), norms,
        zeros(T, n), zeros(T, n), zeros(T, m), value, 0, 0)
end

checknan(x) = isnan(x) ? throw(DomainError(x)) : x

# 0/0 is zero here
ratio(x::T, y::T) where {T} = iszero(x) ? zero(T) : x / y

"""
    dualActiveSet!(D, d, C, b, meq, factorized) -> (status, state)

Minimize `-dᵀx + ½ xᵀDx` subject to the constraints `C`, `b`, of which the first `meq` are equalities. `D` is overwritten,
`d` contains the unconstrained solution on exit, and the signs of the equality constraints may be changed in `C` and `b`.
"""
function dualActiveSet!(D::AbstractMatrix{T}, d::AbstractVector{T}, C::ConstraintMatrix{T}, b::AbstractVector{T}, meq::Int, factorized::Bool) where {T}
    linear = Vector{T}(d)
    solved = solveUnconstrained!(D, d, factorized)
    x = solved ? Vector{T}(d) : zeros(T, length(d))
    value = -sum(linear .* x) / 2
    S = ActiveSet(D, x, value, C)
    solved || return QP_NOT_POSITIVE_DEFINITE, S

    # We deviate here from the original Fortran code, which is based on a guess due to Powell.
    tolerance = 2 * eps(T)
    while true
        S.additions += 1
        updateSlacks!(S, C, b, meq, tolerance)
        entering = mostViolated(S)
        entering == 0 && return QP_SOLVED, S
        enterConstraint!(S, C, b, entering, meq, tolerance) || return QP_INFEASIBLE, S
    end
end

"""
Overwrite `d` with the unconstrained solution `D⁻¹d` and `D` with `R⁻¹` where `D = RᵀR`.
When `factorized`, `D` already contains `R⁻¹`. Return false if `D` is not positive definite.
"""
function solveUnconstrained!(D::AbstractMatrix{T}, d::AbstractVector{T}, factorized::Bool) where {T}
    if factorized
        n = length(d)
        y = zeros(T, n)
        for j = 1:n, i = 1:j
            y[j] += D[i, j] * d[i]
        end
        for j = 1:n
            d[j] = zero(T)
            for i = j:n
                d[j] += D[j, i] * y[i]
            end
        end
    else
        choleskyUpper!(D) || return false
        solveCholesky!(D, d)
        invertUpper!(D)
    end
    for j in axes(D, 2), i = j+1:size(D, 1)
        D[i, j] = zero(T)
    end
    return true
end

"""
Slack of the constraint `i` at `x`. The normal of an equality is oriented such that its slack is never positive:
an equality not satisfied is always a violated inequality.
"""
function constraintSlack!(C::ConstraintMatrix{T}, b::AbstractVector{T}, x::Vector{T}, i::Int, meq::Int, tolerance::T) where {T}
    s = dotcolumn(C, i, x, -b[i])
    if abs(s) < tolerance
        s = zero(T)
    end
    if i <= meq && s > zero(T)
        negatecolumn!(C, i)
        b[i] = -b[i]
        s = -s
    end
    return s
end

function updateSlacks!(S::ActiveSet{T}, C::ConstraintMatrix{T}, b::AbstractVector{T}, meq::Int, tolerance::T) where {T}
    for i in eachindex(S.slack)
        S.slack[i] = constraintSlack!(C, b, S.x, i, meq, tolerance)
    end
    # safeguard against rounding errors
    for k = 1:S.nactive
        S.slack[S.active[k]] = zero(T)
    end
end

"Index of the constraint with the largest violation relative to the norm of its normal, zero if all are satisfied."
function mostViolated(S::ActiveSet{T}) where {T}
    index = 0
    worst = zero(T)
    for i in eachindex(S.slack)
        if S.slack[i] < worst * S.norms[i]
            index = i
            worst = ratio(S.slack[i], S.norms[i])
        end
    end
    return index
end

"""
Move to the closest point where the constraint `p` is satisfied, dropping the active constraints which block the way,
and add `p` to the active set. Return false if there is no such point.
"""
function enterConstraint!(S::ActiveSet{T}, C::ConstraintMatrix{T}, b::AbstractVector{T}, p::Int, meq::Int, tolerance::T) where {T}
    while true
        updateDirections!(S, C, p)
        dualStep, blocking = maxDualStep(S, meq)
        if sum(abs2, S.z) <= tolerance
            # No step in the primal space makes the constraint feasible: step in the dual space only.
            blocking == 0 && return false
            stepDual!(S, dualStep)
        else
            slope = dotcolumn(C, p, S.z)
            fullStep = ratio(-S.slack[p], slope)
            isFull = blocking == 0 || !(dualStep < fullStep)
            t = isFull ? fullStep : dualStep
            @. S.x += t * S.z
            S.value += t * slope * (t / 2 + S.u[S.nactive+1])
            stepDual!(S, t)
            if isFull
                addConstraint!(S, p)
                return true
            end
            S.slack[p] = constraintSlack!(C, b, S.x, p, meq, zero(T))
        end
        dropConstraint!(S, blocking)
    end
end

"Compute `d = Jᵀn⁺`, the primal direction `z = J₂d₂` and the dual direction `r = R⁻¹d₁` for the entering constraint `p`."
function updateDirections!(S::ActiveSet{T}, C::ConstraintMatrix{T}, p::Int) where {T}
    J, R, d, z, r = S.J, S.R, S.d, S.z, S.r
    n = length(d)
    for i = 1:n
        d[i] = checknan(dotcolumn(C, p, view(J, :, i)))
    end
    fill!(z, zero(T))
    for j = S.nactive+1:n
        dj = d[j]
        @inbounds @simd for i = 1:n
            z[i] += J[i, j] * dj
        end
    end
    for i = S.nactive:-1:1
        s = d[i]
        for j = i+1:S.nactive
            s -= R[i, j] * r[j]
        end
        r[i] = checknan(ratio(s, R[i, i]))
    end
end

"""
Largest step in the dual space which keeps the multipliers of the active inequalities non-negative, and the position in the
active set of the constraint which limits it. The position is zero when the step is not limited.
"""
function maxDualStep(S::ActiveSet{T}, meq::Int) where {T}
    step = zero(T)
    blocking = 0
    for k = 1:S.nactive
        if S.active[k] > meq && S.r[k] > zero(T)
            t = ratio(S.u[k], S.r[k])
            if blocking == 0 || t < step
                step = t
                blocking = k
            end
        end
    end
    return step, blocking
end

function stepDual!(S::ActiveSet{T}, t::T) where {T}
    for k = 1:S.nactive
        S.u[k] -= t * S.r[k]
    end
    S.u[S.nactive+1] += t
end

"Givens rotation `(c, s, ρ)` such that `[c s; s -c] * [a, b] = [ρ, 0]`, with `c >= 0`."
function givens(a::T, b::T) where {T}
    ρ = checknan(copysign(max(abs(a), abs(b), sqrt(a^2 + b^2)), a))
    return ratio(a, ρ), ratio(b, ρ), ρ
end

"Apply the rotation `[c s; s -c]` to the pair `(a, b)`, with `ν = s / (1 + c)`."
@inline function rotate(a::T, b::T, c::T, s::T, ν::T) where {T}
    t = c * a + s * b
    return t, ν * (a + t) - b
end

"Apply the Givens rotation `(c, s)` to the columns `j-1` and `j` of `J`. The columns are only swapped when `c` is zero."
function rotateColumns!(J::AbstractMatrix{T}, j::Int, c::T, s::T) where {T}
    if iszero(c)
        for i in axes(J, 1)
            J[i, j-1], J[i, j] = J[i, j], J[i, j-1]
        end
    else
        ν = s / (one(T) + c)
        @inbounds @simd for i in axes(J, 1)
            J[i, j-1], J[i, j] = rotate(J[i, j-1], J[i, j], c, s, ν)
        end
    end
end

"Add the constraint `p` to the active set: the vector `d`, with its last elements rotated to zero, is the new column of `R`."
function addConstraint!(S::ActiveSet{T}, p::Int) where {T}
    d = S.d
    S.nactive += 1
    k = S.nactive
    S.active[k] = p
    for i = length(d):-1:k+1
        iszero(d[i]) && continue
        c, s, ρ = givens(d[i-1], d[i])
        # d[i] is negligible compared to d[i-1]
        c == one(T) && continue
        # The columns are swapped without change of sign when c is zero. The sign of s, instead of s, avoids some infinite loops.
        d[i-1] = iszero(c) ? ρ * sign(s) : ρ
        rotateColumns!(S.J, i, c, s)
    end
    for i = 1:k
        S.R[i, k] = d[i]
    end
end

"Drop the constraint at position `k` of the active set, and restore the triangular form of `R`."
function dropConstraint!(S::ActiveSet{T}, k::Int) where {T}
    R, u, active = S.R, S.u, S.active
    for j = k:S.nactive-1
        # Rotate R[j+1, j+1] to zero, then shift the column j+1 to the column j.
        if !iszero(R[j+1, j+1])
            c, s, _ = givens(R[j, j+1], R[j+1, j+1])
            if c != one(T)
                rotateRows!(R, j + 1, j+1:S.nactive, c, s)
                rotateColumns!(S.J, j + 1, c, s)
            end
        end
        for i = 1:j
            R[i, j] = R[i, j+1]
        end
        u[j] = u[j+1]
        active[j] = active[j+1]
    end
    last = S.nactive
    u[last] = u[last+1]
    u[last+1] = zero(T)
    active[last] = 0
    S.nactive -= 1
    S.deletions += 1
end

"Apply the Givens rotation `(c, s)` to the rows `i-1` and `i` of `R`, for the given `columns`. The rows are only swapped when `c` is zero."
function rotateRows!(R::AbstractMatrix{T}, i::Int, columns, c::T, s::T) where {T}
    if iszero(c)
        for j in columns
            R[i-1, j], R[i, j] = R[i, j], R[i-1, j]
        end
    else
        ν = s / (one(T) + c)
        for j in columns
            R[i-1, j], R[i, j] = rotate(R[i-1, j], R[i, j], c, s, ν)
        end
    end
end

"Lagrange multipliers of all the constraints, zero for those not active."
function multipliers(S::ActiveSet{T}) where {T}
    λ = zeros(T, length(S.active))
    for k = 1:S.nactive
        λ[S.active[k]] = S.u[k]
    end
    return λ
end
