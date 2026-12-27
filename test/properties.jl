using Random

# Karush-Kuhn-Tucker conditions of min -d'x + x'Dx/2 with A'x >= b, the first meq being equalities
function testKKT(D, d, A, b, meq, sol, lagr, crval; atol=1e-7)
    slack = A' * sol - b
    inequalities = meq+1:length(b)
    @test all(abs.(slack[1:meq]) .<= atol)
    @test all(slack[inequalities] .>= -atol)
    @test all(lagr[inequalities] .>= 0)
    @test all(abs.(lagr .* slack) .<= atol)
    @test isapprox(crval, -d'sol + sol'D * sol / 2, atol=atol)
    # the multipliers of the equalities are up to a sign
    active = findall(!iszero, lagr)
    gradient = D * sol - d
    λ = isempty(active) ? zeros(0) : A[:, active] \ gradient
    @test isapprox(A[:, active] * λ, gradient, atol=atol)
end

@testset "KKT" begin
    rng = MersenneTwister(1)
    for meq in 0:2, n in (3, 8), q in (4, 12)
        B = randn(rng, n, n)
        D = B'B + I
        d = 5 * randn(rng, n)
        A = Matrix(sprandn(rng, n, q, 0.7)) + [i == j for i = 1:n, j = 1:q]
        b = A' * randn(rng, n) - [i <= meq ? 0.0 : rand(rng) for i = 1:q] # feasible
        arguments = deepcopy((D, d, A, b))
        amat, aind = convertSparse(sparse(A))
        compact = deepcopy((amat, aind))
        Rinv = Matrix(inv(cholesky(Symmetric(D)).U))

        sol, lagr, crval, iact, nact, iter = solveQP(D, d, A, b, meq=meq)
        testKKT(D, d, A, b, meq, sol, lagr, crval)
        for other in (solveQP(Rinv, d, A, b, meq=meq, factorized=true),
            solveQPcompact(D, d, amat, aind, b, meq=meq),
            solveQPcompact(Rinv, d, amat, aind, b, meq=meq, factorized=true))
            @test isapprox(other[1], sol, atol=1e-8)
            @test sort(other[4][1:other[5]]) == sort(iact[1:nact])
        end
        # the arguments are not modified, including the equalities
        @test (D, d, A, b) == arguments
        @test (amat, aind) == compact
    end
end

@testset "BigFloat" begin
    D = big.([4.0 -2.0; -2.0 4.0])
    sol, _ = solveQP(D, big.([-6.0, 0.0]), big.([1.0 0.0 1.0; 0.0 1.0 1.0]), big.([0.0, 0.0, 2.0]))
    @test sol isa Vector{BigFloat}
    @test isapprox(sol, [0.5, 1.5], atol=1e-60)
end

@testset "Errors" begin
    D = [1.0 0.0; 0.0 1.0]
    d = [1.0, 1.0]
    A = [1.0 -1.0; 0.0 0.0]
    @test_throws ErrorException solveQP(D, d, A, [1.0, 1.0]) # x >= 1 and x <= -1
    @test_throws ErrorException solveQP(-D, d, A, [-1.0, -1.0])
    @test_throws DimensionMismatch solveQP(D, d, A, [1.0])
    @test_throws DimensionMismatch solveQP(D, [1.0], A, [1.0, 1.0])
    @test_throws DimensionMismatch solveQP(D, d, A', [1.0, 1.0, 1.0])
    @test_throws ArgumentError solveQP(D, d, A, [1.0, 1.0], meq=3)
    # no non-zero coefficient: 0 >= b
    amat, aind = convertSparse(spzeros(2, 2))
    @test solveQPcompact(D, d, amat, aind, [-1.0, 0.0])[1] == d
    @test_throws ErrorException solveQPcompact(D, d, amat, aind, [-1.0, 1.0])
end
