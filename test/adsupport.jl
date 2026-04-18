using ForwardDiff
using GoldfarbIdnaniSolver
using Test

@testset "ADSupport" begin
    @testset "solveQP supports ForwardDiff without constraints" begin
        f(theta) = begin
            dmat = [2.0 0.0; 0.0 3.0]
            dvec = [theta, theta^2]
            amat = zeros(2, 0)
            bvec = zeros(0)
            sol, lagr, crval, iact, nact, iter = solveQP(dmat, dvec, amat, bvec)
            return sum(sol)
        end

        theta0 = 1.2
        expected_value = theta0 / 2 + theta0^2 / 3
        expected_derivative = 1 / 2 + 2 * theta0 / 3

        @test isapprox(f(theta0), expected_value, atol = 1e-12)
        @test isapprox(ForwardDiff.derivative(f, theta0), expected_derivative, atol = 1e-10)
    end

    @testset "solveQP supports ForwardDiff with an active inequality" begin
        g(theta) = begin
            dmat = [1.0;;]
            dvec = [0.0]
            amat = [1.0;;]
            bvec = [theta]
            sol, lagr, crval, iact, nact, iter = solveQP(dmat, dvec, amat, bvec)
            return sol[1]
        end

        theta0 = 1.5
        @test isapprox(g(theta0), theta0, atol = 1e-12)
        @test isapprox(ForwardDiff.derivative(g, theta0), 1.0, atol = 1e-10)
    end

    @testset "solveQP! accepts pre-promoted dual inputs" begin
        theta0 = ForwardDiff.Dual(1.5, 1.0)
        dmat = [one(theta0) zero(theta0); zero(theta0) one(theta0)]
        dvec = [theta0, zero(theta0)]
        amat = [one(theta0); zero(theta0);;]
        bvec = [theta0]

        sol, lagr, crval, iact, nact, iter = solveQP!(copy(dmat), copy(dvec), copy(amat), copy(bvec))

        @test sol[1] isa typeof(theta0)
        @test ForwardDiff.value(sol[1]) == 1.5
        @test ForwardDiff.partials(sol[1], 1) == 1.0
    end

    @testset "solveQPcompact supports ForwardDiff with an active inequality" begin
        gcompact(theta) = begin
            dmat = [1.0;;]
            dvec = [0.0]
            amat = [1.0;;]
            aind = [1; 1;;]
            bvec = [theta]
            sol, lagr, crval, iact, nact, iter = solveQPcompact(dmat, dvec, amat, aind, bvec)
            return sol[1]
        end

        theta0 = 1.5
        @test isapprox(gcompact(theta0), theta0, atol = 1e-12)
        @test isapprox(ForwardDiff.derivative(gcompact, theta0), 1.0, atol = 1e-10)
    end

    @testset "solveQPcompact! accepts pre-promoted dual inputs" begin
        theta0 = ForwardDiff.Dual(1.5, 1.0)
        dmat = [one(theta0);;]
        dvec = [zero(theta0)]
        amat = [one(theta0);;]
        aind = [1; 1;;]
        bvec = [theta0]

        sol, lagr, crval, iact, nact, iter = solveQPcompact!(copy(dmat), copy(dvec), copy(amat), copy(aind), copy(bvec))

        @test sol[1] isa typeof(theta0)
        @test ForwardDiff.value(sol[1]) == 1.5
        @test ForwardDiff.partials(sol[1], 1) == 1.0
    end
end
