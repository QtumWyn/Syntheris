@testset "Training and validation experiments" begin
    # Perfectly predictable transitions
    train_loss, val_loss = SyntherisML.compare_train_validation(
        "ababababab", 0.8
    )

    @test isapprox(train_loss, 0.0)
    @test isapprox(val_loss, 0.0)

    # Validation contains unseen transitions
    train_loss, val_loss = SyntherisML.compare_train_validation(
        "abababcd", 0.75
    )

    @test isapprox(train_loss, 0.0)
    @test val_loss == Inf

    # Both datasets contain familiar transitions
    train_loss, val_loss = SyntherisML.compare_train_validation(
        "abacabac", 0.5
    )

    @test isapprox(train_loss, 2 * log(2) / 3)
    @test isapprox(val_loss, 2 * log(2) / 3)
end

