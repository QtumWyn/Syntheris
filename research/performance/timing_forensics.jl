#!/usr/bin/env julia
# Run against the current model package. This is a diagnostic harness, not a
# replacement for Experiment 029 or the strict allocation regression suite.
using SyntherisML, Random, LinearAlgebra, Statistics, Dates, TOML, Printf

function forensics_rng(N::Int)
    rng = MersenneTwister(42)
    Random.shuffle!(rng, collect(1:N))
    return rng
end

function forensics_parameters(::Type{T}, base, dimension_first::Bool) where {T<:AbstractFloat}
    embeddings = T.(base[1])
    dimension_first && (embeddings = permutedims(embeddings))
    return (embeddings, T.(base[2]), T.(base[3]), T.(base[4]), T.(base[5]))
end

function forensics_session!(::Val{Preallocated}, training, workspace, p::P,
        X, y, η::T, B::Int, shuffle_batches::Bool, rng::R) where {Preallocated,P<:Tuple,T<:AbstractFloat,R<:AbstractRNG}
    if Preallocated
        return SyntherisML.context_train!(training, workspace, p..., X, y;
            epochs=length(training.history), batch_size=B, learning_rate=η,
            shuffle=shuffle_batches, rng=rng)
    end
    return SyntherisML.context_train!(workspace, p..., X, y;
        epochs=length(training.history), batch_size=B, learning_rate=η,
        shuffle=shuffle_batches, rng=rng)
end

function forensics_measure!(driver::Val, training, workspace, p::P, X, y, η::T,
        B::Int, shuffle_batches::Bool, rng::R) where {P<:Tuple,T<:AbstractFloat,R<:AbstractRNG}
    result = @timed forensics_session!(driver, training, workspace, p, X, y, η, B, shuffle_batches, rng)
    return (history=result.value, time_ns=result.time * 1e9, bytes=result.bytes, gc_ns=result.gctime * 1e9)
end

function make_forensics_case(::Type{T}, dimension_first, mode, base, X, y, B, epochs) where {T<:AbstractFloat}
    V, C, D, F = 65, 8, 32, 128
    p = forensics_parameters(T, base, dimension_first)
    w = SyntherisML.ContextWorkspace(T,V,C,D,F,B; dimension_first)
    training = SyntherisML.ContextTrainingWorkspace(T,epochs,length(y))
    η = T(0.1)
    # Establish parity and warm both instrumented code paths before the experiment.
    conventional = deepcopy(p)
    expected = copy(forensics_session!(Val(false),training,w,conventional,X,y,η,B,mode,forensics_rng(length(y))))
    preallocated = deepcopy(p)
    actual = forensics_session!(Val(true),training,w,preallocated,X,y,η,B,mode,forensics_rng(length(y)))
    actual == expected && preallocated == conventional && all(isfinite, actual) ||
        error("Numerical parity failed before timing: $T DF=$dimension_first shuffle=$mode")
    for driver in (Val(false), Val(true))
        forensics_measure!(driver,training,w,deepcopy(p),X,y,η,B,mode,forensics_rng(length(y)))
    end
    return (; precision=string(T), dimension_first, mode, p, w, training, η,
        expected, expected_parameters=conventional)
end

function measure_case!(case, preallocated::Bool, X, y, B, round, order_position)
    p = deepcopy(case.p)
    rng = forensics_rng(length(y))
    # No forced GC between samples: preserve a natural mixed execution order.
    result = forensics_measure!(Val(preallocated),case.training,case.w,p,X,y,case.η,B,case.mode,rng)
    result.history == case.expected && p == case.expected_parameters || error("Parity failed during round $round")
    return Dict{String,Any}(
        "round"=>round, "order_position"=>order_position, "precision"=>case.precision,
        "layout"=>(case.dimension_first ? "dimension_first" : "token_first"),
        "shuffle"=>case.mode, "driver"=>(preallocated ? "preallocated" : "conventional"),
        "time_ns"=>result.time_ns, "memory_bytes"=>result.bytes, "gc_ns"=>result.gc_ns,
        "exact_parity"=>true)
end

function git_metadata(root)
    try
        revision = strip(read(`git -C $root rev-parse HEAD`, String))
        dirty = !isempty(strip(read(`git -C $root status --porcelain`, String)))
        return Dict("revision"=>revision,"dirty"=>dirty)
    catch
        return Dict("revision"=>"unknown","dirty"=>"unknown")
    end
end

function forensics_main(args=ARGS)
    length(args) <= 3 || throw(ArgumentError("Usage: timing_forensics.jl [rounds=10] [epochs=100] [blas_threads=8]"))
    rounds = length(args) >= 1 ? parse(Int,args[1]) : 10
    epochs = length(args) >= 2 ? parse(Int,args[2]) : 100
    threads = length(args) >= 3 ? parse(Int,args[3]) : 8
    rounds > 0 && epochs > 0 && threads > 0 || throw(ArgumentError("Counts must be positive"))
    BLAS.set_num_threads(threads)
    V,C,D,F,B,N = 65,8,32,128,256,4103
    seed = 2725
    rng = MersenneTwister(seed)
    X = Int32.(rand(rng,0:(V-1),C,N))
    y = Int32.(rand(rng,0:(V-1),N))
    original_X, original_y = copy(X), copy(y)
    init = MersenneTwister(42)
    # Same underlying initial values in both precisions for this diagnostic.
    base = (0.05f0 .* randn(init,Float32,V,D), 0.05f0 .* randn(init,Float32,F,C*D),
        zeros(Float32,F), 0.05f0 .* randn(init,Float32,V,F), zeros(Float32,V))
    cases = [make_forensics_case(T,df,mode,base,X,y,B,epochs)
        for T in (Float32,Float64) for df in (false,true) for mode in (false,true)]
    order_rng = MersenneTwister(2905)
    first_driver = rand(order_rng,Bool,length(cases))
    records = Dict{String,Any}[]
    println("SYNTHERIS timing forensics | $rounds rounds | $epochs epochs | BLAS $(BLAS.get_num_threads())")
    for round in 1:rounds
        position = 0
        # Interleave precision/layout/mode groups, then run the driver pair back-to-back.
        for i in randperm(order_rng,length(cases))
            first = isodd(round) ? first_driver[i] : !first_driver[i]
            for driver in (first,!first)
                position += 1
                push!(records,measure_case!(cases[i],driver,X,y,B,round,position))
            end
        end
        println("Completed paired round $round/$rounds")
    end
    X == original_X && y == original_y || error("Training inputs changed")
    summaries = Dict{String,Any}[]
    for case in cases
        layout = case.dimension_first ? "dimension_first" : "token_first"
        select = r -> r["precision"] == case.precision && r["layout"] == layout && r["shuffle"] == case.mode
        conventional = sort(filter(r -> select(r) && r["driver"] == "conventional", records); by=r->r["round"])
        preallocated = sort(filter(r -> select(r) && r["driver"] == "preallocated", records); by=r->r["round"])
        a = [r["time_ns"] for r in conventional]
        b = [r["time_ns"] for r in preallocated]
        ratio = a ./ b
        push!(summaries,Dict{String,Any}("precision"=>case.precision,"layout"=>layout,"shuffle"=>case.mode,
            "conventional_median_ns"=>median(a),"preallocated_median_ns"=>median(b),
            "paired_median_speedup"=>median(ratio),"paired_minimum_speedup"=>minimum(ratio),
            "paired_maximum_speedup"=>maximum(ratio),"preallocated_examples_per_second"=>epochs*N*1e9/median(b)))
        @printf("%s | %s | shuffle=%s | %.3f -> %.3f ms | paired median %.3fx\n",case.precision,layout,string(case.mode),median(a)/1e6,median(b)/1e6,median(ratio))
    end
    precision_comparisons = Dict{String,Any}[]
    for layout in ("token_first","dimension_first"), mode in (false,true), driver in ("conventional","preallocated")
        select = r -> r["layout"] == layout && r["shuffle"] == mode && r["driver"] == driver
        fp32 = sort(filter(r -> select(r) && r["precision"] == "Float32", records); by=r->r["round"])
        fp64 = sort(filter(r -> select(r) && r["precision"] == "Float64", records); by=r->r["round"])
        ratios = [a["time_ns"] / b["time_ns"] for (a,b) in zip(fp32,fp64)]
        push!(precision_comparisons, Dict{String,Any}("layout"=>layout,"shuffle"=>mode,"driver"=>driver,
            "fp32_over_fp64_median_ratio"=>median(ratios),"round_ratios"=>ratios))
        @printf("FP32 / FP64 | %s | shuffle=%s | %s | median round ratio %.3fx\n",layout,string(mode),driver,median(ratios))
    end
    root = normpath(joinpath(@__DIR__,"..",".."))
    stamp = Dates.now(Dates.UTC)
    out = joinpath(@__DIR__,"timing_forensics")
    mkpath(out)
    path = joinpath(out,Dates.format(stamp,dateformat"yyyymmdd-HHMMSS")*"-paired-timing.toml")
    isfile(path) && error("Output already exists: $path")
    record = Dict{String,Any}(
        "schema_version"=>1,"record_type"=>"paired_timing_forensics","timestamp_utc"=>string(stamp),
        "measurement_method"=>"Base.@timed; one complete session per sample",
        "ordering"=>"random case order each round; adjacent driver pairs; alternating first driver",
        "gc_policy"=>"no forced GC between samples","rounds"=>rounds,"epochs"=>epochs,
        "dataset_size"=>N,"batch_size"=>B,"vocabulary_size"=>V,"context_length"=>C,"embedding_dim"=>D,"hidden_units"=>F,
        "dataset_seed"=>seed,"parameter_seed"=>42,"training_seed"=>42,"ordering_seed"=>2905,
        "rng_warmup"=>"shuffle scratch vector once","learning_rate"=>0.1,
        "environment"=>Dict("architecture"=>string(Sys.ARCH),"cpu"=>string(Sys.CPU_NAME),
            "cpu_model"=>Sys.cpu_info()[1].model,"operating_system"=>string(Sys.KERNEL),"cpu_threads"=>Sys.CPU_THREADS,
            "julia_version"=>string(VERSION),"julia_threads"=>Threads.nthreads(),"blas_threads"=>BLAS.get_num_threads(),"blas_config"=>string(BLAS.get_config())),
        "git"=>git_metadata(root),"samples"=>records,"summaries"=>summaries,"precision_comparisons"=>precision_comparisons)
    open(path,"w") do io
        TOML.print(io,record; sorted=true)
    end
    println("Saved: ",path)
    println("Diagnostic timings only. Use the ZERO HEAP tests for the allocation contract.")
    return path
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    forensics_main()
end
