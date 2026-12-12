# Syntheris Neural Observatory
# Reads architecture/experiment metadata from model_catalog.toml and generates
# a completely standalone HTML explorer plus one SVG per version.
# No third-party Julia packages. Requires the Julia TOML standard library.
#
# Run from the repo root:
#   julia research/visualizations/generate_network.jl

using TOML

struct LayerSpec
    name::String
    units::Int
    kind::Symbol
    detail::String
end

const VISIBLE_UNITS = 12
const SUPPORTED_ARCHITECTURES = Set([
    "statistical_bigram", "neural_bigram", "mlp_ngram", "vanilla_rnn", "gru", "transformer"
])

escape_xml(value) = replace(string(value),
    "&" => "&amp;", "<" => "&lt;", ">" => "&gt;", "\"" => "&quot;", "'" => "&#39;")

function visible_indices(count::Integer, cap::Integer=VISIBLE_UNITS)::Vector{Int}
    count > 0 || throw(ArgumentError("Layer sizes must be positive"))
    count <= cap && return collect(1:Int(count))
    return unique(round.(Int, range(1, Int(count); length=cap)))
end

is_measured(model) = get(model, "status", "") in ("trained", "archived")

function validate_model(model)
    id = String(model["id"])
    occursin(r"^[a-zA-Z0-9._-]+$", id) ||
        throw(ArgumentError("Unsafe model id: $id"))
    model["architecture"] in SUPPORTED_ARCHITECTURES ||
        throw(ArgumentError("Unsupported architecture for $id: $(model["architecture"])"))
    get(model, "status", "") in ("archived", "trained", "planned", "concept") ||
        throw(ArgumentError("Unknown status for $id"))
    if model["architecture"] in ("statistical_bigram", "neural_bigram", "mlp_ngram", "vanilla_rnn")
        Int(model["vocab_size"]) > 0 || throw(ArgumentError("$id needs a vocabulary"))
        Int(model["context_size"]) > 0 || throw(ArgumentError("$id needs positive context"))
    end
    if model["architecture"] in ("neural_bigram", "mlp_ngram", "vanilla_rnn")
        Int(model["embedding_dim"]) > 0 || throw(ArgumentError("$id needs positive embedding_dim"))
    end
    if model["architecture"] == "neural_bigram"
        Int(model["context_size"]) == 1 ||
            throw(ArgumentError("Neural bigram $id must have context_size 1"))
    elseif model["architecture"] == "vanilla_rnn"
        Int(model["hidden_dim"]) > 0 || throw(ArgumentError("Invalid recurrent width"))
        model["hidden_layers"] == [model["hidden_dim"]] || throw(DimensionMismatch("RNN hidden inventory"))
        Int(model["sequence_length"]) > 0 || throw(ArgumentError("Invalid training sequence length"))
        Int(model["context_size"]) == 1 || throw(ArgumentError("RNN consumes one token per step"))
    elseif model["architecture"] == "mlp_ngram"
        !isempty(get(model, "hidden_layers", Int[])) ||
            throw(ArgumentError("MLP $id needs at least one hidden layer"))
        all(x -> Int(x) > 0, model["hidden_layers"]) ||
            throw(ArgumentError("MLP $id must have positive hidden widths"))
    end
    return nothing
end

function architecture_layers(model)::Vector{LayerSpec}
    arch = model["architecture"]
    if arch == "statistical_bigram"
        v = Int(model["vocab_size"])
        return [
            LayerSpec("Input character", 1, :input, "Observed preceding character"),
            LayerSpec("Transition frequencies", v, :transition,
                "Empirical next-character distribution (counts, not neural weights)")
        ]
    end
    v = Int(model["vocab_size"])
    d = Int(model["embedding_dim"])
    ctx = Int(model["context_size"])
    if arch == "neural_bigram"
        return [
            LayerSpec("Input token", 1, :input, "One zero-based token ID"),
            LayerSpec("Embedding", d, :embedding, "Selected token embedding dimensions"),
            LayerSpec("Output logits", v, :output, "Output logits, one per vocabulary token")
        ]
    elseif arch == "mlp_ngram"
        layers = LayerSpec[
            LayerSpec("Context tokens", ctx, :context, "$(ctx) preceding token positions"),
            LayerSpec("Concatenated embeddings", ctx*d, :embedding_flat,
                "$(ctx) token embeddings × $d dimensions = $(ctx*d) features")
        ]
        for (i, h) in enumerate(model["hidden_layers"])
            push!(layers, LayerSpec("Hidden $i + $(get(model, "activation", "GELU"))", Int(h), :dense,
                "Nonlinear hidden layer $i"))
        end
        push!(layers, LayerSpec("Output logits", v, :output, "One logit per token"))
        return layers
    end
    throw(ArgumentError("No dense diagram for $arch"))
end

function parameter_breakdown(model)::Vector{Pair{String,Int}}
    arch = model["architecture"]
    if arch == "vanilla_rnn"
        return Pair{String,Int}[first(t) => prod(last(t)) for t in parameter_tensors(model)]
    end
    arch in ("neural_bigram", "mlp_ngram") || return Pair{String,Int}[]
    v = Int(model["vocab_size"])
    d = Int(model["embedding_dim"])
    rows = Pair{String,Int}["Shared embedding table" => v*d]
    in_width = d
    if arch == "mlp_ngram"
        in_width *= Int(model["context_size"])
        for (i, width) in enumerate(model["hidden_layers"])
            h = Int(width)
            push!(rows, "Hidden layer $i (weights + bias)" => in_width*h + h)
            in_width = h
        end
    end
    push!(rows, "Output projection (weights + bias)" => in_width*v + v)
    return rows
end

function model_total(model)
    arch = model["architecture"]
    if arch == "statistical_bigram"
        return 0
    elseif arch in ("neural_bigram", "mlp_ngram", "vanilla_rnn")
        return sum(last(item) for item in parameter_breakdown(model); init=0)
    else
        return nothing
    end
end

function layer_color(kind::Symbol)::String
    kind in (:input, :context) && return "#efb34f"
    kind in (:embedding, :embedding_flat) && return "#ad8cfa"
    kind == :dense && return "#61d0bf"
    kind == :transition && return "#ad8cfa"
    return "#ef7197"
end

function node_label(layer::LayerSpec, unit::Int)::String
    layer.kind == :input && return "x"
    layer.kind == :context && return "−$(layer.units - unit + 1)"
    layer.kind in (:output, :transition) && return string(unit - 1)
    return string(unit)
end

function node_detail(layer::LayerSpec, unit::Int, model)::String
    if layer.kind == :context
        return "Token at relative context position −$(layer.units-unit+1)"
    elseif layer.kind == :input
        return "Input: one token ID (zero-based)"
    elseif layer.kind == :embedding_flat
        width = Int(model["embedding_dim"])
        token_position = cld(unit, width)
        dim = mod1(unit, width)
        return "Flattened feature $unit: context position $token_position, embedding dimension $dim of $width"
    elseif layer.kind == :embedding
        return "Embedding dimension $unit of $(layer.units)"
    elseif layer.kind in (:transition, :output)
        return "$(layer.name): token ID $(unit-1) of $(layer.units)"
    else
        return "$(layer.name): unit $unit of $(layer.units)"
    end
end

function render_network_svg(model)::String
    layers = architecture_layers(model)
    displayed = [visible_indices(l.units) for l in layers]
    x_gap = 296
    width = 340 + (length(layers)-1)*x_gap
    height = max(870, 365 + maximum(length.(displayed))*43)
    x_at(i) = 165 + (i-1)*x_gap
    y_at(n, j) = height/2 + 8 + (j - (n+1)/2)*43
    total = model_total(model)
    proposed = !is_measured(model)
    if total === nothing
        total_text = "Parameter count not yet specified"
    elseif proposed
        total_text = "$(total) proposed parameters"
    else
        total_text = "$(total) trainable neural parameters"
    end
    if get(model, "status", "") == "planned"
        subtitle = "Architecture preview · not trained · displayed nodes sampled"
    else
        subtitle = "$(replace(model["architecture"], "_" => " ")) · context $(model["context_size"]) · displayed nodes sampled"
    end
    if model["architecture"] == "statistical_bigram"
        total_text = "Empirical bigram frequencies · no neural parameters"
    end

    io = IOBuffer()
    print(io, """<svg xmlns="http://www.w3.org/2000/svg" class="network-svg" viewBox="0 0 $width $height" role="img" aria-label="$(escape_xml(model["name"])) architecture">
      <title>$(escape_xml(model["name"])) architecture</title>
      <desc>Representational sample of network units. Count labels show actual layer dimensions. Not a neuron activity or weight-value map.</desc>
      <style>
        .edge { stroke:#b7b6d8; stroke-opacity:.19; stroke-width:1.1; fill:none; transition:stroke-opacity .16s; }
        .edge.lookup { stroke:#f0b957; stroke-dasharray:5 6; stroke-opacity:.42; }
        .edge.muted { stroke-opacity:.018; }
        .edge.active { stroke:#74f3e1; stroke-opacity:.95; stroke-width:2.8; }
        .node { cursor:pointer; }
        .node circle { stroke:#1b1629; stroke-width:3; }
        .node:hover circle, .node.selected circle { stroke:#f9edff; stroke-width:3.5; }
        .node text { font-family:system-ui,sans-serif; fill:#12101e; font-weight:700; pointer-events:none; }
        .heading { font-family:system-ui,sans-serif; fill:#f0e9ff; font-weight:700; text-anchor:middle; }
        .subheading { font-family:system-ui,sans-serif; fill:#a9a2c0; font-size:16px; text-anchor:middle; }
      </style>
      <rect width="$width" height="$height" fill="#100d1b"/>
      <text x="$(width/2)" y="56" fill="#dab5ff" text-anchor="middle" font-family="system-ui,sans-serif" font-weight="800" font-size="31">$(escape_xml(model["name"]))</text>
      <text x="$(width/2)" y="94" fill="#aaa2bd" text-anchor="middle" font-family="system-ui,sans-serif" font-size="16">$(escape_xml(subtitle))</text>
    """)
    for (i, layer) in enumerate(layers)
        x = x_at(i)
        println(io, "<text class=\"heading\" x=\"$x\" y=\"152\" font-size=\"21\">$(escape_xml(layer.name))</text>")
        label = "$(layer.units) units · $(length(displayed[i])) shown"
        if layer.kind == :context
            label = "$(layer.units) positions"
        elseif layer.kind == :input
            label = "token ID"
        end
        println(io, "<text class=\"subheading\" x=\"$x\" y=\"179\">$(escape_xml(label))</text>")
    end

    for i in 1:length(layers)-1
        left = displayed[i]
        right = displayed[i+1]
        lookup = (i == 1)
        style = lookup ? "edge lookup" : "edge"
        for (a, from_unit) in enumerate(left), (b, to_unit) in enumerate(right)
            if layers[i].kind == :context && layers[i+1].kind == :embedding_flat
                cld(to_unit, Int(model["embedding_dim"])) == from_unit || continue
            end
            source = "l$(i)-u$(from_unit)"
            target = "l$(i+1)-u$(to_unit)"
            x1, x2 = x_at(i)+21, x_at(i+1)-21
            y1, y2 = y_at(length(left), a), y_at(length(right), b)
            println(io, "<line class=\"$style\" data-source=\"$source\" data-target=\"$target\" x1=\"$x1\" y1=\"$y1\" x2=\"$x2\" y2=\"$y2\"/>")
        end
    end

    for (i, layer) in enumerate(layers)
        indices = displayed[i]
        for (j, unit) in enumerate(indices)
            x, y = x_at(i), y_at(length(indices), j)
            label = node_label(layer, unit)
            detail = escape_xml(node_detail(layer, unit, model))
            color = layer_color(layer.kind)
            println(io, "<g class=\"node\" data-node-id=\"l$(i)-u$(unit)\" data-detail=\"$detail\">")
            println(io, "<circle cx=\"$x\" cy=\"$y\" r=\"17\" fill=\"$color\"/>")
            println(io, "<text x=\"$x\" y=\"$(y+4)\" font-size=\"11\" text-anchor=\"middle\">$(escape_xml(label))</text>")
            println(io, "<title>$detail</title></g>")
        end
    end

    legend = model["architecture"] == "statistical_bigram" ?
        "Gold lines: empirical character transitions · Not a neural network" :
        "Gold lines: embedding lookup · Gray lines: dense projections · Only visible connections drawn"
    println(io, """
      <rect x="27" y="$(height-132)" width="$(width-54)" height="92" rx="16" fill="#221c34" stroke="#584573"/>
      <text x="$(width/2)" y="$(height-94)" fill="#e4cdff" font-family="system-ui,sans-serif" text-anchor="middle" font-weight="700" font-size="22">$(escape_xml(total_text))</text>
      <text x="$(width/2)" y="$(height-66)" fill="#aaa4bd" font-family="system-ui,sans-serif" text-anchor="middle" font-size="13">$(escape_xml(legend))</text>
    </svg>""")
    return String(take!(io))
end

function render_concept_svg(model)::String
    arch = model["architecture"]
    steps = if arch == "gru"
        [("Token sequence", "one step at a time"),
         ("Embeddings", "learned token vectors"),
         ("GRU recurrent cell", "hidden state across time"),
         ("Output projection", "next-token logits")]
    else
        [("Token context", "causal sequence"),
         ("Token + position", "vector representations"),
         ("Causal attention", "look backward"),
         ("Feed-forward + residual", "feature transformation"),
         ("Output logits", "next-token prediction")]
    end
    width, height = 1130, 700
    n = length(steps)
    block_w = n == 4 ? 225 : 190
    x_gap = n == 4 ? 55 : 30
    left = (width - (n*block_w + (n-1)*x_gap))/2
    io = IOBuffer()
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" class="network-svg" viewBox="0 0 $width $height" role="img" aria-label="$(escape_xml(model["name"])) conceptual architecture">
      <rect width="$width" height="$height" fill="#100d1b"/>
      <text x="$(width/2)" y="78" fill="#dab5ff" font-family="system-ui,sans-serif" text-anchor="middle" font-size="34" font-weight="800">$(escape_xml(model["name"]))</text>
      <text x="$(width/2)" y="120" fill="#a9a2bc" font-family="system-ui,sans-serif" text-anchor="middle" font-size="18">Concept only · dimensions not finalized · no trained checkpoint</text>""")
    for (i,(title,description)) in enumerate(steps)
        x = left + (i-1)*(block_w+x_gap)
        fill = i == 1 ? "#4e3f67" : (i == n ? "#673e68" : "#2b2741")
        println(io, "<rect x=\"$x\" y=\"260\" width=\"$block_w\" height=\"170\" rx=\"20\" fill=\"$fill\" stroke=\"#8c71b6\"/>")
        println(io, "<text x=\"$(x+block_w/2)\" y=\"324\" text-anchor=\"middle\" fill=\"#f4eaff\" font-family=\"system-ui\" font-weight=\"700\" font-size=\"17\">$(escape_xml(title))</text>")
        println(io, "<text x=\"$(x+block_w/2)\" y=\"361\" text-anchor=\"middle\" fill=\"#c7b9dc\" font-family=\"system-ui\" font-size=\"13\">$(escape_xml(description))</text>")
        if i < n
            ax = x + block_w + 3
            println(io, "<path d=\"M $ax 345 h $(x_gap-9)\" stroke=\"#d7b3ff\" stroke-width=\"3\" fill=\"none\"/>")
            println(io, "<path d=\"M $(ax+x_gap-13) 339 l 9 6 -9 6\" stroke=\"#d7b3ff\" stroke-width=\"2\" fill=\"none\"/>")
        end
    end
    println(io, "<text x=\"$(width/2)\" y=\"552\" text-anchor=\"middle\" fill=\"#c9b9e6\" font-family=\"system-ui\" font-size=\"20\">Architecture blueprint, not an implemented network</text></svg>")
    return String(take!(io))
end

function render_rnn_svg(model)::String
    return """<svg xmlns="http://www.w3.org/2000/svg" class="network-svg" viewBox="0 0 1130 700" role="img" aria-label="Vanilla recurrent network schematic"><rect width="1130" height="700" fill="#100d1b"/><g font-family="system-ui,sans-serif" text-anchor="middle" fill="#eee6f7"><text x="565" y="65" font-size="33" font-weight="700">Syntheris-0.3 · Vanilla RNN</text><text x="565" y="105" font-size="16" fill="#b9a7d4">One recurrent timestep · shared parameters across time</text><g stroke="#8c71b6" stroke-width="2"><rect x="40" y="295" width="190" height="105" rx="14" fill="#30243d"/><rect x="300" y="295" width="190" height="105" rx="14" fill="#30243d"/><rect x="570" y="295" width="190" height="105" rx="14" fill="#173b39"/><rect x="850" y="295" width="230" height="105" rx="14" fill="#3e2746"/><rect x="570" y="145" width="190" height="90" rx="14" fill="#29283f"/></g><g font-size="19" font-weight="700"><text x="135" y="333">Input byte</text><text x="395" y="333">Embedding</text><text x="665" y="333">Current state</text><text x="965" y="333">Output logits</text><text x="665" y="180">Previous state</text></g><g font-size="15" fill="#c7b9dc"><text x="135" y="365">$(model["vocab_size"]) possible IDs</text><text x="395" y="365">$(model["embedding_dim"]) dimensions</text><text x="665" y="365">$(model["hidden_dim"]) tanh units</text><text x="965" y="365">$(model["vocab_size"]) byte scores</text><text x="665" y="209">$(model["hidden_dim"]) units at t−1</text></g><g stroke="#c7a0ff" stroke-width="3" fill="none"><path d="M230 347 H300 l-9 -6 m9 6 l-9 6"/><path d="M490 347 H570 l-9 -6 m9 6 l-9 6"/><path d="M760 347 H850 l-9 -6 m9 6 l-9 6"/><path d="M665 235 V295 l-6 -9 m6 9 l6 -9"/><path d="M760 390 H805 V190 H760 l9 -6 m-9 6 l9 6" stroke-dasharray="5 5"/></g><g font-size="13" fill="#d5c6f1"><text x="265" y="278">E</text><text x="530" y="278">Wₓ</text><text x="805" y="278">Wᵧ</text><text x="628" y="265">Wₕ</text><text x="930" y="178">State carried to next step</text></g><text x="565" y="482" font-size="24">hₜ = tanh(Wₓ eₜ + Wₕ hₜ₋₁ + bₕ)</text><text x="565" y="522" font-size="21">zₜ = Wᵧ hₜ + bᵧ</text><text x="565" y="606" font-size="23" fill="#d5b8ff">$(model_total(model)) trainable parameters · six tensors</text><text x="565" y="637" font-size="14" fill="#a9a2bc">Schematic only. Full neural web renders every parameter position; no learned values invented.</text></g></svg>"""
end

function render_svg(model)::String
    model["architecture"] == "vanilla_rnn" && return render_rnn_svg(model)
    if model["architecture"] in ("gru", "transformer")
        return render_concept_svg(model)
    end
    return render_network_svg(model)
end

function render_loss_chart(model)::String
    if haskey(model, "training_eval_losses")
        train = Float64.(model["training_eval_losses"])
        val = Float64.(model["validation_losses"])
        first_epoch = Int(get(model, "history_start_epoch", 1))
        first_epoch in (0, 1) || throw(ArgumentError("Invalid first epoch"))
        length(train) == length(val) == Int(model["epochs"]) - first_epoch + 1 || throw(DimensionMismatch("Epoch history mismatch"))
        all(isfinite, train) && all(isfinite, val) || throw(ArgumentError("Nonfinite loss history"))
        top = max(maximum(train), maximum(val), 1e-6) * 1.08
        x(i) = 42 + (i-1)*550/max(1,length(train)-1)
        y(v) = 160 - 120*v/top
        points(a) = join(["$(x(i)),$(y(v))" for (i,v) in enumerate(a)], " ")
        best_epoch = Int(model["best_epoch"])
        best = best_epoch - first_epoch + 1
        1 <= best <= length(val) || throw(ArgumentError("Invalid best epoch"))
        return """<div class="loss-chart" role="img" aria-label="Fixed-parameter training and validation loss by epoch; best epoch $best_epoch">
        <svg viewBox="0 0 640 200">
        <path d="M42 35 V160 H592" fill="none" stroke="#625570"/>
        <polyline points="$(points(train))" fill="none" stroke="#ad91ff" stroke-width="3"/>
        <polyline points="$(points(val))" fill="none" stroke="#74dbc8" stroke-width="3"/>
        <path d="M$(x(best)) 35 V160" stroke="#edba61" stroke-dasharray="4 4"/>
        <circle cx="$(x(best))" cy="$(y(val[best]))" r="5" fill="#edba61"><title>Best epoch $best_epoch: $(val[best])</title></circle>
        <text x="42" y="22" fill="#ad91ff" font-size="13">Training</text>
        <text x="145" y="22" fill="#74dbc8" font-size="13">Validation</text>
        <text x="270" y="22" fill="#edba61" font-size="13">Selected epoch $best_epoch</text>
        <text x="42" y="185" fill="#aaa1bc" font-size="13">Epoch $first_epoch</text>
        <text x="592" y="185" text-anchor="end" fill="#aaa1bc" font-size="13">Epoch $(model["epochs"])</text>
        </svg></div>"""
    end
    history = get(model, "online_epoch_losses", Any[])
    isempty(history) && return ""
    vals = Float64.(history)
    all(isfinite, vals) || throw(ArgumentError("Nonfinite loss history for $(model["id"])"))
    top = max(maximum(vals)*1.08, 1e-6)
    x_at(i) = 42 + (i-1)*550/max(1,length(vals)-1)
    y_at(v) = 160 - 120*(v/top)
    pts = join(["$(round(x_at(i);digits=2)),$(round(y_at(v);digits=2))" for (i,v) in enumerate(vals)], " ")
    dots = join(["<circle cx=\"$(x_at(i))\" cy=\"$(y_at(v))\" r=\"5\" fill=\"#ad91ff\"><title>Epoch $i: $(round(v;digits=4))</title></circle>" for (i,v) in enumerate(vals)], "")
    return """<div class="loss-chart" role="img" aria-label="Training loss by epoch: $(escape_xml(join(round.(vals;digits=4), ", ")))">
      <svg viewBox="0 0 640 200" aria-hidden="true">
        <line x1="42" y1="160" x2="592" y2="160" stroke="#625570"/>
        <line x1="42" y1="35" x2="42" y2="160" stroke="#625570"/>
        <polyline points="$pts" fill="none" stroke="#ad91ff" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
        $dots
        <text x="42" y="187" fill="#aaa1bc" font-size="14">Epoch 1</text>
        <text x="592" y="187" text-anchor="end" fill="#aaa1bc" font-size="14">Epoch $(length(vals))</text>
        <text x="50" y="27" fill="#c9bcdd" font-size="13">Online training loss</text>
      </svg></div>"""
end

function metric(label, value)::String
    return "<div class=\"metric\"><span>$(escape_xml(label))</span><strong>$(escape_xml(value))</strong></div>"
end

# An exact, non-sampled inventory of parameter tensor *positions*.
# The Parameter Atlas renders each position with Canvas and only reports
# numerical values when the user explicitly imports a weight snapshot.
function parameter_tensors(model)
    arch = model["architecture"]
    if arch == "vanilla_rnn"
        v, d, h = Int(model["vocab_size"]), Int(model["embedding_dim"]), Int(model["hidden_dim"])
        return Pair{String,Vector{Int}}[
            "Embedding table" => [d,v],
            "Input weights" => [h,d],
            "Recurrent weights" => [h,h],
            "Hidden bias" => [h],
            "Output projection weights" => [v,h],
            "Output projection bias" => [v]
        ]
    end
    arch in ("neural_bigram", "mlp_ngram") || return Pair{String,Vector{Int}}[]
    v = Int(model["vocab_size"])
    d = Int(model["embedding_dim"])
    tensors = Pair{String,Vector{Int}}["Embedding table" => [v, d]]
    input_width = d
    if arch == "mlp_ngram"
        input_width *= Int(model["context_size"])
        for (i, size) in enumerate(model["hidden_layers"])
            n = Int(size)
            push!(tensors, "Hidden $i weights" => [n, input_width])
            push!(tensors, "Hidden $i bias" => [n])
            input_width = n
        end
    end
    push!(tensors, "Output projection weights" => [v, input_width])
    push!(tensors, "Output projection bias" => [v])
    return tensors
end

function web_html(model)::String
    tensors = parameter_tensors(model)
    total = sum(prod(last(item)) for item in tensors; init=0)
    declared_total = model_total(model)
    if declared_total === nothing
        return "<section class=\"web-empty\"><h3>Neural Web</h3><p>Concept architecture: tensor dimensions have not been finalized. No parameter connections are invented.</p></section>"
    elseif total == 0
        return "<section class=\"web-empty\"><h3>Neural Web</h3><p>Statistical transition frequencies, not SGD-trained neural parameters. No trainable weight web is applicable.</p></section>"
    end
    total == declared_total || throw(ArgumentError("Web tensor inventory differs from model parameter count"))
    specs = join(["<span class=\"web-tensor-spec\" data-name=\"$(escape_xml(first(item)))\" data-shape=\"$(join(last(item), ","))\" data-count=\"$(prod(last(item)))\"></span>" for item in tensors], "")
    label = is_measured(model) ? "trainable parameter connections" : "proposed parameter connections"
    arch = escape_xml(model["architecture"])
    hidden = join(get(model, "hidden_layers", Int[]), ",")
    return """<section class="web-panel parameter-web" data-model-id="$(escape_xml(model["id"]))" data-arch="$arch" data-total="$total" data-vocab="$(model["vocab_size"])" data-dim="$(model["embedding_dim"])" data-context="$(model["context_size"])" data-hidden="$hidden">
       <div class="web-heading"><div><div class="eyebrow">NEURAL WEB · ALL PARAMETER CONNECTIONS</div>
        <h3>Every strand of <span>Whinje's brain.</span></h3>
        <p>$total $(label) · $(length(tensors)) tensors · each trainable weight and bias is represented</p></div>
        <div class="web-count">$total<small>weight + bias connections</small></div></div>
       <div class="web-controls">
         <label>Explore tensor <select class="web-group"><option value="all">Entire neural web</option></select></label>
         <button class="action web-fit" type="button">Fit network</button>
         <button class="action web-animate" type="button">Pause pulses</button>
         <label>Zoom <input class="web-zoom" type="range" min="0" max="100" value="0" aria-label="Neural web zoom"></label>
         <label>Parameter # <input class="web-jump" type="number" min="1" max="$total" value="1" aria-label="Global parameter index"></label>
         <button class="action web-go" type="button">Inspect #</button>
         <label class="web-upload-label">Load real weights <input type="file" class="web-upload" accept="application/json,.json"></label>
       </div>
       <div class="web-stage"><canvas class="web-canvas" role="img" aria-label="Animated neural network with all $total parameter connections"></canvas>
         <div class="web-hud"><div class="web-pill"><span class="live-dot"></span>FULL WEB · $total EDGES</div></div>
         <div class="web-tip" hidden></div><div class="web-hint">Drag to pan · wheel to zoom · hover a connection · click to pin · inspect by global index</div>
       </div>
       <div class="web-footer"><span class="web-inspector">Every parameter has a unique connection. Hover or jump to inspect one.</span>
         <span class="web-mode">Structural diagram · no numerical weight snapshot loaded</span></div>
       <div class="web-legend"><span><i class="web-dot" style="background:#bba0ff"></i> Embedding connections</span><span><i class="web-dot" style="background:#6edbdb"></i> Dense weights</span><span><i class="web-dot" style="background:#fab37a"></i> Bias links</span></div>
       <p class="web-note">All parameter connections are rendered, not a 16-node sample. Moving pulses are illustrative, not recorded activations; a learned weight value is shown only after importing its real Julia snapshot. Proposed architectures are structural previews, not trained models. Dashed context routing is non-parametric and is excluded from totals.</p>
       <div class="web-tensor-data" hidden>$specs</div>
     </section>"""
end

function render_model_profile(model, svg)::String
    id = String(model["id"])
    status = String(model["status"])
    totals = model_total(model)
    if totals === nothing
        params_label = "Not specified"
    elseif is_measured(model)
        params_label = string(totals)
    else
        params_label = "$(totals) · proposed"
    end
    metrics = IOBuffer()
    println(metrics, metric("Architecture", replace(String(model["architecture"]), "_" => " ")))
    recurrent = model["architecture"] == "vanilla_rnn"
    println(metrics, metric("Context", recurrent ? "Recurrent state" : haskey(model,"context_size") ? "$(model["context_size"]) token(s)" : "Undecided"))
    println(metrics, metric("Vocabulary", haskey(model,"vocab_size") ? "$(model["vocab_size"]) $(recurrent ? "bytes" : "chars")" : "Undecided"))
    println(metrics, metric("Embedding width", haskey(model,"embedding_dim") ? string(model["embedding_dim"]) : "Undecided"))
    println(metrics, metric("Parameter count", params_label))
    if haskey(model, "training_examples")
        println(metrics, metric("Training pairs", model["training_examples"]))
    end
    if haskey(model, "epochs")
        println(metrics, metric("Epochs", model["epochs"]))
    end
    if haskey(model, "final_corpus_loss")
        println(metrics, metric("Final training-corpus loss", round(model["final_corpus_loss"];digits=5)))
    end

    for (key, label) in [
        ("corpus", "Corpus"), ("activation", "Activation"), ("batch_size", "Batch size"),
        ("best_epoch", "Selected epoch"), ("validation_examples", "Validation examples"),
        ("validation_loss", "Selected validation loss"), ("validation_perplexity", "Validation perplexity"),
        ("validation_accuracy", "Validation accuracy (%)"), ("training_examples_per_second", "Training examples/sec"),
        ("end_to_end_examples_per_second", "End-to-end examples/sec"), ("checkpoint_kib", "Checkpoint KiB"),
        ("sequence_length", "Training sequence length"), ("hidden_dim", "Recurrent hidden units"),
        ("precision", "Precision"), ("test_examples", "Held-out prediction pairs"),
        ("validation_bpb", "Validation bits/byte"), ("test_loss", "Held-out loss"),
        ("test_perplexity", "Held-out perplexity"), ("test_bpb", "Held-out bits/byte"),
        ("test_accuracy", "Held-out accuracy (%)"), ("parameter_storage_kib", "Raw weights KiB"),
        ("training_storage_kib", "Numerical training KiB"), ("training_updates", "Updates"),
        ("clipped_updates", "Clipped updates"), ("maximum_gradient_norm", "Maximum pre-clip norm")]
        haskey(model, key) && println(metrics, metric(label, model[key]))
    end

    breakdown = parameter_breakdown(model)
    breakdown_html = if isempty(breakdown)
        if model["architecture"] == "statistical_bigram"
            "<p class=\"muted\">Empirical transition counts; no SGD-trained neural parameters.</p>"
        else
            "<p class=\"muted\">Not determined. No checkpoint or implemented parameter tensors yet.</p>"
        end
    else
        join(["<div class=\"breakdown-row\"><span>$(escape_xml(first(item)))</span><b>$(last(item))</b></div>" for item in breakdown], "\n") *
            "<div class=\"breakdown-row sum\"><span>Total</span><b>$(totals)</b></div>"
    end
    chart = render_loss_chart(model)
    if isempty(chart)
        chart_html = "<p class=\"muted\">No training-loss history recorded for this version.</p>"
    else
        chart_html = chart
    end
    sample = get(model,"sample","")
    if isempty(sample)
        sample_html = "<p class=\"muted\">No text generated yet. This version is a proposal, not a trained model.</p>"
    else
        sample_html = "<pre class=\"sample-content\">$(escape_xml(sample))</pre>"
    end
    sample_label = get(model, "sample_type", "Generation history")
    notes = get(model, "notes", "")
    main_visual = if totals !== nothing && totals > 0
        web_html(model) * """<details class="architecture-details"><summary>Show simplified architecture$(recurrent ? " (one timestep)" : " (sampled nodes)")</summary><div class="diagram-wrap">$svg</div></details>"""
    else
        """<div class="diagram-wrap">$svg</div>""" * web_html(model)
    end
    return """<article class="model-profile" data-model-id="$(escape_xml(id))">
      <div class="profile-heading">
        <div><div class="eyebrow">ARCHITECTURE VIEW</div>
          <h2>$(escape_xml(model["name"]))</h2>
          <p>$(escape_xml(model["description"]))</p></div>
        <span class="status-pill $status">$(uppercase(escape_xml(status)))</span>
      </div>
      $main_visual
      <div class="detail-grid">
        <section class="panel"><h3>Neuron inspector</h3>
          <p class="selection muted">Click a visible node to highlight its connections. Scroll to zoom; drag to pan.</p>
          <p class="micro muted">Structural information only. Live weights, activations and gradients require checkpoint/snapshot data.</p>
        </section>
        <section class="panel"><h3>Model metadata</h3><div class="metric-list">$(String(take!(metrics)))</div></section>
        <section class="panel"><h3>Parameter breakdown</h3>$breakdown_html</section>
        <section class="panel"><h3>Training history</h3>$chart_html</section>
        <section class="panel wide"><h3>$(escape_xml(sample_label))</h3>$sample_html</section>
        <section class="panel wide"><h3>Research notes</h3><p class="muted">$(escape_xml(notes))</p></section>
      </div>
    </article>"""
end

function timeline_html(models)::String
    return join([begin
        selected_status = String(model["status"])
        version = escape_xml(model["version"])
        name = escape_xml(model["name"])
        arch = escape_xml(replace(String(model["architecture"]), "_" => " "))
        """<button class="timeline-step" type="button" data-version="$(escape_xml(model["id"]))" aria-pressed="false">
           <span class="timeline-dot $selected_status"></span><span class="timeline-version">$version</span>
           <strong>$name</strong><span class="timeline-arch">$arch</span>
           <small>$(escape_xml(uppercase(selected_status)))</small></button>"""
    end for model in models], "\n")
end

function compare_options_html(models)::String
    return join(["<option value=\"$(escape_xml(m["id"]))\">$(escape_xml(m["name"])) · $(escape_xml(m["status"]))</option>" for m in models], "\n")
end

function main()
    catalog_path = isempty(ARGS) ? joinpath(@__DIR__, "model_catalog.toml") : abspath(ARGS[1])
    catalog = TOML.parsefile(catalog_path)
    models = get(catalog, "models", Any[])
    isempty(models) && throw(ArgumentError("No [[models]] entries in $catalog_path"))
    seen = Set{String}()
    for model in models
        validate_model(model)
        id = String(model["id"])
        id in seen && throw(ArgumentError("Duplicate model id: $id"))
        push!(seen, id)
        total = model_total(model)
        if is_measured(model) && total !== nothing && haskey(model, "parameter_count")
            total == Int(model["parameter_count"]) ||
                throw(ArgumentError("$id: metadata parameter_count $(model["parameter_count"]) differs from derived $total"))
        end
    end

    outdir = joinpath(@__DIR__, "output")
    mkpath(outdir)
    profiles = IOBuffer()
    for model in models
        svg = render_svg(model)
        id = String(model["id"])
        write(joinpath(outdir, id * ".svg"), svg)
        println(profiles, "<template id=\"template-$(escape_xml(id))\">$(render_model_profile(model,svg))</template>")
    end

    trained = findall(m -> get(m,"status","") == "trained", models)
    default_id = isempty(trained) ? String(models[1]["id"]) : String(models[last(trained)]["id"])
    template = read(joinpath(@__DIR__, "viewer_template.html"), String)
    neural_web_css = read(joinpath(@__DIR__, "assets", "neural_web.css"), String)
    neural_web_js = read(joinpath(@__DIR__, "assets", "neural_web.js"), String)
    html = replace(template,
        "__NEURAL_WEB_STYLES__" => neural_web_css,
        "__NEURAL_WEB_SCRIPT__" => neural_web_js,
        "__TIMELINE__" => timeline_html(models),
        "__MODEL_TEMPLATES__" => String(take!(profiles)),
        "__COMPARE_OPTIONS__" => compare_options_html(models),
        "__DEFAULT_MODEL__" => escape_xml(default_id)
    )
    html_path = joinpath(outdir, "Syntheris-Observatory.html")
    write(html_path, html)
    println("Created: ", html_path)
    println("Created ", length(models), " versioned SVG snapshots in ", outdir)
    println("Default model: ", default_id)
    println("Data catalog: ", catalog_path)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
