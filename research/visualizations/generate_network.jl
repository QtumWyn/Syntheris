# Syntheris neural network visualizer
# Generates a standalone SVG and interactive HTML viewer with Julia Base only.
# Run from the Syntheris repository root:
#   julia research/visualizations/generate_network.jl
#
# Edit MODEL_NAME, VOCAB_SIZE and LAYERS below as Syntheris evolves.
# This is a declared architecture diagram, not automatic source-code introspection.

struct LayerSpec
    name::String
    units::Int
    kind::Symbol                # :input, :embedding, :dense, :output
end

const MODEL_NAME = "Syntheris-0.1"
const VOCAB_SIZE = 60          # Replace with length(your_actual_vocabulary)
const VISIBLE_UNITS = 12       # Limit displayed circles per layer to avoid clutter

const LAYERS = [
    LayerSpec("Input token",   1, :input),
    LayerSpec("Embedding",    16, :embedding),
    LayerSpec("Output logits", VOCAB_SIZE, :output),
]

# Example of a FUTURE architecture (do not enable until implemented):
# const LAYERS = [
#     LayerSpec("Input token",    1, :input),
#     LayerSpec("Embedding",     16, :embedding),
#     LayerSpec("Hidden + GELU", 32, :dense),
#     LayerSpec("Output logits", VOCAB_SIZE, :output),
# ]

function check_architecture(layers)
    length(layers) >= 3 || error("Expected at least input, embedding, output layers")
    layers[1].kind == :input || error("First layer must be :input")
    layers[1].units == 1 || error("Input layer represents one token ID")
    layers[2].kind == :embedding || error("Second layer must be :embedding")
    layers[end].kind == :output || error("Last layer must be :output")
    layers[end].units == VOCAB_SIZE || error("Output size should equal VOCAB_SIZE")
    all(layer.units > 0 for layer in layers) || error("Every layer needs positive units")
    all(layer.kind == :dense for layer in layers[3:end-1]) ||
        error("Intermediate layers must be :dense in this visualizer")
end

# For this neural bigram family:
#   embedding table: VOCAB_SIZE * embedding_width
#   each subsequent fully connected layer: in_width * out_width + out_width bias
function parameter_breakdown(layers)
    rows = Vector{Pair{String, Int}}()
    push!(rows, "Embedding table" => VOCAB_SIZE * layers[2].units)
    for i in 3:length(layers)
        previous, current = layers[i-1], layers[i]
        push!(rows, current.name => previous.units * current.units + current.units)
    end
    return rows
end

# Large layers are sampled evenly, but labels always state the REAL size.
function visible_indices(count, cap)
    count <= cap && return collect(1:count)
    cap >= 2 || error("VISIBLE_UNITS must be >= 2")
    return unique(round.(Int, range(1, count; length=cap)))
end

xml_escape(x) = replace(string(x),
    "&" => "&amp;", "<" => "&lt;", ">" => "&gt;", "\"" => "&quot;")

function layer_color(kind)
    kind == :input     && return "#eca941"
    kind == :embedding && return "#a98bff"
    kind == :dense     && return "#4ed0bf"
    return "#ef708f"
end

function render_svg(layers, total_params)
    layer_gap = 300
    width = 300 + (length(layers)-1) * layer_gap
    x_at(i) = 150 + (i-1) * layer_gap
    displayed = [visible_indices(layer.units, VISIBLE_UNITS) for layer in layers]
    height = max(900, 360 + maximum(length.(displayed)) * 43)
    y_at(n, j) = height/2 + 10 + (j - (n+1)/2) * 43

    io = IOBuffer()
    print(io, """<svg xmlns="http://www.w3.org/2000/svg" id="syntheris-svg" viewBox="0 0 $width $height" role="img" aria-label="Syntheris neural network diagram">
    <title>$(xml_escape(MODEL_NAME)) neural architecture</title>
    <desc>Embedding lookup followed by fully connected layer connections. Large layers are sampled for legibility.</desc>
    <style>
      .edge { stroke:#b6b5d7; stroke-opacity:.18; stroke-width:1.25; fill:none; transition:stroke-opacity .15s; }
      .edge.lookup { stroke:#f0b95f; stroke-dasharray:5 6; stroke-opacity:.40; }
      .edge.muted { stroke-opacity:.015; }
      .edge.active { stroke:#71f1df; stroke-opacity:.95; stroke-width:2.5; }
      .node { cursor:pointer; }
      .node circle { stroke:#1a1426; stroke-width:3; transition:stroke .15s; }
      .node:hover circle, .node.selected circle { stroke:#ffffff; stroke-width:3.5; }
      .node text { font-family:system-ui,sans-serif; fill:#0c0c17; font-weight:bold; pointer-events:none; }
      .heading { font-family:system-ui,sans-serif; fill:#f4f0ff; font-weight:700; text-anchor:middle; }
      .subheading { font-family:system-ui,sans-serif; fill:#b6b2d1; font-size:17px; text-anchor:middle; }
    </style>
    <rect width="$width" height="$height" fill="#100e1c"/>
    <text x="$(width/2)" y="63" fill="#dbb3ff" text-anchor="middle" font-family="system-ui,sans-serif" font-weight="800" font-size="32">$(xml_escape(MODEL_NAME))</text>
    <text x="$(width/2)" y="100" fill="#aaa9c5" text-anchor="middle" font-family="system-ui,sans-serif" font-size="17">Neural bigram · context: 1 token · displayed nodes are sampled</text>
    """)

    for (i, layer) in enumerate(layers)
        x = x_at(i)
        println(io, "<text class=\"heading\" x=\"$x\" y=\"155\" font-size=\"23\">$(xml_escape(layer.name))</text>")
        subtitle = layer.kind == :input ? "token ID" : "$(layer.units) units · $(length(displayed[i])) shown"
        println(io, "<text class=\"subheading\" x=\"$x\" y=\"183\">$(xml_escape(subtitle))</text>")
    end

    # Draw edges first so neurons appear above them.
    for i in 1:length(layers)-1
        first_units, second_units = displayed[i], displayed[i+1]
        style = i == 1 ? "edge lookup" : "edge"
        for (from_j, from_unit) in enumerate(first_units)
            for (to_j, to_unit) in enumerate(second_units)
                from_id, to_id = "n-$i-$from_unit", "n-$(i+1)-$to_unit"
                x1, x2 = x_at(i) + 20, x_at(i+1) - 20
                y1, y2 = y_at(length(first_units), from_j), y_at(length(second_units), to_j)
                println(io, "<line class=\"$style\" data-source=\"$from_id\" data-target=\"$to_id\" x1=\"$x1\" y1=\"$y1\" x2=\"$x2\" y2=\"$y2\"/>")
            end
        end
    end

    # Draw the visible subset of units. Counts above are always actual units.
    for (i, layer) in enumerate(layers)
        indices = displayed[i]
        for (j, unit) in enumerate(indices)
            x, y = x_at(i), y_at(length(indices), j)
            label = layer.kind == :input ? "x" : string(layer.kind == :output ? unit-1 : unit)
            detail = layer.kind == :input ? "Input: one zero-based token ID" :
                layer.kind == :embedding ? "Embedding dimension $unit / $(layer.units)" :
                layer.kind == :output ? "Output logit for token ID $(unit-1)" :
                "$(layer.name) unit $unit / $(layer.units)"
            fill = layer_color(layer.kind)
            println(io, "<g class=\"node\" id=\"n-$i-$unit\" data-detail=\"$(xml_escape(detail))\">")
            println(io, "  <circle cx=\"$x\" cy=\"$y\" r=\"18\" fill=\"$fill\"/>")
            println(io, "  <text x=\"$x\" y=\"$(y+4)\" font-size=\"11\" text-anchor=\"middle\">$(xml_escape(label))</text>")
            println(io, "  <title>$(xml_escape(detail))</title>")
            println(io, "</g>")
        end
    end

    println(io, """
      <rect x="30" y="$(height-130)" width="$(width-60)" height="91" rx="16" fill="#1e1b32" stroke="#51436d"/>
      <text x="$(width/2)" y="$(height-93)" fill="#e8d3ff" font-family="system-ui,sans-serif" text-anchor="middle" font-weight="700" font-size="23">$(total_params) trainable parameters</text>
      <text x="$(width/2)" y="$(height-67)" fill="#b3afca" font-family="system-ui,sans-serif" text-anchor="middle" font-size="15">Dashed gold lines: embedding lookup · Solid lines: dense weights · Connections shown only between visible nodes</text>
    </svg>
    """)
    return String(take!(io))
end

function render_html(svg, layers, breakdown)
    details = IOBuffer()
    for (name, amount) in breakdown
        println(details, "<li><span>$(xml_escape(name))</span><strong>$(amount)</strong></li>")
    end
    total = sum(last(item) for item in breakdown)
    return """<!doctype html>
<html lang="en"><head><meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>$(xml_escape(MODEL_NAME)) · Network Explorer</title>
<style>
  * { box-sizing: border-box; }
  body { margin:0; background:#0c0b15; color:#e9e6f4; font-family:system-ui, sans-serif; }
  header { display:flex; align-items:center; justify-content:space-between; gap:16px; flex-wrap:wrap;
           padding:16px 22px; background:#161321; border-bottom:1px solid #393048; }
  h1 { margin:0; font-size:21px; color:#dcb7ff; }
  .tools { display:flex; align-items:center; gap:14px; flex-wrap:wrap; font-size:14px; }
  button, a.button { background:#302749; border:1px solid #7d61a5; color:#f8efff;
                      border-radius:8px; padding:8px 12px; text-decoration:none; cursor:pointer; }
  button:hover, a.button:hover { background:#47345f; }
  .viewer { padding:12px; }
  #syntheris-svg { display:block; width:100%; height: min(76vh, 850px); min-height:480px;
                   border:1px solid #382c4d; border-radius:14px; touch-action:none; }
  .footer { display:flex; gap:25px; flex-wrap:wrap; padding:10px 25px 30px; }
  .panel { flex:1; min-width:240px; background:#191629; border:1px solid #3b3051;
           padding:14px 18px; border-radius:12px; }
  .panel h2 { font-size:16px; margin:0 0 12px; }
  ul { list-style:none; padding:0; margin:0; }
  li { display:flex; justify-content:space-between; border-bottom:1px solid #322a44; padding:6px 0; }
  li:last-child { border:none; }
  .muted { color:#aaa4be; }
</style></head>
<body>
<header><h1>🦇 $(xml_escape(MODEL_NAME)) · Neural Network Explorer</h1>
<div class="tools">
<label><input id="edges-toggle" type="checkbox" checked/> Connections</label>
<button id="reset-view">Reset view</button>
<a class="button" href="$(xml_escape(MODEL_NAME)).svg" download>Save SVG</a>
</div></header>
<div class="viewer">$svg</div>
<div class="footer">
  <div class="panel"><h2>Neuron inspector</h2><p id="selection" class="muted">Click a neuron to highlight its visible connections. Scroll to zoom; drag empty space to pan.</p></div>
  <div class="panel"><h2>Parameter breakdown</h2><ul>$(String(take!(details)))
       <li><span>Total</span><strong>$total</strong></li></ul>
       <p class="muted">Diagram is configured manually; counts describe the proposed architecture, not live model introspection.</p></div>
</div>
<script>
  const svg = document.getElementById('syntheris-svg');
  const edges = Array.from(svg.querySelectorAll('.edge'));
  const nodes = Array.from(svg.querySelectorAll('.node'));
  const selection = document.getElementById('selection');
  const initial = svg.getAttribute('viewBox').split(/\\s+/).map(Number);
  let view = {x:initial[0], y:initial[1], w:initial[2], h:initial[3]};
  let active = null;
  const applyView = () => svg.setAttribute('viewBox', [view.x,view.y,view.w,view.h].join(' '));
  function selectNode(id) {
    active = active === id ? null : id;
    nodes.forEach(n => n.classList.toggle('selected', n.id === active));
    edges.forEach(e => {
      const touching = e.dataset.source === active || e.dataset.target === active;
      e.classList.toggle('active', !!active && touching);
      e.classList.toggle('muted', !!active && !touching);
    });
    const picked = nodes.find(n => n.id === active);
    selection.textContent = picked ? picked.dataset.detail :
      'Click a neuron to highlight its visible connections. Scroll to zoom; drag empty space to pan.';
  }
  nodes.forEach(n => n.addEventListener('click', e => { e.stopPropagation(); selectNode(n.id); }));
  document.getElementById('edges-toggle').addEventListener('change', e => {
    edges.forEach(line => line.style.display = e.target.checked ? '' : 'none');
  });
  document.getElementById('reset-view').addEventListener('click', () => {
    view = {x:initial[0], y:initial[1], w:initial[2], h:initial[3]}; applyView(); selectNode(null);
  });
  svg.addEventListener('wheel', e => {
    e.preventDefault();
    const r=svg.getBoundingClientRect();
    const fx=(e.clientX-r.left)/r.width, fy=(e.clientY-r.top)/r.height;
    const factor=e.deltaY>0 ? 1.12 : 0.89;
    const nw=view.w*factor, nh=view.h*factor;
    view.x += fx*(view.w-nw); view.y += fy*(view.h-nh);
    view.w=nw; view.h=nh; applyView();
  }, {passive:false});
  let drag=null;
  svg.addEventListener('pointerdown', e => {
    if (e.target.closest('.node')) return;
    drag={x:e.clientX, y:e.clientY}; svg.setPointerCapture(e.pointerId);
  });
  svg.addEventListener('pointermove', e => {
    if (!drag) return;
    const r=svg.getBoundingClientRect();
    view.x -= (e.clientX-drag.x)*view.w/r.width;
    view.y -= (e.clientY-drag.y)*view.h/r.height;
    drag.x=e.clientX; drag.y=e.clientY; applyView();
  });
  svg.addEventListener('pointerup', () => drag=null);
  svg.addEventListener('pointercancel', () => drag=null);
</script></body></html>
"""
end

function main()
    check_architecture(LAYERS)
    breakdown = parameter_breakdown(LAYERS)
    total = sum(last(item) for item in breakdown)
    svg = render_svg(LAYERS, total)

    outdir = joinpath(@__DIR__, "output")
    mkpath(outdir)
    svg_path = joinpath(outdir, MODEL_NAME * ".svg")
    html_path = joinpath(outdir, MODEL_NAME * ".html")
    write(svg_path, svg)
    write(html_path, render_html(svg, LAYERS, breakdown))

    println("Created: ", svg_path)
    println("Created: ", html_path)
    println("Total trainable parameters (declared model): ", total)
end

main()
