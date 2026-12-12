# Syntheris Neural Observatory: full neural web 🦇💜

## What changed

The Neural Observatory's primary visualization is now an **animated, zoomable connection web**, **not a two-grid parameter atlas**. A *single weight corresponds to one distinct edge* between its source and destination units. Bias parameters are represented as **individual bias-source links**. No trainable connections are sampled out of the static network drawing. The classic neuron architecture SVG remains available underneath **Show simplified neuron architecture (sampled nodes)**.

The viewer is standalone/offline, needs no CDN, and loads on a modern desktop browser. The static connection network is cached onto a Canvas surface; lightweight illustrative pulses animate over selected paths. A limited number of moving pulses are drawn per frame, **but all parameter connections remain in the static network**. Pause the animation or turn on OS reduced motion for lower CPU usage.

### Exact model inventories

| Model | Parameter connections | Status |
|---|---:|---|
| Syntheris-0.0 | 0 neural | Archived empirical bigram |
| Syntheris-0.1 (abstract) | 1,485 | Recorded trained |
| Syntheris-0.1 (full essay) | 2,145 | Recorded trained |
| Syntheris-0.2 (Shakespeare) | 43,361 | Trained, checkpoint recorded |
| Syntheris-0.2 (full essay) | 43,361 | Trained, epoch 21 selected |
| Syntheris-0.3 vanilla RNN | 61,824 | Trained, epoch 9 selected |
| Syntheris-0.4 GRU | Undetermined | Conceptual only |

For neural bigrams, connection counts include the V×D embedding lookup parameters, V×D output-weight parameters, and V output biases. For the trained context MLP, counts include the shared embedding table, all hidden-layer weight and bias parameters, and all output weights and biases. The 8-context MLP **shares one embedding table**: its lookup is reused across contexts, and the non-trainable context routing is shown with dashed lines but **is not counted as extra weights**.

### Explore the neural web

- Select a model on the timeline to change the connection web. Compare two versions side by side.
- **Fit network**, drag to pan, scroll to zoom, and use the zoom slider. **Pause pulses** disables animated highlights.
- Filter to an individual tensor, hover/click strands, or use **Parameter #** to inspect any global parameter address (1-based in the viewer).
- Inspectors display tensor name and Julia column-major weight address `[row, column]`, with a 1-based index within the tensor and the whole model. Biases display `[index]`.
- **Load real weights** accepts a locally exported JSON snapshot matching the model ID, tensor names, shapes and counts. It colors the exact connections by the sign of the real values and displays weight values in inspectors. JSON is processed entirely in your browser, not uploaded.

**Scientific integrity:** Without an imported snapshot, the web is a **structural network**, not a visualization of learned values. Moving pulses are aesthetic illustrations of pathways, **not measured activations, gradients, spike trains, or training progress**. Proposed models show only parameter positions; we don't claim they are trained or invent their values. An epoch-by-epoch animation would require recorded checkpoints over training time.

## Installation

Copy the `research/visualizations/` files from the upgrade onto the corresponding directory in your **local** Syntheris repository, reviewing local changes first. Place `assets/neural_web.css` and `assets/neural_web.js` alongside the Julia generator. No packages or frontend build system are required. The generator embeds both assets into the standalone output.

```bash
# From your Syntheris repository root:
julia research/visualizations/generate_network.jl
xdg-open research/visualizations/output/Syntheris-Observatory.html
```

The bundle includes a pre-generated HTML file if you just want to view it before running Julia. The **Performance Observatory** remains independent at `research/performance/dashboard/index.html`.

## Export actual trained weights

After you train Syntheris-0.1 and still have the final arrays in scope:

```julia
include("research/visualizations/export_parameter_snapshot.jl")
export_neural_bigram_snapshot(
    "research/visualizations/output/syntheris-0.1-essay-weights.json",
    "syntheris-0.1-essay",
    final_embeddings, final_weights, final_bias
)
```

Import the generated `.json` through the **Load real weights** button while the matching model is selected. The exporter writes every tensor value in Julia **column-major order** without fabricating or sampling values. Do not commit large snapshots unless you intentionally need to version them.

## Regenerating architecture metadata

`model_catalog.toml` records known model configurations, status, corpus, training losses and example generations. For new training runs, `export_model_metadata.jl` can add model entries based on actual dimensions. The Julia generator checks that every tensor inventory adds up to the catalog's derived total before writing the HTML.

## Performance and implementation notes

- Canvas graph construction allocates an in-memory edge record for each parameter, which is appropriate for the current 1.5k, 2.1k, and 43k models. Larger future networks may require chunked/LOD rendering, GPU drawing or on-demand graph neighborhoods. This version is **not** a claim to support billions of live interactive edges on consumer browsers.
- All parameter edges are drawn independently into a cached network image. During animation, only a bounded set of decorative pulses moves; the graph itself is not sampled away.
- Dense layer graphs contain many overlapping strands at overview scale; zoom/tensor focus/parameter jump permit inspection of individual addresses. The viewer never estimates parameter counts by counting SVG DOM nodes.
- The `research/performance/` code was not modified by this neural-view redesign.

## December 1, 2026 update

Separate trained profiles for Experiments 019 and 020 retain the same architecture but different learned parameters and vocabulary mappings. The Shakespeare profile is the default, and the essay profile is available for comparison. Both curves are fixed-parameter training and validation evaluations, not online batch loss. The selected epoch is marked in gold.

Export the actual Shakespeare weights from your trusted local checkpoint:

```bash
julia --project=core/SyntherisML research/visualizations/export_shakespeare_checkpoint.jl
```

Select the Shakespeare profile, then import `output/syntheris-0.2-shakespeare-weights.json` via Load real weights. No weights are included in this package. For the essay model use `export_context_snapshot` with model ID `syntheris-0.2-essay` and actual essay parameters in scope.

## Validation

Catalog and HTML tensor inventories, SVG XML and edge endpoints, JavaScript syntax, and actual JavaScript graph construction (all four neural profiles) were checked during packaging. The standalone HTML was updated from the supplied generated viewer; Julia regeneration and interactive browser behavior have not been tested in this environment. Regenerate locally before committing. The independent Performance Observatory has not been changed.

## Full-screen workspace

The neural canvas fills the viewport. Timeline, tensor controls and research drawers float above it. Use Hide overlays for an uncluttered view and Show overlays or Escape to restore controls. Comparison splits the viewport into two interactive canvases (stacked on narrow screens). Reset view fits both visible networks. The simplified SVG and all experiment records remain available in Research details.

## December 7, 2026 · Recurrent Ascension

Syntheris-0.3 is now the default trained profile: 61,824 FP32 parameter positions, six tensors, 256-byte vocabulary, 32 embedding dimensions and 128 hidden units. The previous hidden state and current hidden state are shown separately, with one recurrent matrix shared over timesteps. The embedding tensor is D×V in this model; no transpose is used. Epoch-zero through epoch-ten fixed losses are shown, and epoch nine is selected. Syntheris-0.4 is a GRU concept; Transformer remains future work.

The RNN research link opens `research/performance/dashboard/recurrent.html`; original CPU/GPU and kernel dashboards remain independent. The recorded run was dirty and CUDA tests were skipped. The checkpoint's actual weights are not included. To inspect them locally:

```bash
julia --project=core/SyntherisML research/visualizations/export_rnn_checkpoint.jl artifacts/models/wikitext-037-20261208-025045/epoch-009.s03
```

Choose 0.3 and load `research/visualizations/output/syntheris-0.3-weights.json`. The exporter checks the checkpoint SHA-256 against the archived run before invoking the model's verified checkpoint reader.
