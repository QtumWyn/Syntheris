#!/usr/bin/env python3
"""Offline RNN track. Reads immutable experiment records; requires Python 3.11+.
Does not run benchmarks or update the existing Julia regression baselines.
"""
import csv
import datetime as dt
import hashlib
import html
import json
import math
from pathlib import Path
import statistics as stats
import tomllib

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'dashboard'
RNN = ROOT / 'rnn_history'
MODEL = ROOT / 'model_history'
FULL = MODEL / '20261208-025045-wikitext-037.toml'
TRAIN = RNN / '20261208-004659-rnn-training-035.toml'

def require(condition, message):
    if not condition:
        raise ValueError(message)

def load(path):
    with path.open('rb') as f:
        return tomllib.load(f)

def audit_training(record):
    require(record['experiment'] == '035', 'Not Experiment 035')
    rounds, per_round = record['benchmark_rounds'], record['samples_per_round']
    configurations, rows, seen, wins, block_wins, samples = record['configurations'], [], set(), 0, 0, 0
    for c in configurations:
        ident = tuple(c[k] for k in ('precision','embedding_dim','hidden_dim','sequence_length','clipping'))
        require(ident not in seen, f'Duplicate configuration {ident}')
        seen.add(ident)
        require(c['vocab_size'] == 256 and c['precision'] in ('Float32','Float64'), f'Unexpected workload {ident}')
        d,h,v,l = (c[k] for k in ('embedding_dim','hidden_dim','vocab_size','sequence_length'))
        require(c['parameter_count'] == d*v+h*d+h*h+h+v*h+v, 'Parameter count mismatch')
        require(set(c['trials']) == {'reference','optimized'}, 'Missing trial')
        ref,opt = c['trials']['reference'], c['trials']['optimized']
        for t in (ref,opt):
            raw = t['raw_times_ns']
            require(len(raw) == t['samples'] == rounds*per_round and all(math.isfinite(x) and x > 0 for x in raw), 'Invalid timing samples')
            require(stats.median(raw) == t['median_ns'] and min(raw) == t['minimum_ns'], 'Timing summary mismatch')
            require([stats.median(raw[i:i+per_round]) for i in range(0,len(raw),per_round)] == t['block_medians_ns'], 'Block medians mismatch')
            require(math.isclose(stats.quantiles(raw,n=100,method='inclusive')[94], t['p95_ns'], rel_tol=1e-12), 'P95 mismatch')
            samples += len(raw)
        ratio=ref['median_ns']/opt['median_ns']
        require(math.isclose(ratio,c['speedup'],rel_tol=1e-12), 'Speedup mismatch')
        require(math.isclose(l*1e9/opt['median_ns'],c['tokens_per_second'],rel_tol=1e-12), 'Throughput mismatch')
        require((c['gradient_norm']>c['threshold'])==(c['clipping']=='active'), 'Clipping mode mismatch')
        zero=opt['memory_bytes']==opt['allocations']==c['independent_allocated_bytes']==0
        wins+=ratio>1
        block_wins+=sum(a>b for a,b in zip(ref['block_medians_ns'],opt['block_medians_ns']))
        rows.append(dict(zip(('precision','embedding_dim','hidden_dim','sequence_length','clipping'),ident))|dict(parameter_count=c['parameter_count'],reference_ms=ref['median_ns']/1e6,optimized_ms=opt['median_ns']/1e6,reference_p95_ms=ref['p95_ns']/1e6,optimized_p95_ms=opt['p95_ns']/1e6,speedup=ratio,bytes_per_second=c['tokens_per_second'],reference_bytes=ref['memory_bytes'],reference_allocations=ref['allocations'],optimized_bytes=opt['memory_bytes'],optimized_allocations=opt['allocations'],independent_bytes=c['independent_allocated_bytes'],max_parameter_error=c['maximum_parameter_error'],samples_per_implementation=opt['samples'],zero_heap=zero))
    require(len(rows)==24,'Incomplete 035 configuration grid')
    return rows,dict(samples=samples,median_speedup=stats.median(x['speedup'] for x in rows),wins=wins,block_wins=block_wins,blocks=rounds*len(rows),zero=sum(x['zero_heap'] for x in rows))

def audit_model(run):
    require(run['experiment']=='037' and not run['smoke'] and run['status']=='full-run-complete' and run['learning_gate'], 'Expected completed full run')
    v,d,h,l=(run[k] for k in ('vocab_size','embedding_dim','hidden_dim','sequence_length'))
    require(run['parameter_count']==d*v+h*d+h*h+h+v*h+v,'Model parameter count mismatch')
    epochs=run['epochs']; require([e['epoch'] for e in epochs]==list(range(run['requested_epochs']+1)),'Unexpected epoch history')
    best=min(epochs,key=lambda e:e['fixed_validation']['mean_loss']); require(best['epoch']==run['best_epoch'] and best['fixed_validation']==run['restored_validation'] and best['fixed_validation']['mean_loss']==run['best_validation_loss'],'Checkpoint selection mismatch')
    rows=[]; pairs=updates=clipped=0; training=0.; eval_seconds=0.
    def check_eval(x, n):
        require(x['processed_pairs']==n and x['sequence_count']==math.ceil(n/l),'Evaluation coverage mismatch')
        require(math.isclose(x['accuracy'],x['correct_predictions']/n,rel_tol=1e-12),'Accuracy mismatch')
        require(math.isclose(x['bits_per_byte'],x['mean_loss']/math.log(2),rel_tol=1e-12),'BPB mismatch')
        require(math.isclose(x['perplexity'],math.exp(x['mean_loss']),rel_tol=1e-12),'Perplexity mismatch')
    for e in epochs:
        tr,val=e['fixed_train'],e['fixed_validation']; check_eval(tr,run['train']['bytes']-1);check_eval(val,run['validation']['bytes']-1)
        require(math.isclose(val['mean_loss']-tr['mean_loss'],e['generalization_gap'],abs_tol=1e-12),'Gap mismatch')
        row=dict(epoch=e['epoch'],train_loss=tr['mean_loss'],validation_loss=val['mean_loss'],validation_bpb=val['bits_per_byte'],validation_accuracy=val['accuracy'],generalization_gap=e['generalization_gap'],selected=e['epoch']==best['epoch'],train_eval_seconds=e['train_eval_seconds'],validation_eval_seconds=e['validation_eval_seconds'])
        eval_seconds+=e['train_eval_seconds']+e['validation_eval_seconds']
        if e['epoch']:
            online=e['online_training'];n=run['train']['bytes']-1;k=n//l
            require(online['sequence_count']==k and online['processed_pairs']==k*l and online['remaining_pairs']==n%l,'Training coverage mismatch')
            require(0<=online['clipped_steps']<=k,'Invalid clipping count')
            require(math.isclose(e['tokens_per_second'],online['processed_pairs']/e['train_seconds'],rel_tol=1e-12),'Training throughput mismatch')
            row.update(train_seconds=e['train_seconds'],bytes_per_second=e['tokens_per_second'],online_loss=online['mean_loss'],maximum_gradient_norm=online['maximum_gradient_norm'],mean_gradient_norm=online['mean_gradient_norm'],clipped_steps=online['clipped_steps'],updates=k,processed_pairs=online['processed_pairs'])
            pairs+=online['processed_pairs'];updates+=k;clipped+=online['clipped_steps'];training+=e['train_seconds']
        rows.append(row)
    check_eval(run['held_out_test'],run['test']['bytes']-1)
    wall=(dt.datetime.fromisoformat(run['completed_utc'])-dt.datetime.fromisoformat(run['started_utc'])).total_seconds()
    return rows,dict(pairs=pairs,updates=updates,clipped=clipped,training_seconds=training,eval_seconds=eval_seconds,wall_seconds=wall,bytes_per_second=pairs/training)

def esc(x):return html.escape(str(x),quote=True)
def svg_chart(rows,series,*,log=False,selected=None,ymin=None,ymax=None):
    """Render numerical series, no external assets; each point has its raw tooltip."""
    xs=[r['epoch'] for r in rows]; transform=math.log10 if log else float
    vals=[transform(r[k]) for r in rows for k,_,_ in series if k in r]
    low=min(vals) if ymin is None else transform(ymin);high=max(vals) if ymax is None else transform(ymax)
    if high==low:high+=1
    x=lambda n:65+(n-min(xs))*650/max(1,max(xs)-min(xs)); y=lambda n:230-(transform(n)-low)*180/(high-low)
    bits=['<svg viewBox="0 0 760 270" role="img" aria-label="'+esc(', '.join(s[1] for s in series))+(' (log scale)' if log else '')+'">']
    for i in range(5):
        t=low+(high-low)*i/4; n=10**t if log else t; py=230-180*i/4
        bits.append(f'<path d="M65 {py} H715" stroke="#3a304d" stroke-dasharray="3 4"/><text x="56" y="{py+4}" text-anchor="end">{n:.3g}</text>')
    for i in xs:bits.append(f'<text x="{x(i)}" y="251" text-anchor="middle">{i}</text>')
    if selected is not None:bits.append(f'<path d="M{x(selected)} 40 V230" stroke="#edba61" stroke-dasharray="5 5"/>')
    for j,(k,label,color) in enumerate(series):
        points=[(r['epoch'],r[k]) for r in rows if k in r];bits.append(f'<text x="{65+j*230}" y="23" style="fill:{color};font-weight:650">{esc(label)}</text>')
        bits.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.6" points="'+ ' '.join(f'{x(i):.2f},{y(v):.2f}' for i,v in points)+'"/>')
        for i,v in points:bits.append(f'<circle cx="{x(i):.2f}" cy="{y(v):.2f}" r="3.4" fill="{color}"><title>Epoch {i}: {v:.9g}</title></circle>')
    bits.append('</svg>');return ''.join(bits)

def write_csv(path,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)

def table(headers,rows):
    return '<div class="tablewrap"><table><thead><tr>'+''.join('<th>'+esc(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(c)+'</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def main():
    run=load(FULL); bench=load(TRAIN); epochs,summary=audit_model(run); trials,cert=audit_training(bench)
    obs=json.loads((MODEL/'20261208-reported-036-038.json').read_text());smoke=load(MODEL/'20261208-023801-smoke-037.toml'); best=run['restored_validation'];test=run['held_out_test'];max_grad=max(x.get('maximum_gradient_norm',0) for x in epochs)
    OUT.mkdir(exist_ok=True);write_csv(OUT/'rnn_training_trials.csv',trials);write_csv(OUT/'rnn_epochs.csv',epochs);write_csv(OUT/'rnn_reported_measurements.csv',obs['measurements'])
    tracks=[]
    for id in ('030','031','032'):
        path,=RNN.glob(f'*-{id}.toml');raw=load(path);cs=raw['configurations'];tracks.append((id,raw['name'],len(cs),sum(c.get('zero_heap') is True for c in cs),path.name))
    gradient_path,=(ROOT/'gradient_history').glob('*-034.toml');grad=load(gradient_path);gc=grad['configurations'];gzero=sum(c['independent_active_bytes']==c['independent_inactive_bytes']==c['independent_norm_bytes']==0 for c in gc)
    tracks += [('034',grad['name'],len(gc),gzero,gradient_path.name),('035',bench['name'],len(trials),cert['zero'],TRAIN.name)]
    cards=[('Held-out next-byte accuracy',f'{test["accuracy"]*100:.2f}%'),('Held-out bits / byte',f'{test["bits_per_byte"]:.6f}'),('Best validation loss',f'{best["mean_loss"]:.6f}'),('Selected epoch',str(run['best_epoch'])),('Trainable parameters',f'{run["parameter_count"]:,}'),('Raw FP32 weights','241.5 KiB'),('Training prediction pairs',f'{summary["pairs"]:,}'),('Parameter updates',f'{summary["updates"]:,}'),('Training time',f'{summary["training_seconds"]:.3f} s'),('Experiment wall time',f'{summary["wall_seconds"]:.3f} s'),('Sustained training throughput',f'{summary["bytes_per_second"]:,.0f} B/s'),('CPU regression assertions',f'{obs["regression_assertions"]:,}')]
    tiles=''.join(f'<div class="tile"><span>{esc(k)}</span><strong>{esc(v)}</strong></div>' for k,v in cards)
    cliptiles=f'<div class="tiles"><div class="tile"><span>Largest pre-clip norm</span><strong>{max_grad:,.0f}</strong></div><div class="tile"><span>Clipped updates</span><strong>{summary["clipped"]:,}</strong></div><div class="tile"><span>Clipping frequency</span><strong>{100*summary["clipped"]/summary["updates"]:.3f}%</strong></div></div>'
    gradient_rows=[x|{'threshold':run['max_norm']} for x in epochs[1:]]
    bench_table=table(('Precision','D','H','L','Clipping','Reference ms','Optimized ms','Speedup','B/s','Reference bytes','Ref allocs','Opt bytes','Opt allocs','Max error'),[(x['precision'],x['embedding_dim'],x['hidden_dim'],x['sequence_length'],x['clipping'],f'{x["reference_ms"]:.4f}',f'{x["optimized_ms"]:.4f}',f'{x["speedup"]:.3f}×',f'{x["bytes_per_second"]:,.0f}',f'{x["reference_bytes"]:,}',f'{x["reference_allocations"]:,}',x['optimized_bytes'],x['optimized_allocations'],f'{x["max_parameter_error"]:.3e}') for x in sorted(trials,key=lambda x:(x['precision'],x['hidden_dim'],x['sequence_length'],x['clipping']))])
    archive_table=table(('Experiment','Name','Configurations','Zero-heap configurations','Record'),tracks)
    obs_table=table(('Experiment','Fixture','Median ms','Timing samples','Allocated bytes','Allocations','Independent bytes'),[(x['id'],x['fixture'],x['median_ms'],x['samples'],x['allocated_bytes'],x['allocations'],x['independent_allocated_bytes']) for x in obs['measurements']])
    epoch_table=table(('Epoch','Train loss','Validation loss','Val accuracy','Val BPB','Gap','Train seconds','Train B/s','Clipped'),[(x['epoch'],f'{x["train_loss"]:.6f}',f'{x["validation_loss"]:.6f}',f'{100*x["validation_accuracy"]:.2f}%',f'{x["validation_bpb"]:.6f}',f'{x["generalization_gap"]:+.6f}',f'{x["train_seconds"]:.3f}' if x['epoch'] else '—',f'{x["bytes_per_second"]:,.0f}' if x['epoch'] else '—',x.get('clipped_steps','—')) for x in epochs])
    samples=''.join(f'<h3>Temperature {s["temperature"]} · seed {s["seed"]}</h3><pre>{esc(s["display_escaped"])}</pre>' for s in run['generation_samples'])
    styles='''*{box-sizing:border-box}html{color-scheme:dark}body{margin:0;background:#100d1b;color:#eae1f7;font:15px/1.55 system-ui,sans-serif}header{position:sticky;top:0;z-index:2;background:#171221;border-bottom:1px solid #47345f;padding:15px max(20px,calc((100vw - 1400px)/2));display:flex;gap:15px;align-items:center;justify-content:space-between;flex-wrap:wrap}a{color:#c7a0ff}nav{display:flex;gap:20px;flex-wrap:wrap}main{max-width:1400px;margin:auto;padding:28px 24px 60px}h1{font-size:clamp(28px,4vw,46px);margin:0;color:#ddbdff}h2{font-size:23px;color:#d7b7fa;margin:0 0 12px}h3{font-size:15px;color:#d7b7fa}p{max-width:100ch;color:#bdb0cf}.eyebrow{color:#a28abc;font-size:12px;text-transform:uppercase;letter-spacing:2px}.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:18px 0}.tile,section{border:1px solid #49355f;background:#1b1529;border-radius:12px;padding:17px;min-width:0}.tile span{display:block;color:#b8a9c8;font-size:12px}.tile strong{display:block;color:#e6caff;font-size:clamp(20px,2vw,28px);font-variant-numeric:tabular-nums;overflow-wrap:anywhere}section{margin:18px 0}.twocol{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}svg{display:block;width:100%;height:auto;background:#140f21;border-radius:8px}svg text{fill:#b8a9c8;font-size:12px;font-family:system-ui}.tablewrap{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:13px}th,td{padding:10px 12px;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums;border-bottom:1px solid #382c49}th{color:#d9c3f6;background:#29203b}th:first-child,td:first-child{text-align:left}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#100c18;border:1px solid #47365f;border-radius:8px;padding:14px;color:#e5dbef;font:14px/1.55 ui-monospace,monospace}code{overflow-wrap:anywhere;color:#d5bbff}summary{cursor:pointer;color:#d7b7fa;font-weight:650}footer{color:#9c8bb2;font-size:12px}@media(max-width:750px){.twocol{grid-template-columns:1fr}main{padding:20px 12px}header{position:static}}'''
    html_page=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Syntheris · Recurrent Observatory</title><style>{styles}</style></head><body><header><strong>🦇 SYNTHERIS / RESEARCH</strong><nav><a href="../../visualizations/output/Syntheris-Observatory.html">Neural Observatory</a><a href="index.html">CPU / GPU performance</a><a href="kernels.html">Kernel history</a></nav></header><main><div class="eyebrow">Experiment 037 · trained CPU baseline · 2026-12-07 local</div><h1>0.3 · Recurrent Ascension</h1><p>Maximum intelligence. Minimum matter. The complete trained vanilla RNN baseline, alongside separately measured computational certification.</p><div class="tiles">{tiles}</div><section><h2>Language modeling · fixed-parameter evaluation</h2><div class="twocol"><div>{svg_chart(epochs,[('train_loss','Training','#bba0ff'),('validation_loss','Validation','#74dbc8')],selected=9,ymin=0)}</div><div>{svg_chart(epochs[1:],[('train_loss','Training','#bba0ff'),('validation_loss','Validation','#74dbc8')],selected=9,ymin=1.72,ymax=1.82)}</div></div><p>Epoch 0 is untrained; gold marks epoch 9. Right plot magnifies epochs 1–10. The held-out test split was evaluated using the restored validation-selected checkpoint.</p><div class="twocol"><div>{svg_chart(epochs,[('validation_accuracy','Accuracy (fraction)','#74dbc8')],selected=9,ymin=0)}</div><div>{svg_chart(epochs,[('validation_bpb','Validation bits/byte','#bba0ff')],selected=9,ymin=0)}</div></div><details><summary>Exact epoch metrics</summary>{epoch_table}</details><p><a href="rnn_epochs.csv">Epoch data CSV</a> · <a href="../model_history/{FULL.name}">Original Experiment 037 TOML</a></p></section><section><h2>Exploding gradients · clipping in practice</h2>{cliptiles}{svg_chart(gradient_rows,[('maximum_gradient_norm','Maximum pre-clip norm','#edba61'),('threshold','Threshold','#74dbc8')],log=True,ymin=1,ymax=1e7)}<p>Logarithmic scale. Rare extreme gradients are genuine recorded pre-clipping norms, not post-clipping updates. At learning rate 0.1 and threshold 5, the idealized SGD update norm is bounded by 0.5, apart from rounding. This motivates the GRU baseline; it does not prove that removing clipping would have caused failure.</p></section><section><h2>Full-run throughput</h2>{svg_chart(epochs[1:],[('bytes_per_second','Training bytes/s','#bba0ff')],ymin=0)}<p>Training seconds exclude evaluation. Full experiment elapsed time includes both evaluations and checkpointing, but excludes the separate preflight test suite. No memory or power measurement was collected for the complete process.</p></section><section><h2>ZERO HEAP · Experiment 035 certification</h2><div class="tiles"><div class="tile"><span>Reported assertions</span><strong>624 / 624</strong></div><div class="tile"><span>Zero-heap configurations</span><strong>{cert['zero']} / {len(trials)}</strong></div><div class="tile"><span>Raw samples audited</span><strong>{cert['samples']:,}</strong></div><div class="tile"><span>Paired block wins</span><strong>{cert['block_wins']} / {cert['blocks']}</strong></div><div class="tile"><span>Median speedup</span><strong>{cert['median_speedup']:.3f}×</strong></div><div class="tile"><span>Maximum speedup</span><strong>{max(x['speedup'] for x in trials):.3f}×</strong></div></div>{bench_table}<p>Every raw timing median, P95, block median, ratio and allocation field was checked. Both implementations start from fresh equal weights per timing sample; the reference lacks some integrated preflight checks. This is a measured single-step comparison, not a model-quality or full-corpus speedup. <a href="rnn_training_trials.csv">Trial summary CSV</a> · <a href="../rnn_history/{TRAIN.name}">Original raw timing TOML</a></p></section><section><h2>Recurrent research archive</h2>{archive_table}<p>Configuration-level zero-heap counts are from the original records, not newly executed Julia tests. Experiment 034 checks all three independent gradient paths; 031 groups sequential and projected kernels within each configuration.</p><h3>Epoch, evaluation and generation (036 / 038)</h3>{obs_table}<p>Terminal-reported observations, no raw sample arrays supplied. Strong clipping and inactive clipping follow different weight trajectories. Partial evaluation includes its tail; the noisier median should not be interpreted as a controlled overhead. <a href="rnn_reported_measurements.csv">Observation CSV</a></p></section><section><h2>Generated language · epoch 9</h2><p>Recorded 256-byte continuations. Greedy repetition and incoherent sampled sentences remain model limitations. Validity and coherence are not implied by next-byte accuracy.</p>{samples}<p>Smoke baseline (2 epochs on 8,193 bytes): validation loss {smoke['best_validation_loss']:.6f}. The smoke and full runs differ in corpus coverage; this is a developmental illustration, not a controlled architecture comparison.</p></section><section><h2>Provenance and release gates</h2><p>Julia {esc(run['julia_version'])}; {esc(run['cpu'])}; {run['julia_threads']} Julia thread, {run['blas_threads']} BLAS thread. CUDA skipped; 10,806 executed CPU assertions passed. Fixed sequence length {run['sequence_length']}, zero initial hidden state per chunk. Training excludes {run['epochs'][1]['online_training']['remaining_pairs']} tail pairs per epoch; evaluation covers all pairs.</p><p>Reported Git revision <code>{esc(run['git_revision'])}</code>; dirty = <strong>{str(run['git_dirty']).lower()}</strong>. The precise working tree has not been reconstructed. The checkpoint digest was recorded by the run, not independently checked against the absent checkpoint file.</p><p>Selected checkpoint: <code>{esc(run['best_checkpoint'])}</code><br>Recorded SHA-256: <code>{esc(run['best_checkpoint_sha256'])}</code></p><details><summary>Dataset fingerprints</summary>{table(('Split','Bytes','SHA-256'),[(k,run[k]['bytes'],run[k]['sha256']) for k in ('train','validation','test')])}</details><p>Archive file SHA-256: <code>{hashlib.sha256(FULL.read_bytes()).hexdigest()}</code></p><p>Zero heap means warmed Julia-managed allocation results from the tested computational paths; it does not establish zero resident memory, zero BLAS-internal allocation, or an allocation-free full release process.</p></section><footer>Offline research companion · Original records preserved · Regenerate using recurrent_observatory.py</footer></main></body></html>'''
    (OUT/'recurrent.html').write_text(html_page,encoding='utf-8');print(f'Validated {len(trials)} configurations, {cert["samples"]} raw timings and {len(epochs)} epoch records. Wrote {OUT / "recurrent.html"}')

if __name__=='__main__':main()
