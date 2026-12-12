/* Syntheris Neural Web
 * One trainable parameter = one concrete graph edge, including bias-source links.
 * No connection sampling in static rendering. Animation samples activity pulses only.
 * Structural edges are not evidence of activation or recorded tensor values.
 */
(() => {
'use strict';
const COLORS=['#bba0ff','#6edbdb','#e0a0f8','#fab37a','#74c7f4','#83e4b6','#ec99c9'];
const reduceMotion=window.matchMedia?.('(prefers-reduced-motion: reduce)').matches || false;
const fmt=n=>Number(n).toLocaleString('en-US');
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
function random32(x){x=(Math.imul(x^0x9e3779b9, 0x85ebca6b))|0;x=(Math.imul(x^(x>>>13), 0xc2b2ae35))|0;return (x^(x>>>16))>>>0}
function makeGraph(panel){
 const arch=panel.dataset.arch,groups=[...panel.querySelectorAll('.web-tensor-spec')].map((el,gi)=>({
  name:el.dataset.name,shape:el.dataset.shape.split(',').map(Number),count:Number(el.dataset.count),start:0,color:COLORS[gi%COLORS.length],values:null
 }));
 let total=0;for(const g of groups){if(g.shape.reduce((a,b)=>a*b,1)!==g.count)throw Error('Invalid tensor count: '+g.name);g.start=total;total+=g.count}
 if(total!==Number(panel.dataset.total))throw Error(`Parameter inventory mismatch: ${total} !== ${panel.dataset.total}`);
 const vocab=Number(panel.dataset.vocab),dim=Number(panel.dataset.dim),context=Number(panel.dataset.context),hidden=(panel.dataset.hidden||'').split(',').filter(Boolean).map(Number);
 const layers=[];function layer(key,label,size,kind){layers.push({key,label,size,kind,x:0,nodes:[]})}
 layer('token','INPUT TOKENS',vocab,'input');layer('embedding','SHARED EMBEDDING',dim,'embed');
 if(arch==='mlp_ngram'){layer('features',`CONTEXT × ${context}`,dim*context,'feature');hidden.forEach((size,i)=>layer('hidden'+(i+1),`HIDDEN ${i+1}`,size,'hidden'))}
 if(arch==='vanilla_rnn'){layer('previous','PREVIOUS STATE · t−1',hidden[0],'hidden');layer('current','CURRENT STATE · t',hidden[0],'hidden')}
 layer('output','OUTPUT LOGITS',vocab,'output');
 const by=Object.fromEntries(layers.map(l=>[l.key,l]));
 const width=1720,height=960;const minX=154,maxX=width-154;
 layers.forEach((l,li)=>{l.x=minX+(maxX-minX)*li/(layers.length-1);const y1=152,y2=808;
  for(let i=0;i<l.size;i++){let y=y1+((i+.5)/l.size)*(y2-y1), jitter= Math.sin(i*2.399 + li*3.77)*Math.min(8,18/(l.size*.11+1));l.nodes.push({x:l.x+Math.sin(i*1.731+li*4.39)*6,y:y+jitter})}
 });
 const biasNodes={};for(const g of groups){if(!g.name.toLowerCase().includes('bias'))continue;let dest=g.name==='Hidden bias'?'current':g.name.startsWith('Hidden ')?('hidden'+(Number(g.name.match(/^Hidden (\d+)/)?.[1])||1)):'output';let l=by[dest];biasNodes[g.name]={x:l.x-100,y:888,label:g.name}};
 const eXY=new Float32Array(total*4),eGroup=new Uint16Array(total),eIndex=new Uint32Array(total);
 let pos=0;const graphData=[];
 for(const [gi,g] of groups.entries()){
  let src,dst,kind;
  if(g.name==='Embedding table'){src=by.token;dst=by.embedding;kind=arch==='vanilla_rnn'?'matrix':'embedding'}
  else if(arch==='vanilla_rnn'&&g.name==='Input weights'){src=by.embedding;dst=by.current;kind='matrix'}
  else if(arch==='vanilla_rnn'&&g.name==='Recurrent weights'){src=by.previous;dst=by.current;kind='matrix'}
  else if(arch==='vanilla_rnn'&&g.name==='Hidden bias'){src=biasNodes[g.name];dst=by.current;kind='bias'}
  else if(/^Hidden \d+ weights$/.test(g.name)){const i=Number(g.name.match(/^Hidden (\d+)/)[1]);src=by[i===1?'features':'hidden'+(i-1)];dst=by['hidden'+i];kind='matrix'}
  else if(/^Hidden \d+ bias$/.test(g.name)){const i=Number(g.name.match(/^Hidden (\d+)/)[1]);src=biasNodes[g.name];dst=by['hidden'+i];kind='bias'}
  else if(g.name==='Output projection weights'){src=by[arch==='vanilla_rnn'?'current':arch==='mlp_ngram'?'hidden'+hidden.length:'embedding'];dst=by.output;kind='matrix'}
  else if(g.name==='Output projection bias'){src=biasNodes[g.name];dst=by.output;kind='bias'}
  else throw Error('Unsupported tensor '+g.name);
  if(!src||!dst)throw Error('Missing neural layer for '+g.name);
  graphData.push({group:g,src,dst,kind});
  for(let i=0;i<g.count;i++){
   const row=i%g.shape[0],col=g.shape.length===2?Math.floor(i/g.shape[0]):0;
   const from=kind==='bias'?src:(kind==='embedding'?src.nodes[row]:src.nodes[col]);const to=dst.nodes[kind==='embedding'?col:row];
   if(!from||!to)throw Error(`Graph index invalid for ${g.name} ${row},${col}`);
   const p=pos*4;eXY[p]=from.x;eXY[p+1]=from.y;eXY[p+2]=to.x;eXY[p+3]=to.y;eGroup[pos]=gi;eIndex[pos]=i;pos++;
  }
 }
 if(pos!==total)throw Error('Missing parameter edges');
 const routing=[];if(arch==='mlp_ngram'){for(let i=0;i<by.features.size;i++){routing.push([by.embedding.nodes[i%dim],by.features.nodes[i]])}}
 return {arch,groups,layers,biasNodes,total,width,height,eXY,eGroup,eIndex,routing,graphData};
}
function initPanel(panel){
 if(panel.dataset.initialized)return;panel.dataset.initialized='true';
 const graph=makeGraph(panel),canvas=panel.querySelector('.web-canvas'),ctx=canvas.getContext('2d',{alpha:false});
 const stage=panel.querySelector('.web-stage'),select=panel.querySelector('.web-group'),tip=panel.querySelector('.web-tip'),inspector=panel.querySelector('.web-inspector'),mode=panel.querySelector('.web-mode');
 const zoomSlider=panel.querySelector('.web-zoom'),jump=panel.querySelector('.web-jump'),animBtn=panel.querySelector('.web-animate');
 for(const [i,g] of graph.groups.entries()){let opt=document.createElement('option');opt.value=String(i);opt.textContent=`${g.name} · ${fmt(g.count)}`;select.append(opt)}
 jump.max=String(graph.total);
 let W=100,H=100,dpr=1,scale=1,fitScale=1,ox=0,oy=0,selected=null,pinned=false,mouse=null,drag=null,playing=!reduceMotion,raf=0,lastFrame=0,lastHover=0,tickCount=0,focusGroup=-1;
 const bg=document.createElement('canvas');bg.width=graph.width;bg.height=graph.height;const bctx=bg.getContext('2d',{alpha:true});
 function geometry(index){let p=index*4;return [graph.eXY[p],graph.eXY[p+1],graph.eXY[p+2],graph.eXY[p+3]]}
 function composeBase(){
  bctx.clearRect(0,0,bg.width,bg.height);const grad=bctx.createRadialGradient(graph.width*.50,graph.height*.49,70,graph.width*.5,graph.height*.5,graph.width*.7);
  grad.addColorStop(0,'#1d1439b0');grad.addColorStop(.55,'#0c102640');grad.addColorStop(1,'#090c1800');bctx.fillStyle=grad;bctx.fillRect(0,0,bg.width,bg.height);
  for(let i=0;i<400;i++){let x=random32(i+27)%graph.width,y=random32(i*7+999)%graph.height;bctx.fillStyle=i%10===0?'rgba(199,176,255,.32)':'rgba(153,176,217,.14)';bctx.fillRect(x,y, i%21===0?1.7:1, i%21===0?1.7:1)}
  bctx.save();bctx.globalCompositeOperation='screen';
  for(const [gi,g] of graph.groups.entries()){
   if(focusGroup>=0&&focusGroup!==gi)continue;
   let count=g.count;
   // Every parameter is an independent stroked edge. Independent strokes accumulate
   // alpha in dense regions, revealing the actual weave rather than a flat wash.
   const denseAlpha= count>10000?.009:count>4500?.023:count>1000?.035:count>500?.054:.14;
   bctx.strokeStyle=g.color;bctx.globalAlpha=focusGroup>=0?Math.min(.8,denseAlpha*2.5):denseAlpha;
   bctx.lineWidth=count>10000?.76:count>5000?.93:1.2;
   for(let edge=g.start;edge<g.start+count;edge++){const p=edge*4;bctx.beginPath();bctx.moveTo(graph.eXY[p],graph.eXY[p+1]);bctx.lineTo(graph.eXY[p+2],graph.eXY[p+3]);bctx.stroke()}
  }
  bctx.restore();
  if(graph.routing.length){bctx.save();bctx.strokeStyle='#9a91cb';bctx.globalAlpha=.08;bctx.setLineDash([3,6]);bctx.beginPath();for(const [a,b] of graph.routing){bctx.moveTo(a.x,a.y);bctx.lineTo(b.x,b.y)}bctx.stroke();bctx.restore()}
  bctx.textAlign='center';
  for(const l of graph.layers){const color=l.kind==='input'?'#e9b66c':l.kind==='output'?'#f59ccb':l.kind==='hidden'?'#91e2d9':l.kind==='feature'?'#85bbfa':'#c5a9ff';
   bctx.fillStyle='rgba(223,203,255,.92)';bctx.font='700 17px ui-sans-serif,system-ui';bctx.fillText(l.label,l.x,93);
   bctx.font='13px ui-monospace,monospace';bctx.fillStyle='#9488af';bctx.fillText(`${fmt(l.size)} units`,l.x,116);
   for(let i=0;i<l.nodes.length;i++){const n=l.nodes[i];bctx.beginPath();bctx.arc(n.x,n.y,l.size>100?2.65:4.6,0,Math.PI*2);bctx.fillStyle=color;bctx.globalAlpha=l.size>100?.60:.82;bctx.fill()}
   bctx.globalAlpha=1;
  }
  for(const b of Object.values(graph.biasNodes)){bctx.fillStyle='#ffc88f';bctx.beginPath();bctx.arc(b.x,b.y,7,0,Math.PI*2);bctx.fill();bctx.fillStyle='#c29cb3';bctx.font='12px ui-sans-serif';bctx.fillText('bias',b.x,b.y+25)}
 }
 function syncZoom(){zoomSlider.value=clamp(Math.round(Math.log2(scale/fitScale)*21),0,100)}
 function fit(){const top=Math.min(H*.30,parseFloat(getComputedStyle(panel).getPropertyValue("--map-top"))||0),bottom=Math.min(H*.20,130);fitScale=Math.max(.01,Math.min((W-32)/graph.width,(H-top-bottom-26)/graph.height));scale=fitScale;ox=(W-graph.width*scale)/2;oy=top+(H-top-bottom-graph.height*scale)/2;syncZoom();draw()}
 function resize(){const r=stage.getBoundingClientRect();W=Math.max(80,r.width);H=Math.max(80,r.height);dpr=Math.min(window.devicePixelRatio||1,2);canvas.width=Math.round(W*dpr);canvas.height=Math.round(H*dpr);ctx.setTransform(dpr,0,0,dpr,0,0);fit()}
 function draw(ts=0){if(!W||!H)return;ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle='#090b18';ctx.fillRect(0,0,W,H);ctx.save();ctx.translate(ox,oy);ctx.scale(scale,scale);ctx.drawImage(bg,0,0);
  if(playing){const pulseCount=Math.min(160,Math.max(18,Math.round(graph.total*.011)));for(let k=0;k<pulseCount;k++){
    let id=random32(k*911+71)%graph.total;if(focusGroup>=0){const g=graph.groups[focusGroup];id=g.start+(random32(k*911+71)%g.count)}
    const p=id*4,t=(tickCount*.0045 + k*.131) %1, x=graph.eXY[p]+t*(graph.eXY[p+2]-graph.eXY[p]),y=graph.eXY[p+1]+t*(graph.eXY[p+3]-graph.eXY[p+1]);
    if(x*scale+ox < -8||y*scale+oy < -8||x*scale+ox > W+8||y*scale+oy > H+8)continue;
    ctx.beginPath();ctx.arc(x,y,2.25/Math.min(2,Math.sqrt(Math.max(.1,scale/fitScale))),0,Math.PI*2);
    ctx.fillStyle=k%4===0?'#fcdbff':graph.groups[graph.eGroup[id]].color;ctx.shadowBlur=11;ctx.shadowColor=ctx.fillStyle;ctx.globalAlpha=.8;ctx.fill();ctx.shadowBlur=0;ctx.globalAlpha=1;
   }}
  if(selected!==null){const p=selected*4;ctx.beginPath();ctx.moveTo(graph.eXY[p],graph.eXY[p+1]);ctx.lineTo(graph.eXY[p+2],graph.eXY[p+3]);ctx.strokeStyle='#ffffff';ctx.lineWidth=3/scale;ctx.shadowColor='#d6a0ff';ctx.shadowBlur=16/scale;ctx.stroke();ctx.shadowBlur=0;for(const x of [0,2]){ctx.beginPath();ctx.arc(graph.eXY[p+x],graph.eXY[p+x+1],6/scale,0,Math.PI*2);ctx.fillStyle='#fff';ctx.fill()}}
  ctx.restore();
 }
 function frame(t){if(!panel.isConnected){raf=0;observer.disconnect();return}if(!playing){raf=0;return}if(document.hidden){raf=requestAnimationFrame(frame);return}if(t-lastFrame>33){lastFrame=t;tickCount++;draw(t)}raf=requestAnimationFrame(frame)}
 function start(){if(!playing||raf)return;raf=requestAnimationFrame(frame)}
 function stop(){if(raf)cancelAnimationFrame(raf);raf=0}
 function describe(id){if(id==null)return `Every parameter has a unique connection. Click a strand or jump to its address.`;
  const gi=graph.eGroup[id],g=graph.groups[gi],i=graph.eIndex[id],row=i%g.shape[0],col=g.shape.length===2?Math.floor(i/g.shape[0]):null;
  const coords=col===null?`bias [${row+1}]`:`weight [row ${row+1}, column ${col+1}]`;
  const val=g.values?`Value: ${g.values[i].toPrecision(8)}`:'Value: not exported (structural only)';
  return `${g.name}\n${coords}\nTensor parameter ${fmt(i+1)} / ${fmt(g.count)}\nGlobal parameter #${fmt(id+1)} / ${fmt(graph.total)}\n${val}`;
 }
 function inspect(id,keep=false){if(pinned&&!keep)return;selected=id;const msg=describe(id);inspector.textContent=msg.replaceAll('\n',' · ');tip.hidden=id===null;if(id!==null){tip.textContent=msg}draw()}
 function nearest(ev){const rect=canvas.getBoundingClientRect(),x=(ev.clientX-rect.left-ox)/scale,y=(ev.clientY-rect.top-oy)/scale;let best=null,bestDist=Math.pow(13/scale,2);
  for(let id=0;id<graph.total;id++){if(focusGroup>=0&&graph.eGroup[id]!==focusGroup)continue;const p=id*4,ax=graph.eXY[p],ay=graph.eXY[p+1],bx=graph.eXY[p+2],by=graph.eXY[p+3],dx=bx-ax,dy=by-ay,dd=dx*dx+dy*dy,t=dd?clamp(((x-ax)*dx+(y-ay)*dy)/dd,0,1):0,px=ax+t*dx,py=ay+t*dy;const d=(x-px)**2+(y-py)**2;if(d<bestDist){bestDist=d;best=id}}
  return best;
 }
 function setFocus(idx){focusGroup=idx;composeBase();selected=null;pinned=false;tip.hidden=true;
  if(idx>=0){const e=graph.graphData[idx],minX=Math.min(e.src.x||e.src.nodes[0].x,e.dst.nodes[0].x)-130,maxX=Math.max(e.src.x||e.src.nodes[0].x,e.dst.nodes[0].x)+130;scale=Math.min((W-50)/(maxX-minX),(H-34)/graph.height);ox=W/2-(minX+maxX)/2*scale;oy=(H-graph.height*scale)/2;syncZoom();draw()}else fit();
 }
 function jumpTo(id){if(!Number.isInteger(id)||id<0||id>=graph.total)return;selected=id;pinned=true;const p=id*4,mx=(graph.eXY[p]+graph.eXY[p+2])/2,my=(graph.eXY[p+1]+graph.eXY[p+3])/2;
  scale=Math.max(scale,Math.min(fitScale*3,1.7));ox=W/2-mx*scale;oy=H/2-my*scale;syncZoom();inspect(id,true)}
 canvas.addEventListener('wheel',e=>{e.preventDefault();const r=canvas.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top,old=scale;scale=clamp(scale*(e.deltaY<0?1.22:.82),fitScale*.4,fitScale*100);ox=x-(x-ox)*scale/old;oy=y-(y-oy)*scale/old;syncZoom();draw()},{passive:false});
 canvas.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY,moved:false};canvas.setPointerCapture(e.pointerId)});
 canvas.addEventListener('pointermove',e=>{if(drag){let dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(Math.abs(dx)+Math.abs(dy)>1)drag.moved=true;ox+=dx;oy+=dy;drag.x=e.clientX;drag.y=e.clientY;draw()}else if(performance.now()-lastHover>75){lastHover=performance.now();inspect(nearest(e))}});
 canvas.addEventListener('pointerup',e=>{if(!drag)return;let moved=drag.moved;drag=null;if(!moved){if(pinned){pinned=false;inspect(null,true)}else{let id=nearest(e);if(id!==null){pinned=true;inspect(id,true)}}}});
 canvas.addEventListener('pointercancel',()=>drag=null);canvas.addEventListener('pointerleave',()=>{if(!pinned)inspect(null)});
 panel.querySelector('.web-fit').addEventListener('click',()=>{focusGroup=-1;select.value='all';composeBase();pinned=false;selected=null;tip.hidden=true;fit()});
 select.addEventListener('change',()=>setFocus(select.value==='all'?-1:Number(select.value)));
 animBtn.textContent=playing?'Pause pulses':'Play pulses';animBtn.addEventListener('click',()=>{playing=!playing;animBtn.textContent=playing?'Pause pulses':'Play pulses';if(playing)start();else{stop();draw()}});
 zoomSlider.addEventListener('input',e=>{const target=fitScale*Math.pow(2,Number(e.target.value)/21),x=W/2,y=H/2,old=scale;scale=target;ox=x-(x-ox)*scale/old;oy=y-(y-oy)*scale/old;draw()});
 panel.querySelector('.web-go').addEventListener('click',()=>jumpTo(Number(jump.value)-1));jump.addEventListener('keydown',e=>{if(e.key==='Enter')jumpTo(Number(jump.value)-1)});
 panel.querySelector('.web-upload').addEventListener('change',async(e)=>{const file=e.target.files?.[0];if(!file)return;try{
  if(file.size>120*1024*1024)throw Error('JSON snapshot larger than 120 MiB');const obj=JSON.parse(await file.text());
  if(obj.schema_version!==1||obj.model_id!==panel.dataset.modelId)throw Error('Snapshot model ID or schema mismatch');
  if(!Array.isArray(obj.tensors)||obj.tensors.length!==graph.groups.length)throw Error('Tensor inventory mismatch');
  for(const g of graph.groups){let ts=obj.tensors.filter(t=>t.name===g.name);if(ts.length!==1)throw Error('Missing or duplicate tensor '+g.name);let t=ts[0];if(!Array.isArray(t.shape)||t.shape.join(',')!==g.shape.join(',')||!Array.isArray(t.values)||t.values.length!==g.count)throw Error('Shape mismatch in '+g.name);if(!t.values.every(v=>typeof v==='number'&&Number.isFinite(v)))throw Error('Nonfinite values in '+g.name)}
  for(const g of graph.groups)g.values=Float64Array.from(obj.tensors.find(t=>t.name===g.name).values);
  mode.textContent='Real tensor values loaded locally · sign colors: mint positive, rose negative';composeBase();draw();if(selected!==null)inspect(selected,true);
  // Recolor exact individual strands without changing their positions.
 }catch(err){mode.textContent='Snapshot rejected: '+err.message}finally{e.target.value=''}
 });
 // Overlay exact-value coloration for snapshots on the cached web.
 const originalCompose=composeBase;
 composeBase=function(){originalCompose();const loaded=graph.groups.some(g=>g.values);if(!loaded)return;
  bctx.save();bctx.globalCompositeOperation='screen';for(const g of graph.groups){if(!g.values)continue;if(focusGroup>=0&&graph.groups[focusGroup]!==g)continue;let max=0;for(let i=0;i<g.count;i++)max=Math.max(max,Math.abs(g.values[i]));max||=1;
   for(let i=0;i<g.count;i++){let val=g.values[i],alpha=.05+.20*Math.sqrt(Math.abs(val)/max);const p=(g.start+i)*4;bctx.beginPath();bctx.moveTo(graph.eXY[p],graph.eXY[p+1]);bctx.lineTo(graph.eXY[p+2],graph.eXY[p+3]);bctx.strokeStyle=val>=0?'#4fe7bd':'#f06ca6';bctx.globalAlpha=alpha;bctx.lineWidth=.55;bctx.stroke()}
  }bctx.restore()};
 const observer=new ResizeObserver(resize);observer.observe(stage);composeBase();resize();if(playing)start();
 // Debug/validation metadata intentionally exposed to local test harnesses.
 panel.dataset.renderedParameters=String(graph.total);panel.dataset.layers=String(graph.layers.length);panel.dataset.edgesComplete=String(graph.eXY.length/4===graph.total);
}
function attach(pane){if(!pane)return;pane.querySelectorAll('.parameter-web').forEach(panel=>initPanel(panel))}
window.SyntherisNeuralWeb={init:attach};
attach(document.getElementById('primary-pane'));attach(document.getElementById('secondary-pane'));
})();
