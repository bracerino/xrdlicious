import { powderGestures, intensityRange, angleTicks } from "./powder-gestures.js";
import { sourceMenu } from "./sources.js";
import { $, context, frame, save } from "./common.js";

const canvas = $("preview"), status = $("status");
let worker, baseline, current, options, result, epoch = 0;
let busy = false, pending = false, reset = true;

export function reference(model) {
  baseline = current = model;
  configure();
}
export function configure(settings) {
  if (settings) {
    $("source").value = settings.neutron ? "ND" : "XRD";
    $("wave").value = settings.wavelength;
    $("start").value = settings.lo;
    $("end").value = settings.hi;
    syncSource();
  }
  options = {neutron:$("source").value==="ND", wavelength:$("wave").valueAsNumber,
    lo:$("start").valueAsNumber, hi:$("end").valueAsNumber, track:$("track").checked};
  range = limits = null;
  gestures(null);
  epoch++;
  result = null;
  $("peakSummary").textContent="";
  $("peakRows").replaceChildren();
  $("peakLimit").textContent="";
  reset = true;
  preview(current);
}
for (const id of ["source","wave","start","end"]) $(id).oninput = () => configure();
const syncSource = sourceMenu("waveSource","source","wave",() => configure());
$("track").onchange = () => {
  options.track = $("track").checked;
  preview(current);
};

export function preview(model) {
  current = model;
  if (!model || $("live").hidden) return;
  pending = true;
  if (!worker) {
    worker = new Worker(new URL("./worker.js",import.meta.url), {type:"module"});
    worker.onmessage = ({data}) => {
      busy = false;
      if (epoch===data.epoch) {
        if (data.error) reset = true;
        result = data;
        paint();
      }
      if (pending) dispatch();
    };
    worker.onerror = () => {
      busy = false;
      result = {error:"Could not start the preview worker."};
      paint();
    };
  }
  if (!result) {
    status.dataset.error = false;
    status.textContent = "Calculating…";
    context(canvas);
  }
  dispatch();
}
// Keep one calculation in flight and one latest snapshot. Never queue a
// backlog of obsolete mouse positions, and always send the final position.
const dispatch = frame(() => {
  if (busy || !pending) return;
  busy = true;
  pending = false;
  worker.postMessage({epoch, original:reset ? baseline : null, model:current, options});
  reset = false;
});

let range, limits;
function resetView() {
  range = limits = null;
  paint();
}
const gestures = powderGestures(canvas,(factor,anchor,shift,next,dy)=>{
  if (!range) return;
  const [a,b]=range;
  const span=options.hi-options.lo;
  const width=Math.min(span,Math.max(span*1e-6,(b-a)*factor));
  const start=Math.max(options.lo,Math.min(options.hi-width,a+(b-a-width)*anchor+shift*(b-a)));
  range=[start,start+width];
  limits=intensityRange(limits,next,dy);
  paint();
},resetView);
$("liveFit").onclick = resetView;
const weak = () => limits?.[0]===0 && limits[1]===10;
$("weak").onclick = () => {limits=weak() ? null : [0,10];paint();};
$("indices").onclick = () => {
  $("indices").setAttribute("aria-pressed",!shown("indices"));
  paint();
};
$("peakDetails").ontoggle = () => paint();

const keys=["original","edited"];
const shown=id=>$(id).getAttribute("aria-pressed")==="true";
for (const id of keys) {
  $(id).onclick=()=>{
    $(id).setAttribute("aria-pressed",!shown(id));
    if (!keys.some(shown)) $(keys.find(k=>k!==id)).setAttribute("aria-pressed",true);
    paint();
  };
}

function nearest(series,t) {
  let a=0,b=series.length;
  while (a<b) {
    const mid=(a+b)>>1;
    if (series[mid][0]<t) a=mid+1;
    else b=mid;
  }
  return a && (a===series.length || t-series[a-1][0]<series[a][0]-t) ? series[a-1] : series[a];
}

// Rust matches the peaks. Only build rows for the open table and the current view.
let visibleRows=[];
function compare({rows,same_cell:sameCell,tracked},unit,lo,hi) {
  const tally={new:0,lost:0,shifted:0,changed:0,entered:0,left:0};
  const parts=new Map();
  const marks=[];
  let largest=0;
  visibleRows=[];
  for (const {hkl,original:[from,a],edited:[to,b],outside} of rows) {
    const t=to ?? from;
    if (t<lo || t>hi) continue;
    const row={hkl,from,to,t,a:a/unit,b:b/unit};
    row.change=row.b-row.a;
    row.different=Math.abs(row.change)>1e-7;
    if (from===null || to===null) {
      const added=from===null;
      row.kind=added ? (outside?"entered":"new") : (outside?"left":"lost");
      if (!outside && (sameCell || tracked)) marks.push([t,added?"edited":"original"]);
    } else {
      row.shift=to-from;
      if (Math.abs(row.shift)>=1e-5) {
        tally.shifted++;
        if (Math.abs(row.shift)>Math.abs(largest)) largest=row.shift;
      } else if (row.different) tally.changed++;
      parts.set(from,(parts.get(from)||0)+1);
    }
    if (row.kind) tally[row.kind]++;
    visibleRows.push(row);
  }
  $("trackLabel").hidden=sameCell;
  $("peakTable").classList.toggle("tracked",tracked);
  $("peakHelp").textContent=tracked ?
    "Rows follow each reflection. If a peak splits, its original intensity is divided between the components." :
    "Angles match within 0.00001°."+(sameCell?"":" A shifted peak occupies two rows.");
  $("peakHelp").textContent+=" A dash means below 0.001% of that pattern’s maximum.";
  const plural=(n,one,many)=>n+" "+(n===1?one:many);
  const unmatched=!sameCell && !tracked;
  const stats=[], push=(text,kind="")=>stats.push([text,kind]);
  if (tally.shifted) push(plural(tally.shifted,"peak shifted","peaks shifted")+", up to "+signed(largest,3)+"°","shifted");
  const split=[...parts.values()].filter(n=>n>1).length;
  if (tracked && split) push(split+" split","shifted");
  if (tally.new) push(tally.new+(unmatched?" edited-only":" new"),"added");
  if (tally.lost) push(tally.lost+(unmatched?" original-only":" lost"),"missing");
  if (tally.entered) push(tally.entered+" entered the range");
  if (tally.left) push(tally.left+" left the range");
  if (tally.changed) push(plural(tally.changed,"intensity changed","intensities changed"));
  if (sameCell && tally.changed && !tally.new && !tally.lost) stats.unshift(["Same positions"]);
  if (!stats.length) push(visibleRows.length?"Patterns match in view":"No peaks in view");
  $("peakSummary").replaceChildren(...stats.map(([text,kind=""])=>{
    const chip=document.createElement("span");
    chip.className="chip "+kind;
    chip.textContent=text;
    return chip;
  }));
  if ($("peakDetails").open) fillTable();
  return marks;
}
const signed=(v,digits)=>(v>0?"+":"")+v.toFixed(digits);
const describe={new:"Edited only",lost:"Original only",entered:"Entered range",left:"Left range"};
function fillTable() {
  const rows=document.createDocumentFragment();
  const format=v=>String(Number(v.toPrecision(6)));
  for (const row of visibleRows.slice(0,100)) {
    const line=document.createElement("tr");
    const cells=[row.hkl,row.t.toFixed(5),row.shift===undefined?"—":
        Math.abs(row.shift)<1e-5?"0":signed(row.shift,5),
      row.from===null?"—":format(row.a),row.to===null?"—":format(row.b),
      describe[row.kind] ?? (row.different?(row.change>0?"+":"")+format(row.change):"0")];
    cells.forEach((text,i)=>{
      const cell=line.insertCell();
      cell.textContent=text;
      if (i===2) cell.className="shift";
    });
    if (row.kind) line.className="unique "+(row.from===null?"added":"missing");
    line.tabIndex=0;
    line.onclick=()=>zoomTo(row);
    line.onkeydown=e=>{if (e.key==="Enter") zoomTo(row);};
    rows.append(line);
  }
  $("peakRows").replaceChildren(rows);
  $("peakLimit").textContent=visibleRows.length>100?"First 100 of "+visibleRows.length+" rows. The CSV has them all.":"Click a row to zoom";
}
function zoomTo({from,to,t}) {
  const a=Math.min(from??t,to??t), b=Math.max(from??t,to??t);
  const half=Math.max(1.5,b-a), middle=(a+b)/2;
  range=[Math.max(options.lo,middle-half),Math.min(options.hi,middle+half)];
  limits=null;
  paint();
}
$("peakCsv").onclick=()=>{
  const lines=visibleRows.map(r=>['"'+r.hkl+'"',r.from??"",r.to??"",r.shift??"",
    r.from===null?"":r.a,r.to===null?"":r.b,r.change,describe[r.kind]??""].join(","));
  save("peak-comparison.csv",["hkl,2theta original (deg),2theta edited (deg),shift (deg),"+
    "original intensity,edited intensity,difference,note",...lines].join("\n")+"\n");
};

// Strongest peaks first. Skip any label that would touch another one.
function indexLabels(ctx,series,lo,hi,x,y,left,width,top) {
  const s=series.at(-1);
  ctx.save();
  ctx.font="600 12px system-ui";
  ctx.textAlign="center";
  ctx.fillStyle="#2d3f63";
  ctx.strokeStyle="#ffffffe6";
  ctx.lineWidth=3;
  ctx.lineJoin="round";
  const placed=[];
  const visible=s.points.filter(p=>p[0]>=lo && p[0]<=hi).sort((a,b)=>b[1]-a[1]);
  for (const [t,v,hkl] of visible.slice(0,150)) {
    const half=ctx.measureText(hkl).width/2+3;
    const cx=Math.min(left+width-half,Math.max(left+half,x(t)));
    // Sit above both patterns where their sticks coincide.
    const highest=Math.max(v,...series.map(({points})=>{
      const p=nearest(points,t);
      return p && Math.abs(x(p[0])-x(t))<8 ? p[1] : 0;
    }));
    // Labels of sticks cut off by the zoom go above the plot.
    const cy=Math.max(top-9,y(highest)-11);
    if (cy>top+canvas.clientHeight-90) continue;
    if (placed.some(([u,w,h])=>Math.abs(u-cx)<h+half && Math.abs(w-cy)<14)) continue;
    // Keep clear of taller neighbouring sticks.
    if (visible.some(p=>p[1]>v && Math.abs(x(p[0])-cx)<half && y(p[1])<cy+3 && p[0]!==t)) continue;
    placed.push([cx,cy,half]);
    ctx.strokeText(hkl,cx,cy);
    ctx.fillText(hkl,cx,cy);
  }
  ctx.restore();
}

const paint = frame(() => {
  if (!canvas.clientWidth || !result) return;
  const ctx = context(canvas);
  status.dataset.error = Boolean(result.error);
  if (result.error) {
    status.textContent = result.error;
    $("peakSummary").textContent="";
    $("peakRows").replaceChildren();
    $("peakLimit").textContent="";
    gestures(null);
    return;
  }
  const {reference,edited} = result;
  const unit = (reference.length?reference:edited).reduce((m,p)=>Math.max(m,p[1]),0)/100 || 1;
  $("normalization").textContent=reference.length?"Both patterns use the original maximum as 100.":
    edited.length?"No original peaks in range. Edited maximum = 100.":"No peaks in the selected range.";
  const series=[
    {id:"original", name:"Original", points:reference, color:"#1758b6"},
    {id:"edited", name:"Edited", points:edited, color:"#c63812"}
  ].filter(s=>shown(s.id));
  const left=74, top=26, width=canvas.clientWidth-left-24, height=canvas.clientHeight-86;
  range ??= [options.lo,options.hi];
  const [lo,hi]=range;
  let ceiling=0;
  for (const s of series) for (const [t,v] of s.points) {
    if (t>=lo && t<=hi) ceiling=Math.max(ceiling,v/unit);
  }
  // Headroom for the labels above the strongest peak.
  const [low,high]=limits ?? [0,1.12*Math.max(1,range[0]===options.lo && range[1]===options.hi ? 100 : 0,ceiling)];
  $("weak").setAttribute("aria-pressed",Boolean(weak()));
  const x = t => left+width*(t-lo)/(hi-lo), y = v => top+height*(high-v)/(high-low);
  status.textContent = reference.length+" → "+edited.length+" peaks";
  const marks=compare(result,unit,lo,hi);
  ctx.font = "15px system-ui";ctx.fillStyle="#354766";ctx.textAlign="right";
  for (const v of angleTicks(low,high,480)) {
    ctx.fillText(Number(v.toPrecision(6)),left-9,y(v)+5,45);
    ctx.strokeStyle="#dce2ef";ctx.beginPath();ctx.moveTo(left,y(v));ctx.lineTo(left+width,y(v));ctx.stroke();
  }
  ctx.textAlign="center";
  for (const t of angleTicks(lo,hi,width)) ctx.fillText(Number(t.toPrecision(10)),x(t),top+height+27);
  const base=top+height;
  for (const [t,id] of marks) {
    if (!shown(id)) continue;
    const px=x(t);
    ctx.fillStyle=id==="edited"?"#c63812":"#1758b6";
    ctx.beginPath();ctx.moveTo(px,base+2);ctx.lineTo(px-4,base+9);ctx.lineTo(px+4,base+9);
    ctx.closePath();ctx.fill();
  }
  ctx.fillStyle="#354766";
  ctx.font="600 16px system-ui";
  ctx.fillText("2θ (°)",left+width/2,canvas.clientHeight-8);
  ctx.save();ctx.translate(15,top+height/2);ctx.rotate(-Math.PI/2);ctx.fillText("Relative intensity",0,0);ctx.restore();
  ctx.save();
  ctx.beginPath();ctx.rect(left-1,top-7,width+2,height+8);ctx.clip();
  // Coincident peaks share their true angle. The wider blue stem and the
  // open circle remain visible around the thinner orange stem and diamond.
  for (const s of series) {
    const original=s.id==="original";
    ctx.strokeStyle=ctx.fillStyle=s.color;
    ctx.lineWidth=original?6:3;
    ctx.beginPath();
    for (const [angle,v] of s.points) {
      if(angle<lo || angle>hi) continue;
      ctx.moveTo(x(angle),y(0));ctx.lineTo(x(angle),y(v/unit));
    }
    ctx.stroke();
    ctx.lineWidth=2;
    ctx.fillStyle=original?"white":s.color;
    for (const [angle,v] of s.points) {
      const px=x(angle), py=y(v/unit);
      if(angle<lo || angle>hi || py>top+height-5 || py<top) continue;
      ctx.beginPath();
      if (original) ctx.arc(px,py,6,0,Math.PI*2);
      else {
        ctx.moveTo(px,py-4);ctx.lineTo(px+4,py);ctx.lineTo(px,py+4);ctx.lineTo(px-4,py);ctx.closePath();
      }
      ctx.fill();
      if (original) ctx.stroke();
    }
  }
  ctx.restore();
  if (shown("indices")) indexLabels(ctx,series,lo,hi,t=>x(t),v=>y(v/unit),left,width,top);
  gestures({
    left, top, width, height, x:range, y:[low,high], labels:["2θ (°)","I"],
    nearby:(t,tolerance)=>series.flatMap(s=>{
      const point=nearest(s.points,t);
      if(!point || Math.abs(point[0]-t)>tolerance || point[0]<lo || point[0]>hi) return [];
      return [{name:s.name,color:s.color,point:[point[0],point[1]/unit],text:point[2]}];
    })
  });
});
new ResizeObserver(paint).observe(canvas);
