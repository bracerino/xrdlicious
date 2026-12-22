import { powderGestures, intensityRange, angleTicks } from "./powder-gestures.js";
import { $, run, context, swatch, frame } from "./common.js";
const canvas = $("chart");
let powder = false, limits;
let left = 78;
const rawHelp = $("chartHelp").textContent;
const gestures = powderGestures(canvas, (scale, center, delta, next, dy) => {
  anchor = center;
  factor *= scale;
  shift += delta;
  limits = intensityRange(limits,next,dy);
  draw();
}, reset);
let lines = [], range, ticks, pointer, anchor = .5, factor = 1, shift = 0;
const width = () => Math.max(10,canvas.clientWidth-left-24);
function label(n) { return Number(n.toPrecision(6)).toString(); }

export function plot(series, x = "2θ (°)", y = "Intensity", bounds, isPowder = false) {
  powder = isPowder;
  left=powder?86:78;
  $("graph").classList.toggle("powder",powder);
  $("chartHelp").textContent = powder ?
    "Drag to zoom · Shift-drag to pan · Double-click to reset · Click a series to hide it" : rawHelp;
  gestures(null);
  pointer=undefined;
  lines = [];
  $("traces").replaceChildren();
  $("readout").textContent = "";
  context(canvas);
  if (!series.length) return;
  for (const s of series) {
    if (s.points.length>1 && s.points[0][0]>s.points.at(-1)[0]) {
      s.points.reverse();
      s.text?.reverse();
    }
  }
  run("plot",{bounds,lines:series.map(s=>s.points)});
  lines = series;
  ticks = [x,y];
  for (const line of lines) {
    const button = document.createElement("button");
    swatch(button,line.color,line.name);
    button.onclick = () => {
      line.hidden = !line.hidden;
      button.style.opacity = line.hidden ? .45 : 1;
      draw();
    };
    $("traces").append(button);
  }
  reset();
}
function render() {
  if (!lines.length || !canvas.clientWidth) return;
  const w = width(), h = canvas.clientHeight-85;
  const ctx = context(canvas);
  ctx.fillStyle = "#fff"; ctx.fillRect(0,0,canvas.clientWidth,canvas.clientHeight);
  const view = run("view", {width:w, factor, anchor, shift});
  factor = 1; shift = 0;
  range = view.range;
  const [lo,hi] = range;
  let min = Infinity, max = -Infinity;
  lines.forEach((s,i) => {
    if (s.hidden) return;
    if (s.sticks) min = Math.min(min,0);
    for (const j of view.indices[i]) {
      const [x,y] = s.points[j];
      if (s.sticks && (x<lo || x>hi)) continue;
      min = Math.min(min,y); max = Math.max(max,y);
    }
  });
  if (!Number.isFinite(max)) {min=0; max=1;}
  if (max===min) max+=1;
  max += (max-min)*.05;
  if (limits) [min,max] = limits;
  if (powder) gestures({
    left, top:22, width:w, height:h, x:range, y:[min,max], labels:ticks,
    nearby: (x, tolerance) => run("nearest",{x}).flatMap((j,i)=>{
      const s=lines[i];
      if (s.hidden || j===null) return [];
      const point=s.points[j];
      if (point[0]<lo || point[0]>hi || (s.sticks && Math.abs(point[0]-x)>tolerance)) return [];
      return [{name:s.name,color:s.color,point,text:s.text?.[j]}];
    })
  });
  const X = x => left+w*(x-lo)/(hi-lo), Y = y => 22+h*(max-y)/(max-min);
  ctx.font = powder ? "15px system-ui" : "12px system-ui"; ctx.fillStyle="#405272"; ctx.strokeStyle="#dee5f0";
  ctx.textAlign = "right";
  for (const y of angleTicks(min,max,425)) {
    if (powder) ctx.fillText(label(y),left-10,Y(y)+4,left-32);
    else ctx.fillText(label(y),left-10,Y(y)+4);
    ctx.beginPath(); ctx.moveTo(left,Y(y)); ctx.lineTo(left+w,Y(y)); ctx.stroke();
  }
  ctx.textAlign = "center";
  for (const x of angleTicks(lo,hi,w)) {
    ctx.fillText(Number(x.toPrecision(10)),X(x),h+44);
  }
  ctx.font = powder ? "600 17px system-ui" : "600 14px system-ui";
  ctx.fillText(ticks[0],left+w/2,h+70);
  ctx.save();ctx.translate(14,22+h/2);ctx.rotate(-Math.PI/2);ctx.fillText(ticks[1],0,0);ctx.restore();
  ctx.save();ctx.beginPath();ctx.rect(left,20,w,h+4);ctx.clip();
  lines.forEach((s,i)=>{
    if (s.hidden) return;
    ctx.strokeStyle=ctx.fillStyle=s.color;
    ctx.lineWidth=s.width||1.7;
    ctx.globalAlpha=s.opacity??1;
    ctx.setLineDash(s.dash==="dot"?[2,3]:s.dash==="dash"?[6,4]:[]);
    ctx.beginPath();
    for (const j of view.indices[i]) {
      const [x,y]=s.points[j];
      if (s.sticks) ctx.moveTo(X(x),Y(0));
      if (s.mode!=="markers") ctx.lineTo(X(x),Y(y));
      if (s.mode?.includes("markers")) ctx.fillRect(X(x)-2,Y(y)-2,4,4);
    }
    ctx.stroke();
  });
  ctx.restore();
}
const draw=frame(render);
function reset(){limits=null;factor=0;shift=0;draw();}
$("fit").onclick=canvas.ondblclick=reset;
$("png").onclick=()=>{
  const a=document.createElement("a");
  a.download="pattern.png";a.href=canvas.toDataURL();a.click();
};
canvas.onwheel=e=>{
  if (powder) return;
  e.preventDefault();
  anchor=Math.max(0,Math.min(1,(e.offsetX-left)/width()));
  factor*=Math.exp(Math.max(-1,Math.min(1,e.deltaY*.0015)));
  draw();
};
canvas.onpointerdown=e=>{if(powder)return;canvas.setPointerCapture(e.pointerId);pointer=e.clientX;};
canvas.onlostpointercapture=()=>{pointer=undefined;};
canvas.onpointermove=e=>{
  if (powder || !lines.length || !range) return;
  if (pointer!==undefined) {
    shift+=(pointer-e.clientX)/width();pointer=e.clientX;draw();return;
  }
  const x=range[0]+(e.offsetX-left)/width()*(range[1]-range[0]);
  const nearest=run("nearest",{x});
  const readout=nearest.flatMap((j,i)=>{
    const s=lines[i];
    if (s.hidden || j===null) return [];
    const [px,py]=s.points[j];
    if (s.sticks && Math.abs(px-x)>(range[1]-range[0])*.025) return [];
    return [s.name+"  "+label(px)+" · "+label(py)+" "+(s.text?.[j]||"")];
  });
  $("readout").textContent=readout.join("   |   ");
};
new ResizeObserver(draw).observe(canvas);
