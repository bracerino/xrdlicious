// The overlay stays separate from the data canvas so pointer motion never
// redraws the pattern, changes the layout, or appears in the exported PNG.
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const value = x => Number(x.toPrecision(7)).toString();

export function powderGestures(canvas, navigate, reset) {
  const panel = canvas.parentElement;
  const overlay = document.createElement("div");
  overlay.className = "powder-overlay";
  const box = document.createElement("div"), tip = document.createElement("div");
  box.className = "zoom-box";
  tip.className = "powder-tooltip";
  const vertical = document.createElement("div"), horizontal = document.createElement("div");
  vertical.className = "guide vertical";
  horizontal.className = "guide horizontal";
  overlay.append(vertical, horizontal, tip, box);
  panel.append(overlay);
  let axes, drag;
  const clear = () => {
    tip.hidden = vertical.hidden = horizontal.hidden = box.hidden = true;
  };
  clear();
  function position(e) {
    const {left, top, width, height} = axes;
    return [
      clamp((e.offsetX-left)/width, 0, 1),
      clamp((e.offsetY-top)/height, 0, 1)
    ];
  }
  function hover(e) {
    const {left, top, width, height, x, y, labels, nearby} = axes;
    const px = e.offsetX, py = e.offsetY;
    if (px<left || px>left+width || py<top || py>top+height) return clear();
    const [u,v] = position(e);
    const a = x[0]+u*(x[1]-x[0]), b = y[1]-v*(y[1]-y[0]);
    vertical.hidden = horizontal.hidden = tip.hidden = false;
    Object.assign(vertical.style, {left:px+"px", top:top+"px", height:height+"px"});
    Object.assign(horizontal.style,{left:left+"px", top:py+"px", width:width+"px"});
    const header = document.createElement("strong");
    header.textContent = labels[0]+" "+value(a)+" · "+labels[1]+" "+value(b);
    tip.replaceChildren(header);
    for (const {name, color, point, text} of nearby(a, (x[1]-x[0])*15/width)) {
      const row = document.createElement("div");
      row.style.borderColor = color;
      row.textContent = name+"  ·  "+value(point[0])+" / "+value(point[1])+(text?"  "+text:"");
      tip.append(row);
    }
    const tx = px+tip.offsetWidth+20<canvas.clientWidth ? px+14 : px-tip.offsetWidth-14;
    tip.style.left = Math.max(0,tx)+"px";
    tip.style.top = Math.max(0, Math.min(py+12,canvas.clientHeight-tip.offsetHeight))+"px";
  }
  canvas.addEventListener("pointerdown", e => {
    if (!axes || drag || e.button!==0) return;
    const [u,v] = position(e);
    clear();
    drag = {u,v,id:e.pointerId,pan:e.shiftKey};
    canvas.setPointerCapture(e.pointerId);
    canvas.style.cursor = drag.pan ? "grabbing" : "crosshair";
  });
  canvas.addEventListener("pointermove", e => {
    if (!axes) return;
    if (!drag) return hover(e);
    if (drag.id!==e.pointerId) return;
    const [u,v] = position(e);
    if (drag.pan) {
      navigate(1,0,drag.u-u,undefined, v-drag.v);
      drag.u=u;
      drag.v=v;
      return;
    }
    const {left, top, width, height} = axes;
    const horizontalOnly = Math.abs(v-drag.v)*height<6;
    box.hidden = false;
    Object.assign(box.style,{
      left:left+width*Math.min(u,drag.u)+"px",width:width*Math.abs(u-drag.u)+"px",
      top:top+(horizontalOnly ? 0 : height*Math.min(v,drag.v))+"px",
      height:(horizontalOnly ? height : height*Math.abs(v-drag.v))+"px"
    });
  });
  function cancel() {
    drag=null;
    canvas.style.cursor="";
    clear();
  }
  canvas.addEventListener("pointerup", e => {
    if (!axes || drag?.id!==e.pointerId) return;
    const [u,v] = position(e), from=drag;
    cancel();
    if (from.pan) return;
    const {width,height,y} = axes;
    const dx=Math.abs(u-from.u);
    if (dx*width<6) return hover(e);
    const limits = Math.abs(v-from.v)*height<6 ? null :
      [Math.max(v,from.v),Math.min(v,from.v)].map(t=>y[1]-t*(y[1]-y[0]));
    navigate(dx,0,Math.min(u,from.u),limits,0);
  });
  canvas.addEventListener("pointercancel",cancel);
  canvas.addEventListener("lostpointercapture",()=>{if(drag) cancel();});
  canvas.addEventListener("pointerleave",()=>{if(!drag) clear();});
  canvas.addEventListener("dblclick",()=>{if(axes){cancel();reset();}});
  canvas.addEventListener("wheel",e=>{
    if (!axes) return;
    e.preventDefault();
    clear();
    navigate(Math.exp(clamp(e.deltaY*.0015,-1,1)), position(e)[0],0);
  },{passive:false});
  return next=>{
    if (!next || !drag) cancel();
    axes=next;
  };
}

export function intensityRange(limits, next, shift) {
  if (next!==undefined) return next;
  if (!limits || !shift) return limits;
  return limits.map(v=>v+shift*(limits[1]-limits[0]));
}

export function angleTicks(lo,hi,width) {
  const target=(hi-lo)/Math.max(2,Math.floor(width/85));
  const order=10**Math.floor(Math.log10(target));
  const step=order*([1,2,2.5,5,10].find(v=>v*order>=target) || 10);
  const ticks=[];
  for(let i=Math.ceil(lo/step);i<=Math.floor(hi/step) && i+1>i;i++) ticks.push(i*step);
  return ticks;
}
