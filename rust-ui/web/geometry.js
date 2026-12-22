import { $ } from "./common.js";

const enabled = id => $(id).getAttribute("aria-pressed")==="true";
let sites=[], elements=[], shown=[], redraw=()=>{}, colorOf=()=>"#8193b5";
// Every set stays listed until it is removed. The form edits the active one.
// atoms is null for all matching atoms, or a list of "site:copy" keys.
let sets=[], active=0;
const names=i=>sites[i].species.map(([el])=>el);
const siteName=i=>(i+1)+" · "+names(i).join("/");
// Pauling electronegativity, highest first. As in the classic viewer, the
// first element of a structure forms the vertices and the second the centre.
const order="F O Cl N Br I S Se C Au W Pb Rh Pt Ru Pd Os Ir H At P As Mo Te Sb B Bi Ge Po Hg Sn Ag Ni Cu Re Tc Si Co Fe Ga In Cd Cr Zn V Tl Al Nb Be Mn Ti Ta U Sc Np Zr Mg Pu Hf Th Lu Tm Er Ho Dy Y Gd Tb Yb Eu Sm Nd Pm Pr Ce Ac La Ca Sr Li Na Ra Ba K Rb Cs Fr".split(" ");
const rank=el=>(order.indexOf(el)+1000)%1000;

export function openTab(id) {
  for (const tab of document.querySelectorAll("#tabs button")) {
    const active=tab.dataset.panel===id;
    tab.setAttribute("aria-selected",active);
    tab.tabIndex=active?0:-1;
    $(tab.dataset.panel).hidden=!active;
  }
}
export const picking = () => !$("polyPanel").hidden;

// Same order as the copies made by the Rust scene.
function copies(f) {
  const edge=f.map(v=>$("images").checked && (Math.abs(v)<1e-6 || Math.abs(v-1)<1e-6));
  const all=[];
  for (let n=0;n<8;n++) {
    if (f.some((_,j)=>(n>>j&1) && !edge[j])) continue;
    all.push(f.map((v,j)=>n>>j&1 ? v+(v<.5?1:-1) : v));
  }
  return all;
}
function newSet(center) {
  const known=[...elements].sort((a,b)=>rank(a)-rank(b));
  const ligand=known.length>1 ? known[0] : "";
  center ??= known.find(el=>el!==ligand && !sets.some(s=>s.center===el)) ?? known.find(el=>el!==ligand) ?? known[0] ?? "";
  return {center,ligand:center===ligand && known.length>1 ? known[1] : ligand,atoms:null,fixed:false,
    cutoff:3.6,window:1.45,opacity:.25,visible:true};
}
export function geometrySites(next, reset) {
  const identity=s=>JSON.stringify([s.f,s.species]);
  if (reset) sets=[];
  else if (sites.length!==next.length) {
    // Adding or deleting atoms can renumber the sites chosen as centres.
    const place=new Map(next.map((s,i)=>[identity(s),i]));
    for (const set of sets) set.atoms &&= set.atoms.flatMap(key=>{
      const [i,n]=key.split(":"), to=place.get(identity(sites[i]));
      return to===undefined ? [] : [to+":"+n];
    });
  }
  sites=next;
  elements=[...new Set(sites.flatMap(s=>s.species.map(([el])=>el)))].sort();
  for (const id of ["bondA","bondB"]) {
    const field=$(id), previous=field.value;
    field.replaceChildren(new Option("Any",""),...elements.map(el=>new Option(el,el)));
    if (!reset && elements.includes(previous)) field.value=previous;
  }
  if (reset) {
    sets=[newSet()];
    active=0;
  }
  fillForm();
}

const title=set=>(set.center||"Any")+"–"+(set.ligand||"any");
const scope=set=>set.atoms===null ? "all atoms" : set.atoms.length+(set.atoms.length===1?" atom":" atoms");
function listSets() {
  $("setList").replaceChildren(...sets.map((set,i)=>{
    const row=document.createElement("div"), eye=document.createElement("input");
    const load=document.createElement("button"), remove=document.createElement("button");
    row.className="set";
    row.role="listitem";
    row.classList.toggle("current",i===active);
    eye.type="checkbox";
    eye.checked=set.visible;
    eye.title="Show or hide "+title(set);
    eye.setAttribute("aria-label",eye.title);
    eye.onchange=()=>{set.visible=eye.checked;redraw(true);};
    const dot=document.createElement("i"), note=document.createElement("span");
    dot.style.background=set.center ? colorOf(set.center) : "#8193b5";
    note.textContent=scope(set);
    load.append(dot,title(set),note);
    load.title="Edit these polyhedra";
    load.setAttribute("aria-current",i===active);
    load.onclick=()=>{active=i;fillForm();};
    remove.textContent="×";
    remove.title="Remove "+title(set);
    remove.onclick=()=>{
      sets.splice(i,1);
      if (active>i || active===sets.length) active=Math.max(0,active-1);
      fillForm();
      redraw();
    };
    row.append(eye,load,remove);
    return row;
  }));
}
function fillForm() {
  listSets();
  const set=sets[active];
  $("setForm").hidden=!set;
  if (!set) return;
  // Keep an element that an edit has just removed from the structure.
  const options=[...new Set([...elements,set.center,set.ligand])].filter(Boolean).sort();
  for (const id of ["center","ligand"]) {
    $(id).replaceChildren(new Option("Any",""),...options.map(el=>new Option(el,el)));
    $(id).value=set[id];
  }
  $("setTitle").textContent="Settings of "+title(set);
  $("shellMethod").value=set.fixed?"fixed":"nearest";
  $("octCutoff").value=set.cutoff;
  $("shellWindow").value=set.window;
  $("octOpacity").value=set.opacity;
  $("windowLabel").hidden=set.fixed;
  $("shellHint").textContent=set.fixed ? "Uses every neighbour within the cutoff." :
    "Uses the neighbours up to the largest gap inside window × shortest distance.";
  refreshNumbers();
  listAtoms();
}
function listAtoms() {
  const set=sets[active], chosen=set.atoms!==null;
  $("scopeAll").textContent="All "+(set.center ? set.center+" " : "")+"atoms";
  $("scopeAll").setAttribute("aria-pressed",!chosen);
  $("scopeChosen").setAttribute("aria-pressed",chosen);
  $("chooser").hidden=!chosen;
  if (!chosen) return;
  const rows=document.createDocumentFragment();
  let count=0;
  sites.forEach(({f},i)=>{
    if (set.center && !names(i).includes(set.center)) return;
    copies(f).forEach((p,n)=>{
      if (++count>300) return;
      const label=document.createElement("label"), box=document.createElement("input");
      box.type="checkbox";
      box.value=i+":"+n;
      box.checked=set.atoms.includes(box.value);
      label.append(box," "+siteName(i)+" ("+p.map(v=>Number(v.toFixed(3))).join(", ")+")");
      rows.append(label);
    });
  });
  if (count>300) rows.append("Showing the first 300 atoms. Click others in the structure.");
  $("centerList").replaceChildren(rows);
}
const ranges=[["tolerance","scaleValue"],["bondRadius","radiusValue"],
  ["shellWindow","windowValue"],["octCutoff","cutoffValue"],["octOpacity","opacityValue"]];
function refreshNumbers() {
  for (const [id,label] of ranges) $(label).textContent=$(id).valueAsNumber.toFixed(2);
}
function toggleAtom(set,key,on=!set.atoms?.includes(key)) {
  set.atoms=(set.atoms||[]).filter(k=>k!==key);
  if (on) set.atoms.push(key);
}
// With "Only chosen atoms", click a drawn atom to add or remove its
// polyhedron. Atoms of another element go to their own set.
export function pickCenter(site,copy) {
  const fits=set=>!set.center || names(site).includes(set.center);
  if (!sets[active]?.atoms) return;
  if (!fits(sets[active])) {
    const other=sets.findIndex(s=>s.atoms && fits(s));
    if (other<0) sets.push({...newSet(names(site)[0]),atoms:[]});
    active=other<0 ? sets.length-1 : other;
  }
  toggleAtom(sets[active],site+":"+copy);
  sets[active].visible=true;
  show("octahedra",true);
  fillForm();
  redraw(true);
}

function show(id,on) {
  $(id).setAttribute("aria-pressed",on);
  $(id==="bonds"?"bondsOn":"polyOn").checked=on;
  document.querySelector("#tabs [data-panel="+(id==="bonds"?"bondPanel":"polyPanel")+"]").classList.toggle("on",on);
}
// draw(true) also zooms out if atoms beyond the cell need room.
export function setupGeometry(draw,color) {
  redraw=draw;
  colorOf=color;
  const tabs=[...document.querySelectorAll("#tabs button")];
  tabs.forEach((tab,i)=>{
    tab.onclick=()=>openTab(tab.dataset.panel);
    tab.onkeydown=e=>{
      const step={ArrowRight:1,ArrowLeft:-1,ArrowDown:3,ArrowUp:-3}[e.key];
      if (!step) return;
      e.preventDefault();
      const next=tabs[(i+step+tabs.length)%tabs.length];
      openTab(next.dataset.panel);
      next.focus();
    };
  });
  openTab("atomPanel");
  for (const [id,box,panel] of [["octahedra","polyOn","polyPanel"],["bonds","bondsOn","bondPanel"]]) {
    $(id).onclick=()=>{
      show(id,!enabled(id));
      if (enabled(id)) openTab(panel);
      draw(true);
    };
    $(box).onchange=()=>{show(id,$(box).checked);draw(true);};
  }
  // Changing a setting implies that the result should be visible.
  $("bondPanel").oninput=e=>{
    if (e.target.id==="bondsOn") return;
    show("bonds",true);
    refreshNumbers();
    draw(e.target.id==="extend");
  };
  $("setForm").oninput=e=>{
    const set=sets[active], id=e.target.id;
    if (e.target.closest("#centerList")) toggleAtom(set,e.target.value,e.target.checked);
    else {
      if (id==="center" && set.atoms) set.atoms=[];
      Object.assign(set,{center:$("center").value,ligand:$("ligand").value,fixed:$("shellMethod").value==="fixed",
        cutoff:$("octCutoff").valueAsNumber,window:$("shellWindow").valueAsNumber,opacity:$("octOpacity").valueAsNumber});
    }
    set.visible=true;
    show("octahedra",true);
    // Do not replace the control that is being dragged.
    if (e.target.type==="range") refreshNumbers();
    else if (e.target.closest("#centerList")) listSets();
    else fillForm();
    draw(e.target.type!=="range");
  };
  $("scopeAll").onclick=()=>{sets[active].atoms=null;show("octahedra",true);fillForm();draw(true);};
  $("scopeChosen").onclick=()=>{sets[active].atoms??=[];show("octahedra",true);fillForm();draw(true);};
  $("addSet").onclick=()=>{
    sets.push(newSet());
    active=sets.length-1;
    show("octahedra",true);
    fillForm();
    draw(true);
  };
  $("complete").onchange=()=>draw(true);
  $("images").addEventListener("change",()=>{if (sets[active]) listAtoms();});
  refreshNumbers();
}

export function geometryOptions() {
  shown=enabled("octahedra") ? sets.filter(s=>s.visible && (s.atoms===null || s.atoms.length)) : [];
  return {
    tolerance:enabled("bonds") ? $("tolerance").valueAsNumber : null,
    bond_pair:[$("bondA").value,$("bondB").value],
    extend:$("extend").checked,all_contacts:$("allContacts").checked,
    complete:$("complete").checked,
    polyhedra:shown.map(s=>({...s,atoms:(s.atoms||[]).map(key=>key.split(":").map(Number))}))
  };
}

function report({bonds,polyhedra,limited,shapes,coordination}) {
  const info=[];
  if (enabled("bonds")) info.push(bonds.length+(bonds.length===1?" bond":" bonds"));
  if (enabled("octahedra")) info.push(polyhedra+(polyhedra===1?" polyhedron":" polyhedra"));
  $("geometryInfo").hidden=!info.length;
  $("geometryInfo").textContent=limited?"Too many neighbours to display. Reduce the cutoff.":info.join(" · ");
  const box=$("shapes");
  box.replaceChildren();
  if (!enabled("octahedra")) return;
  if (shapes.length) {
    const table=document.createElement("table");
    const row=(cells,tag)=>{
      const line=table.insertRow();
      for (const text of cells) {
        const cell=document.createElement(tag);
        cell.textContent=text;
        line.append(cell);
      }
    };
    row(["Centre","Shape","Mean (Å)","σ² (°²)"],"th");
    table.title="Mean distance to the neighbours. For octahedra also the variance of the twelve cis angles from 90°";
    for (const {site,vertices,kind,mean,variance} of shapes.slice(0,8)) {
      row([siteName(site),kind==="Polyhedron"?vertices+" vertices":kind,mean.toFixed(4),variance===null?"—":variance.toFixed(2)],"td");
    }
    if (shapes.length>8) row(["+"+(shapes.length-8)+" more","","",""],"td");
    box.append(table);
  } else if (coordination.length) {
    const chips=document.createElement("div");
    chips.className="chips";
    for (const [i,n] of coordination.slice(0,5)) {
      const chip=document.createElement("span");
      chip.className="chip";
      chip.textContent=siteName(i)+": "+n;
      chips.append(chip);
    }
    box.append("No polyhedron found. Neighbours within the cutoff:",chips);
  }
}

// Return depth-tagged drawing steps. The editor sorts them together with
// the atoms, so a bond in front of an atom also appears in front of it.
export function overlays(ctx,geometry,scale,radius,color) {
  report(geometry);
  const {bonds,faces,bond_sites,face_sites}=geometry;
  const steps=[];
  faces.forEach((face,i)=>{
    const [site,set]=face_sites[i], fill=color(site), opacity=shown[set].opacity;
    // Light from the upper left, using the normal in screen units.
    const [a,b,c]=face;
    const u=[b[0]-a[0],b[1]-a[1],(b[2]-a[2])*scale], v=[c[0]-a[0],c[1]-a[1],(c[2]-a[2])*scale];
    const n=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];
    const light=(-.45*n[0]-.6*n[1]+.66*n[2])*Math.sign(n[2]||1)/(Math.hypot(...n)||1);
    const path=()=>{
      ctx.beginPath();
      face.forEach(([x,y],k)=>k?ctx.lineTo(x,y):ctx.moveTo(x,y));
      ctx.closePath();
    };
    steps.push([face.reduce((sum,p)=>sum+p[2],0)/face.length,()=>{
      path();
      ctx.globalAlpha=opacity;ctx.fillStyle=fill;ctx.fill();
      ctx.globalAlpha=opacity*.55*Math.abs(light);ctx.fillStyle=light>0?"#fff":"#0b1c3d";ctx.fill();
      ctx.globalAlpha=1;
    }]);
    // Edges go below the atoms at their ends.
    steps.push([Math.min(...face.map(p=>p[2]))-1e-3,()=>{
      path();
      ctx.globalAlpha=.6;ctx.strokeStyle=fill;ctx.lineWidth=1.6;ctx.lineJoin="round";ctx.stroke();
      ctx.globalAlpha=1;
    }]);
  });
  const diameter=Math.max(1,2*scale*$("bondRadius").valueAsNumber);
  // Each half takes the colour of its atom and starts at the sphere surface.
  function half(p,q,site) {
    const dx=q[0]-p[0],dy=q[1]-p[1],dz=q[2]-p[2];
    const start=.94*radius(site)/(Math.hypot(dx,dy,dz*scale)||1);
    if (start>=.5) return;
    const fill=color(site);
    steps.push([p[2]+dz*(start+.5)/2,()=>{
      ctx.beginPath();
      ctx.moveTo(p[0]+dx*start,p[1]+dy*start);ctx.lineTo(p[0]+dx*.5,p[1]+dy*.5);
      ctx.lineCap="butt";
      ctx.strokeStyle="#33415f";ctx.lineWidth=diameter;ctx.stroke();
      ctx.strokeStyle=fill;ctx.lineWidth=diameter*.72;ctx.stroke();
    }]);
  }
  bonds.forEach(([a,b],i)=>{
    const [s,t]=bond_sites[i];
    half(a,b,s);
    half(b,a,t);
  });
  return steps;
}

export function bondLabels(ctx,{bonds},scale) {
  if (!$("lengths").checked) return;
  ctx.save();
  ctx.font="600 12px system-ui";
  ctx.textAlign="center";
  ctx.textBaseline="middle";
  ctx.lineJoin="round";
  ctx.lineWidth=4;
  ctx.strokeStyle="#ffffffeb";
  ctx.fillStyle="#14284c";
  const occupied=new Set();
  for (const [[x,y,z],[u,v,w]] of bonds) {
    const cx=(x+u)/2,cy=(y+v)/2;
    const slot=Math.round(cx/40)+","+Math.round(cy/16);
    if (occupied.has(slot)) continue;
    occupied.add(slot);
    // Projection scales the screen axes. Depth is still in angstroms.
    const length=Math.hypot((x-u)/scale,(y-v)/scale,z-w).toFixed(3);
    ctx.strokeText(length,cx,cy);
    ctx.fillText(length,cx,cy);
  }
  ctx.restore();
}
