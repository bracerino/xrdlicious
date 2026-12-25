import { configure } from "./live.js";
import { $, init, embedded, run, message, save } from "./common.js";
import { loadEditor, applied } from "./editor.js";
import { plot } from "./plot.js";
import { sourceMenu } from "./sources.js";

window.addEventListener("error", e => message(e.message));
window.addEventListener("unhandledrejection", e => message(e.reason.message));
const structures = [], patterns = [];
let current, tab, peaks;
sourceMenu("lambdaSource","type","lambda",() => $("calculate").click());
function show(name) {
  $("editor").hidden = name !== "structure";
  $("graph").hidden = name === "structure";
  $("settings").hidden = name !== "diffraction";
  for (const button of document.querySelectorAll("nav button")) button.classList.toggle("active", button.id===name);
  tab = name;
}
function list(container, files, select) {
  $(container).replaceChildren();
  files.forEach((file,i)=>{
    const row = document.createElement("div");
    row.className = "file";
    const name = document.createElement(select?"button":"span");
    name.textContent = file.name;
    if (select) {
      name.classList.toggle("active",file===current);
      name.onclick = () => select(file);
    }
    const remove = document.createElement("button");
    remove.textContent = "×";
    remove.title = "Remove "+file.name;
    remove.onclick = () => {
      files.splice(i,1);
      if (current===file) select(files[0]);
      else refresh();
    };
    row.append(name,remove);
    $(container).append(row);
  });
}
function refresh() {
  message();
  list("files",structures,choose);
  list("patterns",patterns);
  $("title").textContent = tab==="data" ? "Experimental data" : current ? current.name+" · "+current.model.sites.length+" sites" : "Crystal workspace";
  if (tab==="data") {
    $("note").textContent = "Raw two-column data";
    plot(patterns,"X","Y");
    if (!patterns.length) message("Import a two-column XY or CSV file.");
  } else if (!current) {
    $("editor").hidden = $("graph").hidden = true;
    message("Import a CIF or load the example.");
  } else if (tab==="diffraction") calculate();
}
function choose(file) {
  if (current) current.locked=$("lock").checked;
  current=file;
  show("structure");
  if (file) loadEditor(file.model, (model,system) => {file.model=model; file.system=system; refresh();},file.system,file.locked,file.original);
  refresh();
}
function calculate() {
  message();
  plot([]);
  peaks=null;
  $("savePeaks").disabled=true;
  const neutron=$("type").value==="ND";
  const wavelength=$("lambda").valueAsNumber,lo=$("lo").valueAsNumber,hi=$("hi").valueAsNumber;
  peaks=run("powder",{neutron,wavelength,lo,hi});
  const measured=patterns.map(line=>{
    let max=0;
    const points=line.points.filter(([x,y])=>{
      if(x<lo || x>hi) return false;
      max=Math.max(max,y);return true;
    });
    return {...line,points:points.map(([x,y])=>[x,100*y/(max||1)])};
  });
  plot([{name:current.name+" · "+$("type").value+" "+wavelength+" Å",points:peaks,sticks:true,color:"#ad3047",width:2},...measured],"2θ (°)","Relative intensity",[lo,hi],true);
  $("savePeaks").disabled=false;
  $("note").textContent=peaks.length+" peaks · Single wavelength, exact input cell. Measured data assumed in 2θ degrees. Each series normalized separately.";
}
function addCif(name,text) {
  const {model,system}=run("import",{text});
  const file={name,model,system,original:model};
  structures.push(file);choose(file);
}
function addXY(name,text) {
  const points=[];
  for(const row of text.trim().split(/\r?\n/)){
    const line=row.trim();
    if (!line || /^[#!%]/.test(line)) continue;
    const p=line.split(/[\s,;]+/).map(Number);
    if (p.length!==2 || !p.every(Number.isFinite)) {
      if (!points.length && /[a-z]/i.test(line)) continue;
      throw Error(name+" needs two numeric columns.");
    }
    points.push(p);
  }
  if (!points.length) throw Error("No numeric pairs in "+name);
  if (points[0][0]>points.at(-1)[0]) points.reverse();
  if (points.some(([x],i)=>i && x<points[i-1][0])) throw Error(name+" needs monotonic x values.");
  patterns.push({name,points,color:["#285ab3","#17866d","#8656b9","#db8719"][patterns.length%4]});
}
async function example(){
  const [cif,xy]=await Promise.all(["SrTiO3.cif","SrTiO3_experiment.xy"].map(async name=>{
    const response=await fetch("./examples/"+name);
    if (!response.ok) throw Error("Example unavailable. Import a local CIF.");
    return response.text();
  }));
  addXY("SrTiO3_experiment.xy",xy);
  addCif("SrTiO3.cif",cif);
}
function standalone(){
  $("sidebar").onclick=()=>{const side=document.querySelector("aside");side.hidden=!side.hidden;};
  for (const button of document.querySelectorAll("nav button")) button.onclick=()=>{show(button.id);refresh();};
  $("calculate").onclick=calculate;
  $("savePeaks").onclick=()=>save("peaks.xy",peaks.map(row=>row.join(" ")).join("\n"));
  $("example").onclick=example;
  for (const id of ["xy","cif"]) $(id).onchange=async e=>{
    const files=[...e.target.files];
    e.target.value="";
    const errors=[];
    for(const file of files) {
      try { (id==="xy"?addXY:addCif)(file.name,await file.text()); }
      catch(err) {errors.push(file.name+" · "+err.message);}
    }
    if (id==="xy"){show("data");refresh();}
    if (errors.length) message(errors.join(" · "));
  };
  return example();
}

// Streamlit's iframe component protocol. Keep local gestures local and
// send a model back only when the user explicitly applies an edit.
function connect(){
  document.body.classList.add("embedded");
  let revision, model, lastSettings, sent, suggested;
  const send=(type,data)=>parent.postMessage({isStreamlitMessage:true,type:"streamlit:"+type,...data},location.origin);
  const resize=()=>send("setFrameHeight",{height:document.querySelector("main").offsetHeight+4});
  new ResizeObserver(resize).observe(document.querySelector("main"));
  window.addEventListener("message",e=>{
    if (e.source!==parent || e.origin!==location.origin || e.data.type!=="streamlit:render") return;
    const args=e.data.args;
    if (args.settings && lastSettings!==JSON.stringify(args.settings)) {
      lastSettings=JSON.stringify(args.settings);
      configure(args.settings);
    }
    if (args.name && args.name!==suggested) $("newName").value=suggested=args.name;
    if (sent && args.added===sent.event) { applied(sent.model); sent=null; }
    if (args.revision===revision) return;
    revision=args.revision;
    message();
    if (args.model) {
      show("structure");
      model=args.model;
      loadEditor(model, updated=>{ model=updated; },args.system,args.locked);
    } else {
      show("data");plot(args.series,args.x,args.y,args.bounds,args.powder);
    }
    resize();
  });
  $("apply").onclick=()=>{
    sent={model,event:crypto.getRandomValues(new Uint32Array(4)).join("-")};
    send("setComponentValue",{value:{...sent,revision,name:$("newName").value},dataType:"json"});
  };
  $("newName").onkeydown=e=>{ if (e.key==="Enter" && !$("apply").disabled) $("apply").click(); };
  send("componentReady",{apiVersion:1});
}
await init();
message();
if (embedded) connect(); else await standalone();
