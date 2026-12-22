// End-to-end WASM call timings (JSON included, worker messaging and painting excluded).
const fs = require("node:fs");
const path = require("node:path");
const wasm = fs.readFileSync(path.join(__dirname,"../web/xrd_ui.wasm"));
const w = new WebAssembly.Instance(new WebAssembly.Module(wasm)).exports;
function request(op, args) {
  const b = Buffer.from(JSON.stringify({op,...args}));
  const start = w.input(b.length);
  new Uint8Array(w.memory.buffer,start,b.length).set(b);
  const out = w.run();
  const result = JSON.parse(Buffer.from(w.memory.buffer,out,w.length()));
  if (result.Err) throw Error(result.Err);
  return result.Ok;
}
function median(callback,n) {
  const samples = [];
  for (let i=0;i<n+3;i++) {
    const start = performance.now();
    callback(i);
    if (i>=3) samples.push(performance.now()-start);
  }
  return samples.sort((a,b)=>a-b)[Math.floor(n/2)].toFixed(2);
}
const text = fs.readFileSync(path.join(__dirname,"../../examples/SrTiO3.cif"),"utf8");
const {model} = request("import",{text});
const input = model.sites;
model.sites = [];
for (let i=0;i<64;i++) {
  const offset = [i%4, (i>>2)%4, i>>4];
  for (const site of input) {
    model.sites.push({...site,f:site.f.map((v,j)=>(v+offset[j])/4)});
  }
}
model.cell = model.cell.map((v,i)=>i<3 ? 4*v : v);
const beam={wavelength:1.7889,lo:20,hi:125,neutron:false};
const full = median(i=>{
  request("load",{model});
  request("powder",beam);
  model.sites[1].f[0]=0.1+i*0.0001;
},11);
request("preview",{model,...beam});
const incremental = median(i=>{
  model.sites[1].f[0]=0.1+i*0.0001;
  request("preview",{model,...beam});
},51);
console.log("320-site SrTiO3, 20–125°, median ms, full load and normalized pattern",full,
            "single-site preview",incremental);
const line = Array.from({length:1000000},(_,i)=>[i,i===500003 ? 100 : Math.sin(i*0.01)]);
request("plot",{lines:[line]});
const view=()=>request("view",{width:1000,anchor:.5,factor:1,shift:0});
console.log("1M points to",view().indices[0].length,"display vertices at 1000 px, median ms",median(view,31));
