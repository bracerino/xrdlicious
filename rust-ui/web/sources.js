import { $ } from "./common.js";

// Single wavelengths in Å, equal to the presets of the full calculator
// (PRESET_WAVELENGTHS in more_funct/xrd_nd_section.py, there in nm).
// The averages stand for unresolved Kα1 + Kα2.
const sources = {
  XRD:{
    "Kα1":[["Cobalt Kα1",1.7889],["Copper Kα1",1.5406],["Molybdenum Kα1",0.7093],
      ["Chromium Kα1",2.2897],["Iron Kα1",1.936],["Silver Kα1",0.5594]],
    "Kα1 + Kα2 average":[["Cobalt Kα",1.79],["Copper Kα",1.54],["Molybdenum Kα",0.71],
      ["Chromium Kα",2.29],["Iron Kα",1.94],["Silver Kα",0.561]]
  },
  ND:{"Neutrons":[["Thermal neutrons",1.54],["Cold neutrons",4.75],["Hot neutrons",0.87]]}
};
// Link a menu with the wavelength field. A typed value shows as Custom.
// Returns a function to call after setting the fields from code.
export function sourceMenu(menu, radiation, wave, changed=()=>{}) {
  const sync=()=>{
    const groups=Object.entries(sources[$(radiation).value]);
    const known=groups.flatMap(([,list])=>list).find(([,v])=>Math.abs(v-$(wave).valueAsNumber)<1e-6);
    $(menu).replaceChildren(...groups.map(([label,list])=>{
      const group=document.createElement("optgroup");
      group.label=label;
      group.append(...list.map(([name,v])=>{
        const option=new Option(name,v);
        option.title=v+" Å";
        return option;
      }));
      return group;
    }),new Option("Custom",""));
    $(menu).value=known ? known[1] : "";
  };
  $(menu).onchange=()=>{
    if (!$(menu).value) { $(wave).focus(); $(wave).select(); return; }
    $(wave).value=$(menu).value;
    changed();
  };
  $(radiation).addEventListener("input",sync);
  $(wave).addEventListener("input",sync);
  sync();
  return sync;
}
