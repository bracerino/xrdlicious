// Follow the starting cell setting throughout a drag or lattice edit. A
// displaced atom may lower the space group without changing the cell metric.
export function latticeRules(system, cell) {
  const close=(a,b)=>Math.abs(a-b)<0.001;
  const [a,b,c,alpha,beta,gamma]=cell;
  const links=[0,1,2,3,4,5]; // source field for each length or angle
  const fixed=new Map();
  function fix(i,value=90) { fixed.set(i,value); }
  let rule;
  if (system==="trigonal" && close(a,b) && close(a,c) && close(alpha,beta) && close(alpha,gamma)) {
    links[1]=links[2]=0;
    links[4]=links[5]=3;
    rule="a = b = c · α = β = γ";
  } else if (system==="hexagonal" || system==="trigonal") {
    links[1]=0;
    fix(3); fix(4); fix(5,close(gamma,60)?60:120);
    rule="a = b · α = β = 90° · γ = "+fixed.get(5)+"°";
  } else if (["cubic","tetragonal","orthorhombic"].includes(system)) {
    fix(3); fix(4); fix(5);
    if (system==="cubic") links[1]=links[2]=0;
    if (system==="tetragonal") {
      // Respect CIFs with a non-standard unique axis.
      if (close(a,b)) links[1]=0;
      else if (close(b,c)) links[2]=1;
      else links[2]=0;
    }
    const tied=links.slice(0,3).map((src,i)=>src===i?"":"abc"[i]+" = "+"abc"[src]).filter(Boolean);
    rule=[...tied,"All angles 90°"].join(" · ");
  } else if (system==="monoclinic") {
    const free=!close(alpha,90)?3:!close(gamma,90)?5:4;
    for (let i=3;i<6;i++) if (i!==free) fix(i);
    rule="Variable angle "+["α","β","γ"][free-3];
  }
  return {
    active:Boolean(rule),
    name:system ? system[0].toUpperCase()+system.slice(1) : "Unspecified",
    rule:rule || "All parameters independent",
    dependent:i=>fixed.has(i) || links[i]!==i,
    constrain:values=>links.map((src,i)=>fixed.get(i) ?? values[src])
  };
}
