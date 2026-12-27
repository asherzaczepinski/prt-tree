// Asher's two best not-told-K methods as tools for the picker, run on the 2-D squish (PCA-2) of each task.
// Reads one JSON array of [x, y] points per line on stdin, writes one line {eqd: labels, kmd: labels} per input.
//   eqd = Equilibrium (all 40 bean sizes averaged) + density cuts      kmd = k-means (silhouette K) + density cuts
const R = require("path").join(__dirname, "..");
Object.assign(global, require(R + "/merge/play.js"), require(R + "/settings/study.js"));
const SIZES = [...Array(40)].map((_, i) => .2*Math.pow(40, i/39));
function run(P){
  const sw = makeSweeper(P, {k: 30, bend: 1, stretch: 1, floor: .15, reach: 1, minsize: 1, rule: "kth", clumpPct: 25, clumpK: 7});
  let eqd, kmd;
  try { eqd = densitySplit(P, equilibriumLabels(P, SIZES.map(c => sw(c, 0).L), sw.D, {plain: true, cut: .5}).L, {D: sw.D, dip: .3, z: 2}).L; } catch(e){ eqd = P.map(() => 0); }
  try { kmd = densitySplit(P, bestK(P, k => kmeans(P, k), 2, 10), {D: sw.D, dip: .3, z: 2}).L; } catch(e){ kmd = P.map(() => 0); }
  return {eqd: Array.from(eqd), kmd: Array.from(kmd)};
}
if(process.argv[2] === "time"){ const r = rng(5), P = [...Array(+process.argv[3] || 600)].map((_, i) => [r.u()*3 + (i%3)*4, r.u()*3]);
  const t = Date.now(); const o = run(P); console.log(Date.now() - t, "ms", new Set(o.eqd).size, new Set(o.kmd).size); process.exit(0); }
require("readline").createInterface({input: process.stdin}).on("line", l => { if(!l.trim()) return; process.stdout.write(JSON.stringify(run(JSON.parse(l))) + "\n"); });
