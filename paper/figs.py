# Builds fig_sealed.tex: true groups vs PRT Tree vs two rivals on four sealed sets (pure Python, runs on the Mac).
import json, os
H = os.path.dirname(os.path.abspath(__file__)); P = os.path.join(H, "..", "picker")
SB = {b["name"]: b for b in json.load(open(f"{P}/data/sealed2d.json"))}
BL = {b["name"]: b for b in json.load(open(f"{P}/out_sealed2/baselines_sealed.json"))}
RC = [{p["name"]: p for p in json.load(open(f"{P}/out_sealed2/results_C_sealc_s{s}_sealed.json"))["per_set"]} for s in range(4)]
PAL = ["1F77B4", "D62728", "2CA02C", "FF7F0E", "9467BD", "8C564B", "E377C2", "BCBD22", "17BECF", "393B79", "AD494A", "637939", "E7BA52", "843C39", "7B4173", "3182BD"]
def match(lab, ref):   # recolour lab so each found group takes the colour of the true group it overlaps most (greedy)
    pairs = {}
    for a, b in zip(lab, ref):
        if a != -1: pairs[(a, b)] = pairs.get((a, b), 0) + 1
    m, used = {}, set()
    for (a, b), c in sorted(pairs.items(), key=lambda x: -x[1]):
        if a not in m and b not in used: m[a] = b; used.add(b)
    nxt = max(ref) + 1
    for a in sorted(set(lab)):
        if a != -1 and a not in m: m[a] = nxt; nxt += 1
    return [-1 if a == -1 else m[a] for a in lab]
def panel(Pts, lab, w=3.3):
    xs, ys = [p[0] for p in Pts], [p[1] for p in Pts]; x0, y0 = min(xs), min(ys); s = (w - .2) / max(max(xs) - x0, max(ys) - y0)
    u = {v: i for i, v in enumerate(sorted(set(l for l in lab if l != -1)))}
    d = "".join(f"\\fill[{'gray!50' if l == -1 else 'c' + PAL[u[l] % len(PAL)]}] ({.1 + (x - x0) * s:.3f},{.1 + (y - y0) * s:.3f}) circle (0.022);" for (x, y), l in zip(Pts, lab))
    return f"\\begin{{tikzpicture}}\\draw[gray!40] (0,0) rectangle ({w},{w});{d}\\end{{tikzpicture}}"
out = ["".join(f"\\definecolor{{c{c}}}{{HTML}}{{{c}}}" for c in PAL), "\\setlength{\\tabcolsep}{1.5pt}\\begin{tabular}{cccc@{\\hspace{10pt}}cccc}"]
HD = "\\scriptsize truth & \\scriptsize \\textbf{PRT Tree} & \\scriptsize $k$-means+sil. & \\scriptsize HDBSCAN"
SETS = ["barton/banana", "barton/smile3", "elki/mouse", "barton/dartboard1"]
for row in (SETS[:2], SETS[2:]):
    out.append(" & ".join(f"\\multicolumn{{4}}{{c}}{{\\small\\texttt{{{n.split('/')[1]}}}}}" for n in row) + " \\\\")
    out.append(HD + " & " + HD + " \\\\")
    cells, aris = [], []
    for n in row:
        b = SB[n]; ref = b["L"]; c = sum(r[n]["ari"] for r in RC) / 4
        cells += [panel(b["P"], ref, 2.05), panel(b["P"], match(RC[0][n]["lab"], ref), 2.05), panel(b["P"], match(BL[n]["kmsil60"], ref), 2.05), panel(b["P"], match(BL[n]["hdbscan5"], ref), 2.05)]
        aris += ["", f"{c:.2f}", f"{BL[n]['ari_kmsil60']:.2f}", f"{BL[n]['ari_hdbscan5']:.2f}"]
    out.append(" & ".join(cells) + " \\\\")
    out.append(" & ".join(f"\\scriptsize {x}" for x in aris) + " \\\\[4pt]")
out.append("\\end{tabular}")
open(os.path.join(H, "fig_sealed.tex"), "w").write("\n".join(out)); print("ok")
