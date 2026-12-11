"""Round 37 comparison of all conditions (descriptive). Usage: python oc01_analyze37.py RUNDIR OUTJSON"""
import json, glob, sys, numpy as np
R, O = sys.argv[1:3]
ev = {f.split("eval37_")[1][:-5]: json.load(open(f)) for f in glob.glob(R + "/eval37_*.json")}
conds = ["Aonly", "Acont", "FT", "FZ", "RP", "Joint", "Bonly"]; seeds = "012"
def sums(c, s, t, reg, key, h=2): return float(np.sum(np.array(ev[f"{c}_s{s}"][t][reg][key])[:, h]))
def impr(c, s, t, reg, region=None):
    if region is None: return 1 - sums(c, s, t, reg, "num") / sums(c, s, t, reg, "cnum")
    on, oc = sums(c, s, t, reg, "onum"), sums(c, s, t, reg, "ocnum")
    if region == "object": return 1 - on / oc
    return 1 - (sums(c, s, t, reg, "num") - on) / (sums(c, s, t, reg, "cnum") - oc)   # arm and background
tab = {}
for c in conds:
    row = {}
    for t, regs in (("A", ["all", "free", "drawer_moves"]), ("B", ["all", "free", "block_moves"]), ("C", ["all", "free", "drawer_moves", "block_moves", "placement"])):
        for reg in regs:
            row[f"{t}_{reg}"] = [impr(c, s, t, reg) for s in seeds]
            if reg in ("all", "drawer_moves", "block_moves", "placement"):
                row[f"{t}_{reg}_objregion"] = [impr(c, s, t, reg, "object") for s in seeds]; row[f"{t}_{reg}_armbg"] = [impr(c, s, t, reg, "armbg") for s in seeds]
    row["A_error_ratio_vs_Aonly"] = [sums(c, s, "A", "all", "num") / sums("Aonly", s, "A", "all", "num") for s in seeds]
    row["A_error_ratio_vs_Acont"] = [sums(c, s, "A", "all", "num") / sums("Acont", s, "A", "all", "num") for s in seeds]
    row["B_error_ratio_vs_Bonly"] = [sums(c, s, "B", "all", "num") / sums("Bonly", s, "B", "all", "num") for s in seeds]
    tab[c] = row
json.dump(tab, open(O, "w"), indent=1)
fm = lambda x: f"{np.mean(x):6.3f} [" + " ".join(f"{v:5.2f}" for v in x) + "]"
for key in ("A_all", "A_free", "A_drawer_moves", "A_drawer_moves_objregion", "A_drawer_moves_armbg", "A_error_ratio_vs_Aonly", "A_error_ratio_vs_Acont", "B_all", "B_free", "B_block_moves", "B_block_moves_objregion", "B_block_moves_armbg", "B_error_ratio_vs_Bonly",
            "C_all", "C_drawer_moves", "C_block_moves", "C_placement", "C_placement_objregion", "C_free"):
    print("--", key)
    for c in conds: print(f"   {c:6s}", fm(tab[c][key]))
