"""LP02 decision rules (Round 42): the LP01 criteria C1-C4 unchanged; primary condition V (variance-normalised, weight 1); L1 (LP01) is the reference; VM is the shuffled-target control (A only).
Usage: python lp02_decide.py EVALDIR OUT.json   (files EVALDIR/lp01_{P,L1,V,VM}_{A,B}_s{0,1,2}.json; P and L1 files are the unchanged LP01 evaluation results)"""
import sys, json, os, numpy as np
D, OUT = sys.argv[1:3]; SEEDS = (0, 1, 2); TASKS = ("A", "B")
ld = lambda c, t, s: json.load(open(f"{D}/lp01_{c}_{t}_s{s}.json")) if os.path.exists(f"{D}/lp01_{c}_{t}_s{s}.json") else None
def prim(R, key): return [R["names"][j] for j in R["primary"]], [R["readout_h3"][R["names"][j]][key] for j in R["primary"]]
def I_vals(Rx, Rp, key):    # transfer index with the PIXEL BASELINE's predicted->predicted R2 as the fixed denominator; unclipped and clipped to [-1, 1]
    n, num = prim(Rx, key); _, den = prim(Rp, "PP"); raw = [a / b for a, b in zip(num, den)]; return raw, float(np.mean(np.clip(raw, -1, 1)))
def pix(R, k, h): return float(np.sum(np.array(R[k])[:, h]) / np.sum(R["n_win_per_ep"]))
def boot_pen(R, n=1000):
    ep = np.array(R["sub_P_ep_sums"]), np.array(R["sub_E_ep_sums"]); rng = np.random.default_rng(0); v = []
    for _ in range(n): i = rng.integers(0, len(ep[0]), len(ep[0])); v.append((ep[0][i].sum() - ep[1][i].sum()) / ep[1][i].sum())
    return float(np.percentile(v, 2.5))
def evaluate(cond):
    res = {}
    for t in TASKS:
        P = [ld("P", t, s) for s in SEEDS]; X = [ld(cond, t, s) for s in SEEDS]
        if any(r is None for r in P + X): res[t] = None; continue
        r = dict(seeds=[])
        for s, (p, x) in enumerate(zip(P, X)):
            names, _ = prim(x, "EE"); rawEP, I_L = I_vals(x, p, "EP"); rawPm, I_Pmm = I_vals(p, p, "EPmm"); _, I_Lmm = I_vals(x, p, "EPmm")
            m = lambda R, k: float(np.mean([R["readout_h3"][R["names"][j]][k] for j in R["primary"]]))
            sP, sE = pix(p, "sub_P_ep_sums", None) if False else float(np.sum(p["sub_P_ep_sums"]) / np.sum(p["n_win_per_ep"])), float(np.sum(p["sub_E_ep_sums"]) / np.sum(p["n_win_per_ep"]))
            xP, xE = float(np.sum(x["sub_P_ep_sums"]) / np.sum(x["n_win_per_ep"])), float(np.sum(x["sub_E_ep_sums"]) / np.sum(x["n_win_per_ep"]))
            d = dict(seed=s, I_L=I_L, I_P_mm=I_Pmm, I_L_mm=I_Lmm, I_improvement=I_L - I_Pmm, I_unclipped_L=dict(zip(names, rawEP)), I_unclipped_Pmm=dict(zip(names, rawPm)),
                     EE_L=m(x, "EE"), EE_P=m(p, "EE"), PP_L=m(x, "PP"), PP_P=m(p, "PP"), EE_ratio=m(x, "EE") / m(p, "EE"), PP_ratio=m(x, "PP") / m(p, "PP"),
                     per_target_raw={n: {k: x["readout_h3"][n][k] for k in ("EE", "EP", "EPmm", "PP")} for n in x["names"] if x["readout_h3"].get(n)},
                     h3_ratio=pix(x, "pe_pred_ep_sums", 2) / pix(p, "pe_pred_ep_sums", 2), h8_ratio=pix(x, "pe_pred_ep_sums", 7) / pix(p, "pe_pred_ep_sums", 7), h8_abs_L=pix(x, "pe_pred_ep_sums", 7), h8_abs_P=pix(p, "pe_pred_ep_sums", 7),
                     branch_L=x["branch_corr"], branch_P=p["branch_corr"], sub=dict(P_err_predictedsub=sP, P_err_encodedsub=sE, L_err_predictedsub=xP, L_err_encodedsub=xE, gap_P=sP - sE, gap_L=xP - xE, penalty_P=(sP - sE) / sE, penalty_P_boot_lo=boot_pen(p), encoded_ref_ratio=xE / sE),
                     reanchor_ratio_L=float(np.sum(x["reanch_ep_sums"]) / np.sum(x["openloop_ep_sums"])), reanchor_ratio_P=float(np.sum(p["reanch_ep_sums"]) / np.sum(p["openloop_ep_sums"])),
                     posthoc_L=x.get("posthoc_decoder_mse"), posthoc_P=p.get("posthoc_decoder_mse"))
            r["seeds"].append(d)
        S = r["seeds"]
        c1 = [d["I_L"] >= 0.7 and d["I_improvement"] >= 0.3 for d in S]; c2 = [d["EE_ratio"] >= 0.9 and d["PP_ratio"] >= 0.9 for d in S]
        ident = all(d["sub"]["penalty_P"] >= 0.05 and d["sub"]["penalty_P_boot_lo"] > 0 for d in S)
        D1 = float(np.mean([d["h8_ratio"] for d in S])) <= 0.95 and sum(d["h8_ratio"] < 1 for d in S) >= 2
        gl, gp = np.mean([d["sub"]["gap_L"] for d in S]), np.mean([d["sub"]["gap_P"] for d in S])
        D2 = ident and (1 - gl / gp) >= 0.30 and sum(d["sub"]["gap_L"] < d["sub"]["gap_P"] for d in S) >= 2 and all(d["sub"]["encoded_ref_ratio"] <= 1.05 for d in S)
        c4 = [d["h3_ratio"] <= 1.05 and d["branch_L"] >= d["branch_P"] - 0.05 for d in S]
        r["criteria"] = dict(C1_interchangeability_per_seed=c1, C2_information_per_seed=c2, D1_h8=D1, D2_substitution=D2, substitution_identifiable=ident, gap_reduction=1 - gl / gp, C3_functional=D1 or D2, C4_nonregression_per_seed=c4)
        r["pass"] = dict(C1=all(c1), C2=all(c2), C3=D1 or D2, C4=all(c4)); res[t] = r
    return res
out = {c: evaluate(c) for c in ("V", "L1", "VM") if any(ld(c, t, 0) for t in TASKS)}
def classify(res):
    if any(res[t] is None for t in TASKS): return "incomplete"
    pa = {k: all(res[t]["pass"][k] for t in TASKS) for k in ("C1", "C2", "C3", "C4")}
    if not pa["C1"]: return "No meaningful compatibility improvement"
    if not pa["C2"]: return "Apparent compatibility caused by information loss"
    if pa["C3"] and pa["C4"]: return "Functional benefit with preserved information"
    return "Improved compatibility without functional benefit"
out["classification_V_primary"] = classify(out["V"]) if "V" in out else None
out["classification_L1_reference (LP01, unchanged)"] = classify(out["L1"]) if "L1" in out else None
if "VM" in out and out["VM"].get("A") and out.get("V", {}).get("A"):
    L, M = out["V"]["A"]["seeds"], out["VM"]["A"]["seeds"]; iL = np.mean([d["I_improvement"] for d in L]); iM = np.mean([d["I_improvement"] for d in M]); hL = 1 - np.mean([d["h8_ratio"] for d in L]); hM = 1 - np.mean([d["h8_ratio"] for d in M])
    out["shuffled_control_A"] = dict(I_improvement_V=iL, I_improvement_VM=iM, h8_improvement_V=hL, h8_improvement_VM=hM, comparable=bool(iM >= 0.5 * iL or (hL > 0 and hM >= 0.5 * hL)),
                                      note="if comparable, benefits are NOT attributed specifically to meaningful future-state supervision")
json.dump(out, open(OUT, "w"), indent=1, default=float); print(json.dumps({k: v for k, v in out.items() if k.startswith("class") or k == "shuffled_control_A"}, indent=1, default=float))
for c in ("V", "L1", "VM"):
    for t in TASKS:
        if c in out and out[c].get(t): print(c, t, out[c][t]["pass"], {k: v for k, v in out[c][t]["criteria"].items() if k in ("D1_h8", "D2_substitution", "substitution_identifiable", "gap_reduction")})
