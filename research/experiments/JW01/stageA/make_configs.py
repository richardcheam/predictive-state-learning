"""Create the Stage A configs from the upstream paper configs; ONLY the listed fields change. Usage: python make_configs.py UPSTREAM_REPO ROOT OUTDIR"""
import re, sys, os
REPO, ROOT, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)
SRC = {"jepa": "jepa-wm/pt_L2_cem_sourcedset_H6_nas6_ctxt2_r224_alpha0.1_ep96_decode.yaml", "dino": "dino-wm/" + sorted(os.listdir(f"{REPO}/configs/evals/simu_env_planning/pt/dino-wm"))[0]}
CK = {"jepa": f"{ROOT}/dl/jepa_wm_pusht.pth.tar", "dino": f"{ROOT}/dl/dino_wm_pusht.pth.tar"}
for tag, f in SRC.items():
    s = open(f"{REPO}/configs/evals/simu_env_planning/pt/{f}").read()
    s = re.sub(r"^folder:.*$", f"folder: {ROOT}/logs/{tag}", s, flags=re.M)                     # output location
    s = re.sub(r"^tag:.*$", f"tag: stageA_{tag}", s, flags=re.M)
    s = re.sub(r"^  checkpoint: .*$", f"  checkpoint: {CK[tag]}", s, flags=re.M)                # released checkpoint, local path
    s = s.replace("eval_episodes: 96", "eval_episodes: 2")                                         # Stage A: two start-goal pairs per model
    s = s.replace("decode_each_iteration: true", "decode_each_iteration: false")                  # optional decoding (visualisation only)
    i = s.index("    heads_cfg:"); L = s[i:].split("\n"); n = 1
    while n < len(L) and (L[n].startswith("      ") or L[n].strip() == ""): n += 1
    s = s[:i] + "    heads_cfg:\n      architectures: {}\n" + "\n".join(L[n:])                       # unavailable visualisation heads removed
    open(f"{OUT}/pt_{tag}_stageA.yaml", "w").write(s)
    print(tag, f)
