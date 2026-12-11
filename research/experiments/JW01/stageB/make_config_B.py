"""Stage B config for JEPA-WM from the upstream paper config. Changed fields (same as Stage A except the episode count): output folder and tag, local checkpoint path,
decode_each_iteration false, heads_cfg reduced to an empty architecture list; eval_episodes stays 96 (the upstream value) unless the 4th argument overrides it for local engineering tests.
Usage: python make_config_B.py UPSTREAM_REPO ROOT OUT.yaml [EPISODES]"""
import re, sys
REPO, ROOT, OUT = sys.argv[1:4]; N = sys.argv[4] if len(sys.argv) > 4 else "96"; PLOTS = sys.argv[5] if len(sys.argv) > 5 else "true"   # optional_plots stays true (upstream value) for the cloud run; false only for the local controls pass
s = open(f"{REPO}/configs/evals/simu_env_planning/pt/jepa-wm/pt_L2_cem_sourcedset_H6_nas6_ctxt2_r224_alpha0.1_ep96_decode.yaml").read()
s = re.sub(r"^folder:.*$", f"folder: {ROOT}/logs/stageB", s, flags=re.M); s = re.sub(r"^tag:.*$", "tag: stageB_jepa", s, flags=re.M)
s = re.sub(r"^  checkpoint: .*$", f"  checkpoint: {ROOT}/dl/jepa_wm_pusht.pth.tar", s, flags=re.M)
s = re.sub(r"eval_episodes: \d+", f"eval_episodes: {N}", s); s = s.replace("decode_each_iteration: true", "decode_each_iteration: false")
i = s.index("    heads_cfg:"); L = s[i:].split("\n"); n = 1
while n < len(L) and (L[n].startswith("      ") or L[n].strip() == ""): n += 1
s = s[:i] + "    heads_cfg:\n      architectures: {}\n" + "\n".join(L[n:]); s = s.replace("optional_plots: true", f"optional_plots: {PLOTS}"); open(OUT, "w").write(s)
