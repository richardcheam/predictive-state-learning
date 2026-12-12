# Round 46 results

- `requests.json` (8.1 MB; the 5,890 candidate action sequences) is not stored: it is regenerated exactly by
  `python build_requests.py ../stageB/results ../stageB/manifest results/reuse_feats.npz OUT_DIR` (verified byte-identical, SHA-256 `2458351ea9e40167b97a0154aa358d2702a095dbc0d42867405a7ae2c2748892`; `retrieval.json` is regenerated identically too).
- `transfer_summary.json` is stored without indentation (same content; `analyze_reuse.py` reproduces `reuse_analysis.json` exactly).
