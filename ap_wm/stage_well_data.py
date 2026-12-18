"""Download compact stratified Well test trajectories & pinned Walrus checkpoint for GCS staging (Cloud Build)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from huggingface_hub import hf_hub_download, list_repo_files

WALRUS_REPO = "polymathic-ai/walrus"
WALRUS_REV = "f8fd578e7d8a15d2e510d32d5952b9eddc37548c"

RB_RA = ("1e6", "1e7", "1e8", "1e9", "1e10")
RB_PR = ("1e-1", "5e-1", "2", "10")
SF_RE = ("1e4", "5e4", "1e5", "5e5")
SF_SC = ("1e-1", "5e-1", "1e0", "2e0", "5e0")


def _bc_code(bc_type_raw: Any) -> int:
    s = bc_type_raw.decode("utf-8") if isinstance(bc_type_raw, bytes) else str(bc_type_raw)
    u = s.upper()
    if "PERIODIC" in u:
        return 2
    if "OPEN" in u or "NEUMANN" in u or "OUTFLOW" in u:
        return 1
    return 0


def _extract_trajectory_array(f: h5py.File, traj_idx: int, t_start: int, t_len: int) -> tuple[np.ndarray, list[list[str]], list[list[int]]]:
    """Read [t_len, H, W, C] float32 window + fields spec + bcs matching platonic_reasoning.embed_simulation."""
    spatial_dims = [d.decode("utf-8") if isinstance(d, bytes) else str(d) for d in f["dimensions"].attrs["spatial_dims"]]
    n_spatial = len(spatial_dims)
    fields: list[list[str]] = [[], [], []]
    chans = []
    for order in range(3):
        ti = f"t{order}_fields"
        if ti not in f:
            continue
        fnames = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in f[ti].attrs.get("field_names", [])]
        for fname in fnames:
            if not f[ti][fname].attrs.get("time_varying", True):
                continue
            fields[order].append(fname)
            arr = np.asarray(f[ti][fname][traj_idx, t_start : t_start + t_len], dtype=np.float32)
            # arr: (T, H, W) for order 0, (T, H, W, 2) for order 1, (T, H, W, 2, 2) for order 2
            if order == 0:
                chans.append(arr[..., None])
            else:
                flat_c = int(np.prod(arr.shape[1 + n_spatial :]))
                chans.append(arr.reshape(*arr.shape[: 1 + n_spatial], flat_c))
    stacked = np.concatenate(chans, axis=-1).astype(np.float32)

    bcs = []
    for dim_name in spatial_dims:
        bc_val = 0
        for bc_key in f["boundary_conditions"].keys():
            grp = f["boundary_conditions"][bc_key]
            dims_attr = grp.attrs.get("associated_dims", [])
            dims_str = [d.decode("utf-8") if isinstance(d, bytes) else str(d) for d in dims_attr]
            if dim_name in dims_str:
                bc_val = _bc_code(grp.attrs["bc_type"])
                break
        bcs.append([bc_val, bc_val])
    return stacked, fields, bcs


def _parse_scalar_attrs(f: h5py.File, fname: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if "scalars" in f:
        for k in f["scalars"].attrs.get("field_names", []):
            ks = k.decode("utf-8") if isinstance(k, bytes) else str(k)
            val = np.asarray(f["scalars"][ks][()])
            if val.ndim == 0:
                out[ks] = float(val.item())
            elif val.size >= 1:
                out[ks] = float(val.ravel()[0])
    # Fallback filename parsing so ground-truth Ra/Pr/Re/Sc/tcool are exact
    low = fname.lower()
    import re

    num_pat = r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
    for key, pat in (
        ("Rayleigh", rf"rayleigh_{num_pat}"),
        ("Prandtl", rf"prandtl_{num_pat}"),
        ("Reynolds", rf"reynolds_{num_pat}"),
        ("Schmidt", rf"schmidt_{num_pat}"),
        ("t_cool", rf"tcool_{num_pat}"),
    ):
        m = re.search(pat, low)
        if m and key not in out:
            out[key] = float(m.group(1))
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def stage_assets(out_dir: Path, *, max_trajs_per_file: int = 2) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. Walrus weights + config
    cfg_path = Path(hf_hub_download(WALRUS_REPO, "extended_config.yaml", revision=WALRUS_REV))
    w_path = Path(hf_hub_download(WALRUS_REPO, "walrus.safetensors", revision=WALRUS_REV))
    dst_cfg = out_dir / "extended_config.yaml"
    dst_w = out_dir / "walrus.safetensors"
    if not dst_cfg.exists():
        dst_cfg.write_bytes(cfg_path.read_bytes())
    if not dst_w.exists():
        import shutil

        shutil.copy2(w_path, dst_w)

    # 2. Compact stratified Well test clips HDF5
    selected_specs: list[tuple[str, str]] = []
    for ra in RB_RA:
        for pr in RB_PR:
            selected_specs.append(("polymathic-ai/rayleigh_benard", f"data/test/rayleigh_benard_Rayleigh_{ra}_Prandtl_{pr}.hdf5"))
    for re_v in SF_RE:
        for sc in SF_SC:
            selected_specs.append(("polymathic-ai/shear_flow", f"data/test/shear_flow_Reynolds_{re_v}_Schmidt_{sc}.hdf5"))

    trl_files = sorted(f for f in list_repo_files("polymathic-ai/turbulent_radiative_layer_2D", repo_type="dataset") if f.startswith("data/test/") and f.endswith(".hdf5"))
    for fpath in trl_files:
        selected_specs.append(("polymathic-ai/turbulent_radiative_layer_2D", fpath))

    clips_path = out_dir / "well_test_clips.h5"
    traj_records = []
    with h5py.File(clips_path, "w") as out_h5:
        for ds_repo, rel_file in selected_specs:
            ds_short = ds_repo.split("/", 1)[1]
            local_h5 = Path(hf_hub_download(ds_repo, rel_file, repo_type="dataset"))
            with h5py.File(local_h5, "r") as f_in:
                ti = f_in["t0_fields"]
                first_scalar = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in ti.attrs["field_names"]][0]
                n_trajs, n_steps = ti[first_scalar].shape[0], ti[first_scalar].shape[1]
                attrs = _parse_scalar_attrs(f_in, Path(rel_file).name)
                n_pick = min(max_trajs_per_file, n_trajs)
                # 4 well-spaced 4-frame windows (starts covering early..late trajectory) + 1 9-step rollout clip [4 ctx + 5 future]
                max_w_start = max(0, n_steps - 9)
                w_starts = sorted({int(round(s)) for s in np.linspace(min(8, max_w_start), max_w_start, 4)})
                while len(w_starts) < 4:
                    w_starts.append(w_starts[-1])
                r_start = min(max(10, n_steps // 3), max_w_start)

                for ti_idx in range(n_pick):
                    # Save 4 windows [4, 4, H, W, C] + 1 rollout clip [9, H, W, C]
                    wins = []
                    for ws in w_starts:
                        w_arr, fields, bcs = _extract_trajectory_array(f_in, ti_idx, ws, 4)
                        wins.append(w_arr)
                    roll_arr, _, _ = _extract_trajectory_array(f_in, ti_idx, r_start, 9)

                    gname = f"traj_{len(traj_records):04d}"
                    grp = out_h5.create_group(gname)
                    grp.create_dataset("windows", data=np.stack(wins, axis=0), compression="gzip", compression_opts=4)
                    grp.create_dataset("rollout", data=roll_arr, compression="gzip", compression_opts=4)
                    grp.attrs["dataset"] = ds_short
                    grp.attrs["source_file"] = Path(rel_file).name
                    grp.attrs["traj_idx"] = int(ti_idx)
                    grp.attrs["fields_json"] = json.dumps(fields)
                    grp.attrs["bcs_json"] = json.dumps(bcs)
                    grp.attrs["params_json"] = json.dumps(attrs)
                    traj_records.append(
                        {
                            "group": gname,
                            "dataset": ds_short,
                            "source_file": Path(rel_file).name,
                            "traj_idx": int(ti_idx),
                            "params": attrs,
                        }
                    )
            # Remove cached multi-GB HDF5 immediately so Build disk stays < 25 GB
            if local_h5.is_symlink():
                target = local_h5.resolve()
                local_h5.unlink(missing_ok=True)
                target.unlink(missing_ok=True)
            else:
                local_h5.unlink(missing_ok=True)

        out_h5.attrs["records_json"] = json.dumps(traj_records)

    manifest = {
        "walrus_repo": WALRUS_REPO,
        "walrus_revision": WALRUS_REV,
        "n_trajectories": len(traj_records),
        "files": {
            p.name: {"bytes": p.stat().st_size, "sha256": _sha256(p)}
            for p in (dst_cfg, dst_w, clips_path)
        },
    }
    (out_dir / "inputs_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--max-trajs-per-file", type=int, default=2)
    args = p.parse_args()
    stage_assets(args.out_dir, max_trajs_per_file=args.max_trajs_per_file)


if __name__ == "__main__":
    main()
