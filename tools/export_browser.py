"""Export INDRA + INDRA-Risk weights and fixed tables to a browser-readable form.

Writes dashboard/public/model/weights.bin (little-endian float32, tensors back to back) and manifest.json
(name -> {offset, shape}, offsets in floats). The browser port (dashboard/src/model/) reads these; parity with
serve.py is checked by tools/check_browser_parity.py.

    python tools/export_browser.py
"""
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dashboard" / "public" / "model"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ck = torch.load(ROOT / "weights" / "indra.pt", map_location="cpu", weights_only=False)
    rk = torch.load(ROOT / "weights" / "risk.pt", map_location="cpu", weights_only=False)
    tensors = {}
    for k, v in ck["state"].items():
        tensors["indra." + k] = v.detach().float().numpy()
    for k in ("alpha", "alpha_tp", "clim_tp", "qmap_pred", "qmap_obs"):
        tensors[k] = np.asarray(ck[k], dtype="f4")
    for k, v in rk["state"].items():
        tensors["risk." + k] = v.detach().float().numpy()
    manifest, flat, off = {}, [], 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype="<f4").ravel()
        manifest[name] = {"offset": off, "shape": list(np.asarray(arr).shape)}
        flat.append(a); off += a.size
    (OUT / "weights.bin").write_bytes(np.concatenate(flat).astype("<f4").tobytes())
    manifest["_meta"] = {"qmix": float(ck["qmix"]), "width": int(ck["width"]), "total_floats": int(off)}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {off} floats ({off * 4 / 1e6:.1f} MB) for {len(tensors)} tensors to {OUT}")


if __name__ == "__main__":
    main()
