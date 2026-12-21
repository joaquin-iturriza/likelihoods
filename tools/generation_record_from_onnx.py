"""Generation record (the JSON export_onnx_from_run.py --generation reads) rebuilt from a
published OLLL v0.1 file, for a retrain on the same generated data whose pipeline JSON
is not on disk.

    python tools/generation_record_from_onnx.py PUBLISHED.onnx OUT.json

Statistical model, yields, *_max and every generation setting come from the file;
bkgfiles from source.statistical_model.filename. The mu=0 baselines are not part of
it: export_onnx_from_run.py takes them from the training data, as always.
"""
import json
import os
import sys

import onnx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import olll_metadata as om  # noqa: E402


def main():
    src, out = sys.argv[1], sys.argv[2]
    meta = {p.key: p.value for p in onnx.load(src).metadata_props}

    def dec(k):
        try:
            return json.loads(meta[k])
        except (json.JSONDecodeError, TypeError):
            return meta[k]

    source = dec("source")
    arch = om.ANALYSES[source["analysis_id"]].get("archive_dir", "")
    strip = lambda s: s[len(arch):] if arch and s.startswith(arch) else s  # noqa: E731
    rec = {"bkgfiles": [strip(source["statistical_model"]["filename"])]}
    for k in ["channels", "obs_yields", "bkg_yields", "bkg_unc", "removeCRsVRs", "remove_channels"]:
        rec[k] = dec(k)
    for k in om.MAX_KEYS:
        rec[k] = dec(k)
    for k in om.GENERATION_KEYS:
        if k in meta:
            rec[k] = dec(k)
    if isinstance(rec.get("patchsets"), list):
        rec["patchsets"] = [strip(p) if isinstance(p, str) else p for p in rec["patchsets"]]
    with open(out, "w") as f:
        json.dump(rec, f, indent=1)
    print(f"{out}: {len(rec)} keys from {os.path.basename(src)}")


if __name__ == "__main__":
    main()
