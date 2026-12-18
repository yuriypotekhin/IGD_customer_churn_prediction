"""Verify artifacts without loading held-out outcomes. Only hashes go into the manifest."""
import gzip
import json
from pathlib import Path
from benchmark import ROOT, DATA, digest, EXPECTED
from igd_report import OUT, DOC, selections
from igd_appendix import previous_files


def audit():
    val, test = [json.loads((OUT/f"verified_{s}.json").read_text()) for s in ("val","test")]
    if val != test:
        raise ValueError("Source or weights changed between exports")
    weights = val["weights"]
    names = {f"{m}_{s}_{rule}" for m,s,rule in selections() if rule!="fixed"}
    if names != set(weights):
        raise ValueError("Checkpoint set differs from protocol")
    for m,s,rule in selections():
        if rule=="fixed":
            continue
        name = f"{m}_{s}_{rule}"
        record = weights[name]
        assert digest(OUT/f"{name}.pt")==record["weights"]
        if "encoder" in record:
            encoder = "D6c" if m in ("D6c","D7c") else "D6"
            assert digest(OUT/f"{encoder}_{s}_encoder.pt")==record["encoder"]
    for file,h in val["source"].items():
        if digest(ROOT/file)!=h:
            raise ValueError(f"{file} differs from inference source")
    manifest = dict(checkpoints=weights,source=val["source"],
                    protocol=digest(DOC/"PROTOCOL.md"),predictions={},inputs={})
    for split in ("val","test"):
        files = [OUT/f"{m}_{s}_{rule}_{split}.csv.gz" for m,s,rule in selections()]
        files.extend(f for _,_,f in previous_files(OUT,split))
        for path in files:
            with gzip.open(path,"rb") as stream:
                header = stream.readline()
                assert header.startswith(b"customer_id,tau,")
                assert sum(1 for _ in stream)==EXPECTED[split][0],path
            manifest["predictions"][str(path.relative_to(OUT))] = digest(path)
        for file in (DATA/f"{split}.csv", DATA/f"{split}_history.npz"):
            manifest["inputs"][file.name] = digest(file)
        print(split,len(files),"prediction files",flush=True)
    other = [*OUT.glob("*.cbm"),*(OUT/"previous").glob("*.pt")]
    assert len(other)==12
    manifest["other_weights"] = {str(f.relative_to(OUT)):digest(f) for f in sorted(other)}
    manifest["source"].update({str(p.relative_to(ROOT)):digest(p)
                               for p in sorted((ROOT/"src"/"churn_baselines").rglob("*.py"))})
    (DOC/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    print(len(weights),"matching AP and NLL checkpoint records",flush=True)


if __name__=="__main__":
    audit()
