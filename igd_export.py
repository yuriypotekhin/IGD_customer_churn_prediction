"""Re-run inference from saved weights without opening validation or test labels."""
import argparse
import json
import time
from itertools import groupby

import numpy as np
import pandas as pd
import torch

from benchmark import KEY, ROOT, digest
from igd import OUT, IGD, FROZEN, design, read_split, predict
from igd_events import Events
from igd_extended import LongHistory, Extended, EXTENDED, design_long
from igd_ht import frozen_features
from igd_report import selections


def export(split, partial=False, wait=False):
    if partial and split != "val":
        raise ValueError("Partial runs are only supported for validation checks")
    torch.set_num_threads(1)
    frame, history = read_split(split)
    short, long = Events(), LongHistory()
    cached = {}
    manifest = {}
    jobs = [job for job in selections() if job[2]!="fixed"]
    if wait:
        ready = {p.stem for p in OUT.glob("*_history.csv")}
        jobs.sort(key=lambda t: f"{t[0]}_{t[1]}_history" not in ready)
    for (mode,seed), rules in groupby(jobs,key=lambda t:t[:2]):
        path = OUT/f"{mode}_{seed}_history.csv"
        if partial and not path.exists():
            continue
        if wait:
            deadline = time.monotonic()+1800
            while not path.exists() and time.monotonic()<deadline:
                time.sleep(3)
        hist = pd.read_csv(path)
        assert hist.epoch.tolist()==list(range(1,21))
        for _,_,rule in rules:
            stem = f"{mode}_{seed}_{rule}"
            weight = OUT/f"{stem}.pt"
            state = torch.load(weight,map_location="cpu",weights_only=True)
            selected = hist.AP.idxmax() if rule=="AP" else hist.NLL_count.idxmin()
            assert (state["mode"], state["seed"], state["criterion"])==(mode,seed,rule)
            assert int(hist.epoch.iloc[selected])==state["epoch"]
            rate = state["rate"]
            net = Extended(mode) if mode in EXTENDED else IGD(mode)
            net.load_state_dict(state["weights"])
            if mode in EXTENDED:
                aux = design_long(long,frame,rate,mode=="D7flat")
                kind = "D6c" if mode=="D7c" else "D6"
            else:
                x,aux = design(history,frame.tau.to_numpy(),rate,mode)
                kind = mode if mode in FROZEN else None
            if kind is not None:
                extended = mode in EXTENDED
                key = (kind,seed,extended)
                if key not in cached:
                    cached[key] = frozen_features(long if extended else short,kind,seed,frame)
                x = cached[key]
            pred = predict(net,(x,aux),frame)
            file = OUT/f"{stem}_{split}.csv.gz"
            if split=="val":
                saved = pd.read_csv(file,float_precision="round_trip")
                pd.testing.assert_frame_equal(pred[KEY],saved[KEY])
                np.testing.assert_allclose(pred.drop(columns=KEY),saved.drop(columns=KEY),
                                           rtol=1e-6,atol=1e-8)
            else:
                pred.to_csv(file,index=False,float_format="%.16g")
            manifest[stem] = dict(epoch=state["epoch"],weights=digest(weight))
            if kind is not None:
                manifest[stem]["encoder"] = digest(OUT/f"{kind}_{seed}_encoder.pt")
        print(mode,seed,split,"OK",flush=True)
    if not partial:
        source = [*ROOT.glob("igd*.py"),ROOT/"benchmark.py",ROOT/"evaluate.py",ROOT/"baseline.py"]
        record = dict(weights=manifest,source={p.name:digest(p) for p in sorted(source)})
        (OUT/f"verified_{split}.json").write_text(json.dumps(record,indent=2)+"\n")
    print("Checkpoints",len(manifest),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split",choices=("test","val"),default="val")
    parser.add_argument("--partial",action="store_true")
    parser.add_argument("--wait",action="store_true")
    args = parser.parse_args()
    export(args.split,args.partial,args.wait)
