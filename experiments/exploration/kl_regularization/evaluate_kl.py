"""BANKING77 comparison. Run as a module from the repository root."""
import argparse
import csv
import gc
import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/exploration/kl_regularization"
CONTROL = ROOT / "outputs/training/listwise/20261227-174654_s42"


def read_run(path):
    run = json.loads((path/"run.json").read_text())
    best = run["best_checkpoint"]
    record = next(x for x in run["epochs"] if x["checkpoint"] == best)
    if run["train_samples_per_epoch"] != 9002 or run["validation_samples"] != 1001:
        raise ValueError("Expected full BANKING77 run, not smoke data")
    return run, record


def forward_kl(ref, current):
    if ref.shape != current.shape or ref.ndim != 2:
        raise ValueError("Mismatched distributions")
    for a in (ref, current):
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite log probabilities")
        np.testing.assert_allclose(np.exp(a).sum(1), 1, atol=2e-5)
    return (np.exp(ref)*(ref-current)).sum(1).clip(min=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kl-run", type=Path)
    p.add_argument("--control", type=Path, default=CONTROL)
    p.add_argument("--mode", choices=["smoke","validation","test"], default="smoke")
    p.add_argument("--batch",type=int,default=4)
    a = p.parse_args()
    if a.kl_run is None:
        runs = [f.parent for f in (OUT/"listwise_kl").glob("*/run.json")
                if json.loads(f.read_text()).get("best_checkpoint")]
        if len(runs)!=1:
            p.error("Specify --kl-run PATH with a completed validation checkpoint. Found: "+str(runs))
        a.kl_run = runs[0]
    pairs = [read_run(x) for x in (a.control,a.kl_run)]
    base, kl = [pair[0] for pair in pairs]
    if base["method"]!="listwise" or kl["method"]!="listwise_kl":
        p.error("Incorrect run types")
    if base["data_sha256"] != kl["data_sha256"] or base["evaluation"]!=kl["evaluation"]:
        p.error("Split hashes or evaluation settings differ")
    for k in ("batch_size","gradient_accumulation","seed","learning_rate","lora_rank","lora_alpha","lora_dropout"):
        if base["training"][k]!=kl["training"][k]:
            p.error("Unmatched training setting: "+k)
    if a.mode=="test" and any(len(r["epochs"])!=4 for r,_ in pairs):
        p.error("Finish both four-epoch runs before final test")
    import torch
    from tqdm import trange
    from experiments.training.evaluate_checkpoint import (resolve_training_run,load_evaluation_model,
        evaluate_model,DEFAULT_MODEL,file_sha256,candidate_token_sequences,load_examples,load_label_names)
    from experiments.training.data import encode_examples,collate_examples
    from .objective import KL
    paths = [resolve_training_run(d,model_dir=DEFAULT_MODEL) for d in (a.control,a.kl_run)]
    settings = paths[0][2]
    split = "test" if a.mode=="test" else "validation"
    data = ROOT/f"data/processed/{split}.parquet"
    digest = file_sha256(data)
    if split=="validation" and digest!=base["data_sha256"]["validation"]:
        p.error("Wrong validation file")
    labels = load_label_names(data)
    texts,y = load_examples(data)
    if len(labels)!=77 or len(y)!=(3080 if split=="test" else 1001):
        p.error("Unexpected dataset size")
    if a.mode=="smoke":
        texts,y=texts[:4],y[:4]
    dest = OUT/"comparisons"/(datetime.now().strftime("%Y%m%d-%H%M%S")+"_"+a.mode)
    dest.mkdir(parents=True)
    print("Results:",dest,flush=True)
    meta = dict(command=sys.argv,mode=a.mode,split=split,n=len(y),data_sha256=digest,
                gpu=torch.cuda.get_device_name(),settings=base["evaluation"],
                weight=kl["training"]["kl_weight"],runs=[str(a.control),str(a.kl_run)],
                epochs_completed=[len(r["epochs"]) for r,_ in pairs],
                adapters=[str(t[1]) for t in paths],base_sha256=base["base_weights_sha256"])
    (dest/"comparison.json").write_text(json.dumps(meta,indent=2))
    rows=[]
    for i,name in enumerate(["base","listwise","listwise_kl"]):
        model,tok,dev=load_evaluation_model(DEFAULT_MODEL,None if not i else paths[i-1][1],settings)
        candidates=candidate_token_sequences(tok,labels)
        obj=KL(candidates,dev,0)
        examples=encode_examples(tok,texts,labels,y,candidates,base["training"]["max_sequence_length"])
        chunks=[]
        with torch.no_grad():
            for j in trange(0,len(y),a.batch,desc=name):
                batch=collate_examples(examples[j:j+a.batch],pad_token_id=tok.pad_token_id)
                chunks.append(obj.distribution(model,batch,dev).cpu().numpy())
        scores=np.concatenate(chunks).astype(np.float64)
        if not i:
            ref=scores
        distances=forward_kl(ref,scores)
        np.savez_compressed(dest/f"{name}.npz",log_probs=scores,forward_kl=distances,gold=y)
        metrics={}
        if a.mode=="validation":
            if i:
                metrics={k:v for k,v in pairs[i-1][1]["validation"].items() if k!="mean_latency_seconds"}
        else:
            metrics=evaluate_model(model,tok,dev,texts,labels,y,settings=settings,
                method="structured",output_dir=dest/name)["structured_probability"].metrics
        row=dict(model=name,mean_forward_kl=float(distances.mean()),**metrics)
        rows.append(row)
        print(row,flush=True)
        with (dest/"summary.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=["model","accuracy","macro_f1","ece","mean_forward_kl","mean_latency_seconds"])
            w.writeheader()
            w.writerows(rows)
        del model,obj
        gc.collect()
        torch.cuda.empty_cache()
    print("KL minus control", {k:rows[2][k]-v for k,v in rows[1].items() if k!="model"})


if __name__=="__main__":
    main()
