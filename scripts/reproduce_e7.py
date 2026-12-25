"""Recompute the recorded test metrics and clustered bootstrap on CPU.
No model weights, HF token, network or review texts are required.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (f1_score, accuracy_score, precision_score,
                             recall_score, cohen_kappa_score)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results/E7")
    args = parser.parse_args()
    p = args.results
    df = pd.read_csv(p / "test_predictions.csv", dtype=str)
    names = ["negative", "neutral", "positive"]
    ids = {s:i for i,s in enumerate(names)}
    y = df["true"].map(ids).to_numpy()
    assert len(y) == 9664 and not pd.isna(y).any()
    y = y.astype(int)
    cfg = json.loads((p / "E7_ensemble.json").read_text())
    w = cfg["weights"]
    files = {"RemBERT":"RemBERT_test_probs.npy", "XLM_weighted":"XLM_weighted_test_probs.npy", "mDeBERTa":"mDeBERTa_test_probs.npy"}
    probs = {k:np.load(p / fn, allow_pickle=False) for k,fn in files.items()}
    for matrix in probs.values():
        assert matrix.shape == (len(y),3) and np.isfinite(matrix).all()
        assert np.allclose(matrix.sum(1),1,atol=1e-5)
    assert np.isclose(sum(w.values()),1)
    mixture = sum(w[k]*probs[k] for k in files)
    new = (np.log(np.clip(mixture,1e-10,1))+np.array(cfg["bias"])).argmax(1)
    rem = probs["RemBERT"].argmax(1)
    assert np.array_equal(new, np.load(p/"final_test_predictions.npy",allow_pickle=False))
    assert np.array_equal(new, df["pred"].map(ids).to_numpy())
    assert np.array_equal(rem, df["rembert"].map(ids).to_numpy())

    def score(pred):
        return float(f1_score(y,pred,average="macro",labels=[0,1,2],zero_division=0))
    for k, matrix in probs.items():
        print(f"{k:16} macro-F1={score(matrix.argmax(1)):.6f} accuracy={accuracy_score(y,matrix.argmax(1)):.6f}")
    metrics = {"macro_f1":score(new), "accuracy":float(accuracy_score(y,new)),
               "macro_precision":float(precision_score(y,new,average="macro",zero_division=0)),
               "macro_recall":float(recall_score(y,new,average="macro",zero_division=0)),
               "cohen_kappa":float(cohen_kappa_score(y,new))}
    expected = json.loads((p/"final_metrics.json").read_text())
    for k,v in metrics.items():
        assert np.isclose(v,expected[k],atol=1e-10,rtol=0), (k,v,expected[k])
    groups, idx = np.unique(df["movie_group"].to_numpy(dtype=str),return_inverse=True)
    G = len(groups)
    assert G==495
    def grouped(pred):
        return np.bincount(idx*9+y*3+pred,minlength=G*9).reshape(G,3,3)
    def macro(cm):
        return np.mean(2*np.diag(cm)/np.maximum(cm.sum(0)+cm.sum(1),1))
    cm_rem,cm_new=grouped(rem),grouped(new)
    rng=np.random.default_rng(42)
    deltas=[]
    for _ in range(5000):
        sampled=rng.integers(0,G,size=G)
        deltas.append(macro(cm_new[sampled].sum(0))-macro(cm_rem[sampled].sum(0)))
    low,high=np.percentile(deltas,[2.5,97.5])
    result={"movies":G,"bootstrap_iterations":5000,
            "delta_macro_f1":float(macro(cm_new.sum(0))-macro(cm_rem.sum(0))),
            "ci_95_lower":float(low),"ci_95_upper":float(high),
            "significant_improvement":bool(low>0)}
    expected_boot=json.loads((p/"bootstrap_results.json").read_text())
    for k,v in result.items():
        assert np.isclose(v,expected_boot[k],atol=1e-10,rtol=0),(k,v,expected_boot[k])
    print(json.dumps({"metrics":metrics,"bootstrap":result},indent=2))
    print("Verified against recorded metrics and bootstrap.")
if __name__=="__main__":
    main()
