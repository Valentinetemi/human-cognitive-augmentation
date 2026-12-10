import argparse
import numpy as np
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
p = argparse.ArgumentParser()
p.add_argument("features")
a = p.parse_args()
with np.load(a.features, allow_pickle=False) as d:
    X, y, c, g = (d[k] for k in ("X", "y", "condition", "group"))
assert X.ndim == 2 and len(X) == len(y) == len(c) == len(g)
assert np.isfinite(X).all()
labels = np.unique(y)
assert len(labels) == 3 and set(c) == {"perception", "imagination"}
if len(np.unique(g)) < 2:
    raise ValueError("Need independent groups; do not randomly split related trials.")
for source, dest in [("perception","perception"),("perception","imagination"),("imagination","imagination")]:
    truth, pred = [], []
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        tr = tr[c[tr] == source]
        te = te[c[te] == dest]
        if len(te) == 0 or set(y[tr]) != set(labels):
            continue
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        model.fit(X[tr], y[tr])
        truth.extend(y[te])
        pred.extend(model.predict(X[te]))
    if set(truth) != set(labels):
        print(source, dest, "insufficient eligible held-out trials")
        continue
    print(source, "->", dest, "n=", len(truth), "balanced accuracy=", balanced_accuracy_score(truth,pred))
    print(labels, confusion_matrix(truth,pred,labels=labels))
