"""Does the local vision model recognise faults we inject on purpose? (chance = 25 %)

    PYTHONPATH=. uv run --no-sync python eval/reviewer.py <solve.pkl> ...
"""
import json
import pickle
import sys
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from garagesplat import surface
from garagesplat.pose import Pose
from garagesplat.refine import Model, Reviewer

FAULTS = {"none": "none", "shifted": "realign_photo", "wavy": "smooth_part", "squashed": "fit_outline"}


def inject(m: Model, fault: str) -> Model:
    v, poses = m.v.copy(), list(m.poses)
    if fault == "shifted":
        poses = [Pose(p.camera.with_(cx=p.camera.cx + 0.07, roll=p.camera.roll + 5), p.iou, p.reliable, p.score) for p in poses]
    elif fault == "wavy":
        n = surface.vertex_normals(v, m.f)
        v += n * (0.018 * np.sin(v[:, 0] * 38) * np.sin(v[:, 1] * 31 + v[:, 2] * 35))[:, None]
    elif fault == "squashed":
        v[:, 2] *= 0.8
    return Model(v, m.f, m.labels, poses)


def main(paths) -> None:
    r, table = Reviewer(), {k: Counter() for k in FAULTS}
    for path in paths:
        views, R, F, C, face_labels, _ = pickle.load(open(path, "rb"))
        v, f = surface.simplify(R.vertices, F, 40000)
        lab = face_labels[cKDTree(R.vertices[F].mean(1)).query(v[f].mean(1))[1]]
        col, base = C[cKDTree(R.vertices).query(v)[1]], Model(v, f, lab, R.poses)
        for fault in FAULTS:
            m = inject(base, fault)
            for view, pose in zip(views, m.poses):
                r.transcript.clear()
                r.propose(Model(m.v, m.f, m.labels, [pose]), col, [view], set())
                a = r.transcript[0]["action"] if r.transcript else None
                table[fault][a[0] if a else "none"] += 1
    n = sum(sum(c.values()) for c in table.values())
    hit = sum(table[k][FAULTS[k]] for k in FAULTS)
    print(json.dumps({"model": Reviewer.REPO, "accuracy": round(hit / n, 3), "n": n, "table": {k: dict(c) for k, c in table.items()}}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
