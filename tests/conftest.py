import numpy as np
import pytest
import trimesh

from garagesplat.preprocess import PART_CLASSES


@pytest.fixture(scope="session")
def toy_car():
    """A box body with a cabin: (vertices, faces, labels) in the vehicle frame."""
    body = trimesh.creation.box((2.0, 0.8, 0.3)).subdivide().subdivide().subdivide()
    body.apply_translation((0, 0, 0.3))
    cabin = trimesh.creation.box((0.9, 0.7, 0.25)).subdivide().subdivide().subdivide()
    cabin.apply_translation((-0.1, 0, 0.57))
    m = trimesh.util.concatenate([body, cabin])
    labels = np.full(len(m.faces), PART_CLASSES.index("paint"), np.int8)
    labels[len(body.faces):] = PART_CLASSES.index("glass")
    return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64), labels
