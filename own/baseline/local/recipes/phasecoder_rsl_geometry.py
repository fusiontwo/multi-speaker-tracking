"""Express MIC1–MIC4 of the ReSpeaker USB v2 in the recording authors' horizontal axes."""
import json
from pathlib import Path
import numpy as np


def microphone_positions(output, odas_frame=False):
    if odas_frame:
        points = .032 * np.array([[-1.,0.,0.],[0.,-1.,0.],[1.,0.,0.],[0.,1.,0.]])
        name = "ODAS board axes"
    else:
        # Lab top view: zero points down and positive 90 degrees points right.
        # MIC1 top right, MIC2 top left, MIC3 bottom left, MIC4 bottom right.
        points = .032 / np.sqrt(2.) * np.array([[-1.,1.,0.],[-1.,-1.,0.],[1.,-1.,0.],[1.,1.,0.]])
        assert np.allclose(np.degrees(np.arctan2(points[:,1],points[:,0])) % 360, [135,225,315,45])
        name = "RSL2019 recording authors' axes"
    output.mkdir(exist_ok=True, parents=True)
    path = output / "array-geometry.json"
    geometry = dict(frame=name, meters=points.tolist(), evidence="evidence/inputs/rsl-recording-geometry.json")
    if path.exists():
        assert json.loads(path.read_text()) == geometry
    else:
        path.write_text(json.dumps(geometry,indent=2)+"\n")
    return points
