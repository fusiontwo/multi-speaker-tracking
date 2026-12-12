"""Recover the requested speaker from the printed T4 question and real scene coordinates."""
import math
import re


def physical_t4_target(scene, question):
    """Resolve the printed T4 request from the rendered positions and audible scene slots."""
    mics = scene['mics_rel']
    center = [c + math.fsum(p[a] for p in mics) / len(mics)
              for a, c in enumerate(scene['array_center'])]
    locations = {}
    for index, source in enumerate(scene['sources']):
        if source['dropped']:
            continue
        x, y, z = (pos-c for pos, c in zip(source['pos'], center, strict=True))
        angle = math.degrees(math.atan2(y, x)) % 360
        locations[index] = dict(left=-x / math.hypot(x, y), right=x, front=y, back=-y,
                                azimuth=10*(round(angle/10) % 36), distance=math.hypot(x, y, z))
    category = question['category']
    if category.startswith('Area '):
        direction = category.split()[-1]
        candidates = [i for i, loc in locations.items() if loc[direction] > 0]
    elif ' comparison ' in category:
        if len(locations) < 2:
            return None
        field = 'distance' if category.startswith('Distance') else 'left'
        first, second = sorted(locations, key=lambda i: locations[i][field])
        assert locations[first][field] != locations[second][field]
        return first if category.endswith(('closer', 'right')) else second
    else:
        assert category in ('Specific distance', 'Specific location')
        distance = re.search(r'(\d+(?:\.\d+)?)\s*m(?:eters?)?\b', question['user'])
        assert distance, question['user']
        printed_dm = round(10 * float(distance[1]))
        grid = [0.1 + k*5.9/11 for k in range(12)]
        candidates = [i for i, loc in locations.items()
                      if round(10*min(grid, key=lambda d: abs(d-loc['distance']))) == printed_dm]
        if category == 'Specific location':
            azimuth = re.search(r'(\d+) degrees', question['user'])
            assert azimuth, question['user']
            candidates = [i for i in candidates if locations[i]['azimuth'] == int(azimuth[1])]
    assert len(candidates) <= 1, (scene['id'], question['user'], candidates)
    return candidates[0] if candidates else None
