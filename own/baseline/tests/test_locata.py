import numpy as np
from evaluation.locata import angular_error, source_coordinates


def test_global_centroid_and_wraparound():
    mics=np.array([[1,2,3],[3,2,3]])
    c=source_coordinates([2,3,4],mics)
    assert c['azimuth_degrees']==90
    assert c['elevation_degrees']==45
    assert c['zenith_degrees']==45
    assert np.isclose(c['distance_m'],np.sqrt(2))
    np.testing.assert_allclose(angular_error([359,1,10],[1,359,190]),[2,2,180])


def test_same_geometry_translation_does_not_change_targets():
    mics=np.array([[.1,0,0],[0,.1,0],[-.1,0,0]])
    source=np.array([3.,2.,1.]);shift=np.array([-2.,3.,.5])
    a=source_coordinates(source,mics);b=source_coordinates(source+shift,mics+shift)
    np.testing.assert_allclose(list(a.values()),list(b.values()),atol=1e-12)


def test_abstention_and_one_head_source_coverage():
    from experiments.locata_analysis import score_records
    sources=[dict(speaker='a',activity_fraction=1.,azimuth_degrees=359.,distance_m=1.),
             dict(speaker='b',activity_fraction=1.,azimuth_degrees=1.,distance_m=2.)]
    rows=score_records([dict(sources=sources,azimuth_bin=0,distance_bin=12)])
    assert all(r['correct_at_10'] and r['source_true_positives']==1 and r['active_source_count']==2 for r in rows)
    rows=score_records([dict(sources=sources,azimuth_bin=37,distance_bin=12)])
    assert all(not r['correct_at_10'] and r['penalized_error_degrees']==180 and
               r['nearest_active_source_error_degrees'] is None for r in rows)
