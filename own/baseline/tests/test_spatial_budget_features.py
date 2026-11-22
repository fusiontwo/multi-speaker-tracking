import numpy as np
from experiments.spatial_budget_features import cluster_margin


def test_excludes_self_and_handles_singleton():
    scores=np.array([[1,.7,.2],[.7,1,.4],[.2,.4,1]])
    np.testing.assert_allclose(cluster_margin(scores,[0,0,1]),[.5,.3,-.3])
    # A diagonal change cannot manufacture own-cluster confidence.
    np.fill_diagonal(scores,100)
    np.testing.assert_allclose(cluster_margin(scores,[0,0,1]),[.5,.3,-.3])
