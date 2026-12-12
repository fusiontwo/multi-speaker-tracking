"""Measure within-transition necessity and sufficiency on the two native class outputs."""
import jax
import numpy as np


def group_name(path):
    name = path[0].key
    if name == "transformer_block_list":
        block = path[1].key
        if block not in (0, 1):
            raise ValueError(f"Unexpected SMALL encoder block {block}")
        return f"block{block}"
    if name == "dense_azimuth":
        return "azimuth_" + path[1].key
    if name in ("cls_tokens", "proj_layer"):
        return "input"
    if name in ("dense_elevation", "dense_dist"):
        return "other_heads"
    if name not in ("dense_1", "dense_2"):
        raise ValueError(f"Unassigned SMALL parameter {name}")
    return name


def compare(before, after, predict, old, new, target):
    pairs, treedef = jax.tree_util.tree_flatten_with_path(before)
    after_values, new_structure = jax.tree_util.tree_flatten(after)
    assert new_structure == treedef
    groups = [group_name(key) for key, _ in pairs]
    assert set(groups) == {"input", "block0", "block1", "dense_1", "dense_2",
                           "azimuth_bias", "azimuth_kernel", "other_heads"}
    before_values = [v for _, v in pairs]
    changed = np.any(old != target, axis=1)
    assert changed.any() and np.all(new == target)
    vectors = {"before":old, "after":new}
    summaries = {}
    for name in sorted({*groups, "azimuth_head"}):
        use = [g == name or (name == "azimuth_head" and g.startswith("azimuth_")) for g in groups]
        def substitute(base, donor):
            return treedef.unflatten([b if switch else a for switch,a,b in zip(use,base,donor,strict=True)])
        added = predict(substitute(before_values, after_values))
        reverted = predict(substitute(after_values, before_values))
        assert added.shape == reverted.shape == old.shape == new.shape
        if name == "other_heads":
            np.testing.assert_array_equal(added, old)
            np.testing.assert_array_equal(reverted, new)
        vectors[name+"_alone"] = added
        vectors[name+"_reverted"] = reverted
        def counts(v):
            same = np.all(v == target, axis=1)
            return dict(all=int(same.sum()),previously_changed=int(same[changed].sum()),
                        previously_constant=int(same[~changed].sum()))
        summaries[name] = dict(alone=counts(added),reverted=counts(reverted),
                               sufficient=bool(np.all(added == target)),
                               necessary=bool(np.any(reverted != target)))
    return dict(n=len(new),changed=int(changed.sum()),target=int(target),groups=summaries), vectors
