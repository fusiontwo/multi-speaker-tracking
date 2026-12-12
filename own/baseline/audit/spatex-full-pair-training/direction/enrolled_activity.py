"""Construct an opt-in paired batch for enrolled-activity.patch."""
def paired_batch(scene, target):
    if not 0 <= target < len(scene['images']):
        raise IndexError(target)
    return dict(scene['batch'],target=scene['images'][target:target+1],azim_vec=scene['cues'][target:target+1],
                enrolled_activity_target=scene['batch']['target'])
