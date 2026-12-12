"""Keep both source locations fixed when replacing physically silent component crops."""

import numpy as np

from phase_reverb_noise import distractor_crop


def ensure_components(batch, render, speech, noise, seed, group):
    size = len(batch["spc"])
    ones = np.ones(size, "f4")
    rng = np.random.default_rng([185197, seed, group])
    changes = []
    for attempt in range(32):

        def power(source, rir):
            wave = np.asarray(
                render(dict(spc=batch[source], rir=batch[rir], keep_s=ones))
            )
            return np.mean(wave.astype("f8") ** 2, axis=(1, 2))

        ps = power("spc", "rir")
        pd = power("dsp", "drir")
        # The SNR gain uses the complete latent speech before explicit dropout.
        # Preserve a nonzero interferer after that gain as well as before it.
        bad_s = np.flatnonzero(
            ps <= 1e-12 * np.maximum(1.0, 10.0 ** (batch["snr"] / 10))
        )
        bad_d = np.flatnonzero(pd <= 1e-12)
        if not len(bad_s) and not len(bad_d):
            return changes
        for component, pool, ids, measured in [
            ("spc", speech, bad_s, ps),
            ("dsp", noise, bad_d, pd),
        ]:
            for ix in ids:
                batch[component][ix], origin = distractor_crop(rng, pool)
                changes.append(
                    dict(
                        group=group,
                        row=int(ix),
                        component=component,
                        previous_power=float(measured[ix]),
                        new_pool_index=origin[0],
                        new_offset=origin[1],
                    )
                )
    raise ValueError("No physical speech/distractor pair for a four-condition window")
