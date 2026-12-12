# Implementation checks

An initial CPU smoke test revealed a Transformers generation-default override, which enabled sampling. The fixed runner passes use_model_defaults=False with a greedy GenerationConfig. The measured smoke receipt and full run both use this fix.

A preliminary BF16 implementation streamed individual linear projections. Its partial output and smoke artifacts are kept here for provenance. For throughput on a shared GPU, the final implementation places one intact Transformers decoder block at a time on CUDA. It reruns every frozen evaluation item from the beginning. No utterances or predictions from the incomplete throughput run enter the integrated table. Model revision, prompt, labels, subset lock and decoding rule stayed fixed during the throughput comparison. The native backend test exercises independent batched KV states and greedy decoded tokens with an equivalent resident model.
