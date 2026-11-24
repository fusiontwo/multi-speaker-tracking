"""Apply the release's independent channel normalizations within a bounded scratch buffer."""
import torch


def install_feature_norm(model, rows):
    from diarizen.models.module.wav2vec2.components import LayerNorm

    if rows < 1:
        raise ValueError("Feature normalization row count must be positive")
    layer = model.wavlm_model.feature_extractor.conv_layers[0].layer_norm
    if type(layer) is not LayerNorm:
        raise ValueError("Unexpected first convolution normalization")
    native = layer.forward
    checked = False

    def forward(x):
        nonlocal checked
        if torch.is_grad_enabled():
            raise RuntimeError("Tiled feature normalization is inference-only")
        if len(x) <= rows:
            return native(x)
        # The release's ConvLayerBlock gives this layer the private result of its convolution.
        # Each batch row occupies disjoint storage. Read that row before reusing its storage
        # with the same strides as the native transposed, contiguous B,T,C result.
        n = min(len(x), 2 * rows)
        comparison = None if checked else native(x[:n])
        if not x.is_contiguous():
            raise ValueError("Expected a private contiguous first convolution output")
        output = x.view(x.shape[0], x.shape[2], x.shape[1]).transpose(-2, -1)
        for start in range(0, len(x), rows):
            block = slice(start, start + rows)
            output[block].copy_(native(x[block]))
        if not checked:
            if not torch.equal(output[:n], comparison):
                raise ValueError("Tiled layer normalization differed from release on original input")
            print(f"First feature normalization matched all {comparison.numel()} values in {n} original chunks", flush=True)
            checked = True
        return output

    layer.forward = forward
