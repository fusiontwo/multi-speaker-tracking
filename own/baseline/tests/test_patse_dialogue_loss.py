

def test_deterministic_tiger_pool_matches_original_values_and_gradients():
    import torch
    from baselines.patse.deterministic_pool import DownsamplePool

    rng = torch.Generator().manual_seed(361)
    for width in (1, 5, 14, 33, 251):
        for size in sorted({1, width, (width + 1) // 2, (width + 7) // 8}):
            x = torch.randn(2, 3, width, dtype=torch.float64, generator=rng, requires_grad=True)
            grad = torch.randn(2, 3, size, dtype=torch.float64, generator=rng)
            native = torch.nn.functional.adaptive_avg_pool1d(x, size)
            actual = DownsamplePool.apply(x, size)
            assert torch.equal(native, actual)
            expected = torch.autograd.grad(native, x, grad)[0]
            observed = torch.autograd.grad(actual, x, grad)[0]
            torch.testing.assert_close(observed, expected, rtol=1e-14, atol=1e-14)
