"""Step 3: RMSNorm matches examples worked out by hand."""

import torch

from minillm.layers import RMSNorm


def test_each_token_is_normalized_then_scaled_by_the_weights():
    norm = RMSNorm(2, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([2.0, 0.5]))

    # Token 0: RMS = sqrt((1 + 49) / 2) = 5, so [1, 7] / 5 * [2, 0.5] = [0.4, 0.7].
    # Token 1 is 10 times larger, which its own RMS cancels out.
    x = torch.tensor([[[1.0, 7.0], [10.0, 70.0]]])
    expected = torch.tensor([[[0.4, 0.7], [0.4, 0.7]]])

    torch.testing.assert_close(norm(x), expected)


def test_eps_is_added_before_the_square_root():
    # A huge eps makes its effect visible: sqrt(25 + 11) = 6 instead of 5.
    norm = RMSNorm(2, eps=11.0)
    x = torch.tensor([1.0, 7.0])

    torch.testing.assert_close(norm(x), x / 6)


def test_bfloat16_input_is_normalized_in_float32():
    torch.manual_seed(0)
    norm = RMSNorm(1024, eps=1e-6).to(torch.bfloat16)
    x = torch.randn(1, 8, 1024, dtype=torch.bfloat16)

    out = norm(x)

    # The weights are all 1, so rounding the float32 answer once must match exactly.
    y = x.float()
    expected = (y / (y.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()).bfloat16()
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, expected)
