"""Validate real attention math and non-invasive capture on small CPU models."""
import importlib.util
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from fsgr.research.global_attention import (
    camera_query_indices,
    capture_global_attention,
    selected_attention_probabilities,
    summarize_camera_attention,
)


class TinyRoPE(nn.Module):
    """A position-dependent orthogonal rotation, sufficient to catch omitted RoPE."""
    def forward(self, tokens, pos):
        angle = (pos[..., 0] * .4 + pos[..., 1] * .7).to(tokens.dtype)[:, None, :, None]
        left, right = tokens.chunk(2, dim=-1)
        return torch.cat([left * angle.cos() - right * angle.sin(),
                          right * angle.cos() + left * angle.sin()], -1)


class TinyAttention(nn.Module):
    """Same public operations and layout as VGGT's Attention, with tiny weights."""
    def __init__(self, fused=True, rope=True):
        super().__init__()
        self.num_heads = 2
        self.head_dim = 4
        self.scale = .37  # non-default to distinguish the nonfused path
        self.fused_attn = fused
        self.qkv = nn.Linear(8, 24)
        self.q_norm = nn.LayerNorm(4)
        self.k_norm = nn.LayerNorm(4)
        self.rope = TinyRoPE() if rope else None
        self.proj = nn.Linear(8, 8)

    def forward(self, x, pos=None):
        b, n, _ = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, 2, 4).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None:
            q, k = self.rope(q, pos), self.rope(k, pos)
        if self.fused_attn:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=0)
        else:
            y = ((q * self.scale) @ k.transpose(-2, -1)).softmax(-1) @ v
        return self.proj(y.transpose(1, 2).reshape(b, n, 8))


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(8)
        self.attn = TinyAttention()

    def forward(self, x, pos):
        return x + self.attn(self.norm(x), pos=pos)


class TinyAggregator(nn.Module):
    patch_size = 2
    patch_start_idx = 3  # one camera + two registers

    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(3, 8)
        self.special = nn.Parameter(torch.randn(1, 1, 3, 8))
        self.global_blocks = nn.ModuleList([TinyBlock(), TinyBlock()])

    def forward(self, images):
        b, s, _, h, w = images.shape
        patches = F.avg_pool2d(images.reshape(b*s, 3, h, w), 2).flatten(2).transpose(1, 2)
        patches = self.embed(patches).reshape(b, s, -1, 8)
        x = torch.cat([self.special.expand(b, s, -1, -1), patches], 2)
        p = x.shape[2]
        grid = torch.cartesian_prod(torch.arange(h//2), torch.arange(w//2)) + 1
        pos = torch.cat([torch.zeros(3, 2), grid]).to(images.device)
        pos = pos.reshape(1, 1, p, 2).expand(b, s, -1, -1).reshape(b, s*p, 2)
        x = x.reshape(b, s*p, 8)
        for block in self.global_blocks:
            previous = x
            x = block(x, pos)
        final = torch.cat([previous, x], -1).reshape(b, s, p, 16)
        # Mirrors actual VGGT's sparse cached layers while preserving indices.
        return [None, final], self.patch_start_idx


def frozen_toy():
    model = TinyAggregator().eval()
    model.requires_grad_(False)
    return model


@pytest.mark.parametrize('fused', [True, False])
@pytest.mark.parametrize('rope', [True, False])
def test_selected_rows_match_full_softmax_with_norm_rope_and_scaling(fused, rope):
    module = TinyAttention(fused=fused, rope=rope).eval()
    x = torch.randn(2, 15, 8)
    pos = torch.randint(0, 5, (2, 15, 2))
    indices = torch.tensor([0, 5, 10])
    q, k, _ = module.qkv(x).reshape(2, 15, 3, 2, 4).permute(2, 0, 3, 1, 4).unbind(0)
    q, k = module.q_norm(q), module.k_norm(k)
    if rope:
        q, k = module.rope(q, pos), module.rope(k, pos)
    scale = 4**-.5 if fused else module.scale
    full = ((q * scale) @ k.transpose(-2, -1)).softmax(-1)
    expected = full.index_select(-2, indices)
    for chunk in [1, 2, 16]:
        actual = selected_attention_probabilities(module, x, indices, pos=pos, query_chunk_size=chunk)
        torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-6)
        assert not actual.requires_grad


def test_special_keys_stay_in_denominator_but_not_map():
    b, heads, views, hp, wp, start = 2, 3, 4, 2, 3, 5
    p = start + hp * wp
    weights = torch.full((b, heads, views, views*p), 1/(views*p))
    raw, mass, patch_mass, diag = summarize_camera_attention(
        weights, context_views=views, patch_start_idx=start, grid_shape=(hp, wp))
    assert raw.shape == (b, views, hp, wp)
    torch.testing.assert_close(raw, torch.full_like(raw, 1/(views*p)))
    torch.testing.assert_close(mass, torch.full_like(mass, 1/views))
    torch.testing.assert_close(patch_mass, torch.full_like(mass, hp*wp/(views*p)))
    assert diag['total_patch_mass_per_batch'] == pytest.approx([hp*wp/p]*b)
    assert diag['total_special_mass_per_batch'] == pytest.approx([start/p]*b)
    assert diag['max_row_sum_error'] < 1e-6


def test_map_keeps_destination_layout_and_averages_heads_and_camera_queries():
    weights = torch.arange(1., 2*3*2*14+1).reshape(2, 3, 2, 14)
    weights /= weights.sum(-1, keepdim=True)
    raw, mass, patch_mass, _ = summarize_camera_attention(
        weights, context_views=2, patch_start_idx=3, grid_shape=(2, 2))
    # Independently select patch-key indices from both seven-token frame groups.
    patch_indices = torch.tensor([3, 4, 5, 6, 10, 11, 12, 13])
    expected = weights.index_select(-1, patch_indices).mean(1).mean(1).reshape(2, 2, 2, 2)
    torch.testing.assert_close(raw, expected)
    torch.testing.assert_close(mass.sum(-1), torch.ones(2, 2))
    assert (patch_mass <= mass).all()
    assert (mass[:, 0, 1] > 0).all(), 'Cross-view keys must be included'


def test_capture_preserves_outputs_rng_parameters_modes_and_hook_set():
    model = frozen_toy()
    images = torch.rand(2, 4, 3, 4, 6)
    parameters = {name: p.detach().clone() for name, p in model.named_parameters()}
    rng = torch.get_rng_state().clone()
    baseline, start = model(images)
    assert torch.equal(torch.get_rng_state(), rng)
    old_hooks = len(model.global_blocks[-1].attn._forward_hooks)
    tokens, returned_start, cap = capture_global_attention(model, images, query_chunk_size=1)
    assert returned_start == start == 3
    assert tokens[0] is None
    assert torch.equal(tokens[-1], baseline[-1])
    assert torch.equal(torch.get_rng_state(), rng)
    assert len(model.global_blocks[-1].attn._forward_hooks) == old_hooks
    assert model.training is False
    for name, p in model.named_parameters():
        assert torch.equal(p, parameters[name])
        assert p.requires_grad is False and p.grad is None
    assert cap.layer_index == 1
    assert cap.raw_patch_weights.shape == (2, 4, 2, 3)
    assert cap.semantic_features.shape == (2, 4, 2, 3, 16)
    assert cap.query_token_indices == (0, 9, 18, 27)
    torch.testing.assert_close(cap.semantic_features, tokens[-1][:, :, start:, :].reshape(2, 4, 2, 3, 16))
    assert cap.diagnostics['native_forward_modified'] is False
    assert cap.diagnostics['attention_rollout'] is False
    assert cap.diagnostics['max_row_sum_error'] < 1e-6


def test_wrapper_accepts_model_or_aggregator_and_single_batch_shape():
    model = nn.Module()
    model.aggregator = frozen_toy()
    _, _, cap = capture_global_attention(model, torch.rand(3, 3, 4, 6))
    assert cap.raw_patch_weights.shape == (1, 3, 2, 3)
    assert cap.context_views == 3


def test_hook_removed_on_exception_and_external_hooks_preserved():
    model = frozen_toy()
    module = model.global_blocks[-1].attn
    external = module.register_forward_hook(lambda *_: None)
    old = set(module._forward_hooks)
    original = model.forward

    def broken(images):
        original(images)
        raise RuntimeError('deliberate failure after attention')

    model.forward = broken
    with pytest.raises(RuntimeError, match='deliberate failure'):
        capture_global_attention(model, torch.rand(1, 2, 3, 4, 6))
    assert set(module._forward_hooks) == old
    external.remove()


def test_validation_rejects_training_unfrozen_and_malformed_requests():
    images = torch.rand(1, 2, 3, 4, 6)
    model = frozen_toy().train()
    with pytest.raises(ValueError, match='eval'):
        capture_global_attention(model, images)
    model.eval().requires_grad_(True)
    with pytest.raises(ValueError, match='frozen'):
        capture_global_attention(model, images)
    model.requires_grad_(False)
    for kwargs, message in [({'query_kind':'register'}, 'camera'), ({'layer':10}, 'block')]:
        with pytest.raises(ValueError, match=message):
            capture_global_attention(model, images, **kwargs)
    with pytest.raises(ValueError, match='divisible'):
        capture_global_attention(model, images[..., :3, :])
    with pytest.raises(ValueError, match='outside'):
        selected_attention_probabilities(model.global_blocks[0].attn, torch.rand(1, 3, 8), torch.tensor([3]))
    with pytest.raises(ValueError, match='positive'):
        camera_query_indices(0, 4)


def test_mixed_precision_logits_are_accumulated_in_float32():
    model = frozen_toy()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        _, _, cap = capture_global_attention(model, torch.rand(1, 2, 3, 4, 6))
    assert cap.raw_patch_weights.dtype == torch.float32
    assert cap.diagnostics['max_row_sum_error'] < 1e-6


@pytest.mark.parametrize('fused', [True, False])
def test_actual_vggt_attention_and_rope_reconstruct_selected_forward_rows(fused):
    """Use the installed checkout's real primitives when available, no checkpoint."""
    root = Path(os.environ.get('FSGR_VGGT_PATH', '/scratch/qzf7nj/vggt'))
    paths = [root/'vggt/layers/attention.py', root/'vggt/layers/rope.py']
    if not all(p.exists() for p in paths):
        pytest.skip('Local VGGT checkout is not present')
    modules = []
    for i, path in enumerate(paths):
        spec = importlib.util.spec_from_file_location(f'_fsgr_real_attention_test_{i}', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(module)
    attention_module, rope_module = modules
    attention = attention_module.Attention(dim=16, num_heads=2, qk_norm=True,
        fused_attn=fused, rope=rope_module.RotaryPositionEmbedding2D()).eval()
    attention.requires_grad_(False)
    x = torch.randn(2, 21, 16)
    pos = torch.randint(0, 6, (2, 21, 2))
    queries = torch.tensor([0, 7, 14])
    actual = attention(x, pos=pos).index_select(1, queries)
    weights = selected_attention_probabilities(attention, x, queries, pos=pos, query_chunk_size=1)
    _, _, v = attention.qkv(x).reshape(2, 21, 3, 2, 8).permute(2, 0, 3, 1, 4).unbind(0)
    rebuilt = attention.proj((weights @ v).transpose(1, 2).reshape(2, 3, 16))
    torch.testing.assert_close(rebuilt, actual, rtol=2e-6, atol=2e-7)
