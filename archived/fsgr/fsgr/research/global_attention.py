"""Read genuine VGGT global-attention probabilities without changing its forward.

The first controlled attention definition is deliberately narrow: in one chosen
global block, each frame's camera-token query attends to *all* context keys.
The map averages those camera-query rows and heads, then retains destination
patch keys. It is neither attention rollout nor a learned saliency head, and its
utility for allocating Gaussian capacity remains an experimental hypothesis.

Only selected query rows are materialized (O(S * S*P), not O((S*P)^2)). Q/K
normalization, rotary embeddings and scaling follow the actual attention module.
Probabilities are recomputed with float32 logits; the native fused-attention
forward is not replaced, and the hook never returns a modified output.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch


@dataclass
class GlobalAttentionCapture:
    """One frozen inference capture; all tensors are detached.

    ``raw_patch_weights`` is B,S,Hp,Wp. Summing over every destination patch
    yields the average probability mass that the selected camera queries place
    on patch keys, rather than camera/register keys. Do not interpret this
    mass as a calibrated probability of useful reconstruction detail.

    ``semantic_features`` contains final aggregator patch features from this
    same multi-view pass (B,S,Hp,Wp,2C), to match the token-magnitude control's
    context and preprocessing. This is existing FSGR terminology, not a proof
    that late features isolate semantics.
    """

    raw_patch_weights: torch.Tensor
    semantic_features: torch.Tensor
    source_destination_mass: torch.Tensor  # B,S_source,S_destination, all key types
    source_destination_patch_mass: torch.Tensor  # same axes, patch keys only
    layer_index: int
    query_kind: str
    query_token_indices: Tuple[int, ...]
    patch_start_idx: int
    context_views: int
    num_heads: int
    grid_shape: Tuple[int, int]
    diagnostics: Dict[str, Any]


def camera_query_indices(context_views: int, tokens_per_view: int, *, device=None) -> torch.Tensor:
    """Camera token is offset zero in every VGGT frame's token group."""
    if context_views < 1 or tokens_per_view < 1:
        raise ValueError("context_views and tokens_per_view must be positive")
    return torch.arange(context_views, device=device, dtype=torch.long) * tokens_per_view


@torch.no_grad()
def selected_attention_probabilities(
    attention: torch.nn.Module,
    x: torch.Tensor,
    query_indices: torch.Tensor,
    *,
    pos: Optional[torch.Tensor] = None,
    query_chunk_size: int = 16,
) -> torch.Tensor:
    """Return actual selected pre-dropout attention rows, shaped B,H,Q,N.

    This low-level helper is for exact small-case validation and selected-row
    capture. It never builds all N query rows unless the caller explicitly
    supplies them. The attention module must be in evaluation mode. Its own
    ``qkv``, ``q_norm``, ``k_norm``, ``rope`` and scale convention are used.
    """
    if attention.training:
        raise ValueError("Attention capture requires evaluation mode")
    if x.ndim != 3:
        raise ValueError(f"Expected B,N,C attention input, got {tuple(x.shape)}")
    if query_chunk_size < 1:
        raise ValueError("query_chunk_size must be positive")
    query_indices = torch.as_tensor(query_indices, device=x.device, dtype=torch.long)
    if query_indices.ndim != 1 or query_indices.numel() < 1:
        raise ValueError("Expected a nonempty one-dimensional query index tensor")
    b, n, _ = x.shape
    if int(query_indices.min()) < 0 or int(query_indices.max()) >= n:
        raise ValueError("Query token index lies outside attention input")
    for name in ("qkv", "q_norm", "k_norm", "num_heads", "head_dim"):
        if not hasattr(attention, name):
            raise TypeError(f"Unsupported attention module: missing {name}")
    h, d = int(attention.num_heads), int(attention.head_dim)
    qkv = attention.qkv(x).reshape(b, n, 3, h, d).permute(2, 0, 3, 1, 4)
    q, k, _ = qkv.unbind(0)
    # Apply normalization on the same complete tensor shapes as native VGGT.
    q, k = attention.q_norm(q), attention.k_norm(k)
    rope = getattr(attention, "rope", None)
    if rope is not None:
        if pos is None or tuple(pos.shape) != (b, n, 2):
            raise ValueError("RoPE capture needs the original B,N,2 positions")
        q, k = rope(q, pos), rope(k, pos)
    q = q.index_select(-2, query_indices)
    # Native fused SDPA omits a scale argument; its default is d**-0.5.
    scale = d ** -0.5 if getattr(attention, "fused_attn", False) else float(attention.scale)
    chunks = []
    with torch.autocast(device_type=x.device.type, enabled=False):
        k_t = k.float().transpose(-2, -1)
        for first in range(0, q.shape[-2], query_chunk_size):
            logits = (q[..., first:first + query_chunk_size, :].float() * scale) @ k_t
            chunks.append(logits.softmax(dim=-1))
    result = torch.cat(chunks, dim=-2)
    if not torch.isfinite(result).all():
        raise RuntimeError("Nonfinite global-attention probabilities")
    return result.detach()


def summarize_camera_attention(
    probabilities: torch.Tensor,
    *,
    context_views: int,
    patch_start_idx: int,
    grid_shape: Tuple[int, int],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Convert camera-query probabilities to destination maps and raw masses.

    Each query row belongs to one source frame, in frame order. Special keys
    remain in the softmax denominator but are excluded from the spatial map.
    The returned per-source/destination matrices reveal cross-view key mass.
    """
    if probabilities.ndim != 4:
        raise ValueError("Expected B,H,Q,N attention probabilities")
    b, heads, queries, keys = probabilities.shape
    hp, wp = grid_shape
    if min(context_views, heads, hp, wp) < 1 or patch_start_idx < 1:
        raise ValueError("Invalid context, grid, heads or special-token count")
    tokens_per_view = patch_start_idx + hp * wp
    if queries != context_views or keys != context_views * tokens_per_view:
        raise ValueError("Camera-query or destination token count does not match the context")
    shaped = probabilities.reshape(b, heads, queries, context_views, tokens_per_view)
    patch = shaped[..., patch_start_idx:]
    raw = patch.mean(dim=(1, 2)).reshape(b, context_views, hp, wp)
    source_destination = shaped.sum(-1).mean(1)
    source_destination_patch = patch.sum(-1).mean(1)
    row_sum_error = (probabilities.sum(-1) - 1).abs().max()
    total_patch_mass = raw.sum(dim=(1, 2, 3))
    diag = {
        "definition": "last/global-block camera-query-to-all-keys softmax; mean heads and source camera queries; destination patch keys only",
        "attention_rollout": False,
        "query_kind": "camera",
        "logits_dtype": "float32",
        "raw_probability_denominator": "all context patch, camera and register keys",
        "context_views": context_views,
        "num_heads": heads,
        "queries": queries,
        "keys": keys,
        "tokens_per_view": tokens_per_view,
        "grid_shape": [hp, wp],
        "max_row_sum_error": float(row_sum_error),
        "total_patch_mass_per_batch": total_patch_mass.cpu().tolist(),
        "total_special_mass_per_batch": (1 - total_patch_mass).cpu().tolist(),
        "destination_patch_mass": raw.sum(dim=(-2, -1)).cpu().tolist(),
        "source_destination_mass": source_destination.cpu().tolist(),
        "source_destination_patch_mass": source_destination_patch.cpu().tolist(),
        "spatial_min": float(raw.min()),
        "spatial_max": float(raw.max()),
        "spatial_std": float(raw.std(unbiased=False)),
    }
    return raw.detach(), source_destination.detach(), source_destination_patch.detach(), diag


@torch.no_grad()
def capture_global_attention(
    model_or_aggregator: torch.nn.Module,
    images: torch.Tensor,
    *,
    layer: int = -1,
    query_kind: str = "camera",
    query_chunk_size: int = 16,
) -> Tuple[List[Optional[torch.Tensor]], int, GlobalAttentionCapture]:
    """Run one unmodified frozen VGGT pass and capture selected global rows.

    ``images`` is B,S,3,H,W (or S,3,H,W). Set up preprocessing outside this
    function and reuse it across attention and token-magnitude controls. No
    normalization or image resizing is performed here beyond native VGGT's
    own forward. The caller chooses a deterministic training-only context.

    The hook is always removed, including on exceptions. Native parameters,
    train/eval flags, attention implementation and RNG state are not changed.
    Capture requires eval mode and frozen aggregator parameters; it is an
    inference/cache API, not a differentiable replacement for the guide loss.
    """
    aggregator = getattr(model_or_aggregator, "aggregator", model_or_aggregator)
    if aggregator.training:
        raise ValueError("Global-attention capture requires an eval-mode aggregator")
    if any(p.requires_grad for p in aggregator.parameters()):
        raise ValueError("Global-attention capture requires frozen aggregator parameters")
    if query_kind != "camera":
        raise ValueError("The declared initial attention definition supports camera queries only")
    if images.ndim == 4:
        images = images.unsqueeze(0)
    if images.ndim != 5 or images.shape[2] != 3:
        raise ValueError("Expected B,S,3,H,W (or S,3,H,W) images")
    b, s, _, ih, iw = images.shape
    ps = int(aggregator.patch_size)
    if ih % ps or iw % ps:
        raise ValueError("Image size must be divisible by VGGT patch size")
    hp, wp = ih // ps, iw // ps
    start = int(aggregator.patch_start_idx)
    blocks: Sequence[torch.nn.Module] = aggregator.global_blocks
    if not -len(blocks) <= layer < len(blocks):
        raise ValueError("Global block index lies outside the aggregator")
    index = layer % len(blocks)
    attention = blocks[index].attn
    tokens_per_view = start + hp * wp
    camera_indices = camera_query_indices(s, tokens_per_view, device=images.device)
    captured = []

    def hook(module, args, kwargs, output):
        x = args[0]
        if tuple(x.shape[:2]) != (b, s * tokens_per_view):
            raise RuntimeError("Selected global block did not receive the expected joint context")
        pos = kwargs.get("pos", args[1] if len(args) > 1 else None)
        probabilities = selected_attention_probabilities(module, x, camera_indices, pos=pos,
                                                          query_chunk_size=query_chunk_size)
        captured.append(summarize_camera_attention(probabilities, context_views=s,
                                                   patch_start_idx=start, grid_shape=(hp, wp)))
        # Explicitly preserve the native forward output.
        return None

    handle = attention.register_forward_hook(hook, with_kwargs=True)
    try:
        tokens, returned_start = aggregator(images)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError(f"Expected one selected global-block call, observed {len(captured)}")
    if int(returned_start) != start:
        raise RuntimeError("Aggregator patch-token boundary changed during capture")
    final = tokens[-1]
    if final is None or tuple(final.shape[:3]) != (b, s, tokens_per_view):
        raise RuntimeError("Final aggregator patch features are unavailable or malformed")
    semantic = final[:, :, start:, :].reshape(b, s, hp, wp, -1).detach()
    raw, source_dest, source_dest_patch, diag = captured[0]
    diag.update(global_block_index=index, query_token_indices=camera_indices.cpu().tolist(),
                feature_layer_index=len(tokens) - 1, native_forward_modified=False)
    result = GlobalAttentionCapture(raw_patch_weights=raw,
        semantic_features=semantic, source_destination_mass=source_dest,
        source_destination_patch_mass=source_dest_patch, layer_index=index,
        query_kind=query_kind, query_token_indices=tuple(camera_indices.cpu().tolist()),
        patch_start_idx=start, context_views=s, num_heads=int(attention.num_heads),
        grid_shape=(hp, wp), diagnostics=diag)
    return list(tokens), start, result


__all__ = ["GlobalAttentionCapture", "camera_query_indices", "selected_attention_probabilities",
           "summarize_camera_attention", "capture_global_attention"]
