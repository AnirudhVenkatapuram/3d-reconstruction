"""Bounded world-space appearance corrections with shared multiscale capacity.

This is an exploratory adapter, not a claim that spatial fields or Haar bases
are new. A coarse field reaches every Gaussian. Seven orthonormal detail
functions can refine selected cells without allocating per-Gaussian weights.
"""
from __future__ import annotations

import math
import torch


def haar_children(device=None):
    """Eight-child Walsh basis, excluding the constant column."""
    rows = torch.arange(8, device=device)
    columns = torch.arange(1, 8, device=device)
    bits = rows[:, None].bitwise_and(columns[None])
    parity = (bits.bitwise_and(1) + (bits >> 1).bitwise_and(1) + (bits >> 2).bitwise_and(1)) % 2
    return (1 - 2 * parity).float() / math.sqrt(8)


def cell_coordinates(means, resolution, bounds=None):
    if resolution < 1:
        raise ValueError("Resolution must be positive")
    if bounds is None:
        # Deterministic subsampling avoids sorting all scene primitives.
        sample = means[::max(1, len(means)//100000)]
        bounds = torch.stack([torch.quantile(sample, .01, dim=0), torch.quantile(sample, .99, dim=0)])
    normalized = ((means - bounds[0]) / (bounds[1]-bounds[0]).clamp_min(1e-6)).clamp(0, 1-1e-6)
    fine = (normalized * (2*resolution)).long()
    coarse = fine // 2
    ids = coarse[:, 0] + resolution*coarse[:, 1] + resolution**2*coarse[:, 2]
    children = (fine[:, 0] % 2) + 2*(fine[:, 1] % 2) + 4*(fine[:, 2] % 2)
    return ids, children, bounds


class SpatialAppearanceBank(torch.nn.Module):
    """A shared field plus an exactly budgeted bank of finer spatial details."""
    all_gaussians = True

    def __init__(self, means, resolution=8, refinements=0, mode="utility",
                 photo_gradients=None, seed=42, epsilon=.05, bounds=None,
                 selected_cells=None):
        super().__init__()
        if epsilon <= 0 or not 0 <= refinements <= resolution**3:
            raise ValueError("Invalid color bound or refinement budget")
        self.epsilon = float(epsilon)
        self.resolution = int(resolution)
        ids, children, bounds = cell_coordinates(means, resolution, bounds)
        self.register_buffer("cell_ids", ids)
        self.register_buffer("child_ids", children)
        self.register_buffer("bounds", bounds)
        self.register_buffer("haar", haar_children(means.device))
        self.register_buffer("indices", torch.arange(len(means), device=means.device))
        cells = resolution**3
        occupied = torch.bincount(ids*8+children, minlength=cells*8).reshape(cells, 8)>0
        eligible = torch.where(occupied.sum(-1)>=2)[0]
        if refinements > len(eligible):
            raise ValueError(f"Refinement budget {refinements} exceeds {len(eligible)} eligible cells")
        if selected_cells is not None:
            selected = selected_cells.to(device=means.device, dtype=torch.long)
            if len(selected) != refinements or len(selected.unique()) != refinements:
                raise ValueError("Selected cells must be distinct and match the budget")
            if bool(((selected < 0) | (selected >= cells)).any()):
                raise ValueError("Selected cells out of range")
            demand = means.new_zeros(cells)
        elif mode == "utility":
            if refinements and photo_gradients is None:
                raise ValueError("Utility refinement needs signed photo gradients")
            demand = means.new_zeros(cells)
            if refinements:
                # This is the exact gradient energy in omitted child Haar
                # directions for a constant RGB residual. It is an allocation
                # proxy, not measured loss reduction or a Hessian estimate.
                child_gradient = means.new_zeros(cells*8, 3)
                child_gradient.index_add_(0, ids*8+children, photo_gradients)
                detail_gradient = torch.einsum("ch,pcd->phd", self.haar,
                                               child_gradient.reshape(cells, 8, 3))
                demand = detail_gradient.square().sum(dim=(1, 2))
            selected = eligible[torch.topk(demand[eligible], refinements).indices]
        elif mode == "random":
            permutation = torch.randperm(len(eligible), generator=torch.Generator().manual_seed(seed))[:refinements].to(means.device)
            selected = eligible[permutation]
            demand = means.new_zeros(cells)
        else:
            raise ValueError(mode)
        self.register_buffer("selected_cells", selected)
        self.register_buffer("demand", demand)
        slots = torch.full((cells,), -1, device=means.device, dtype=torch.long)
        slots[selected] = torch.arange(refinements, device=means.device)
        points = torch.where(slots[ids] >= 0)[0]
        self.register_buffer("detail_points", points)
        self.register_buffer("detail_slots", slots[ids[points]])
        self.coefficients = torch.nn.Parameter(means.new_zeros(cells + 7*refinements, 4, 3))

    def effective_coefficients(self):
        cells = self.resolution**3
        if cells == 1 and not len(self.selected_cells):
            # ExpandBackward uses a parallel sum. Indexing every Gaussian
            # into cell zero instead causes millions of contended atomics.
            return self.coefficients.expand(len(self.cell_ids), -1, -1)
        coarse = self.coefficients[:cells][self.cell_ids]
        if not len(self.selected_cells):
            return coarse
        detail = self.coefficients[cells:].reshape(-1, 7, 4, 3)
        child_table = torch.einsum("ch,phdk->pcdk", self.haar, detail)
        return coarse.index_add(0, self.detail_points,
            child_table[self.detail_slots, self.child_ids[self.detail_points]])

    def bounded(self, value):
        return self.epsilon * value.tanh()

    def export(self):
        # Point identities can be rebuilt from the immutable base geometry;
        # avoid counting a redundant per-Gaussian mapping as learned capacity.
        return {"kind": "spatial_haar", "resolution": self.resolution,
                "bounds": self.bounds.cpu(), "selected_cells": self.selected_cells.cpu(),
                "coefficients": self.coefficients.detach().cpu(), "epsilon": self.epsilon}

    @classmethod
    def from_export(cls, means, state):
        if state["kind"] != "spatial_haar":
            raise ValueError("Unknown bank format")
        bank = cls(means, resolution=state["resolution"],
                   refinements=len(state["selected_cells"]), epsilon=state["epsilon"],
                   bounds=state["bounds"].to(means), selected_cells=state["selected_cells"])
        with torch.no_grad():
            bank.coefficients.copy_(state["coefficients"].to(means))
        return bank
