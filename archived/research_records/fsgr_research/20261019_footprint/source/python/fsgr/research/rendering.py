"""A single visibility-preserving render for a frozen base and appearance bank."""
from __future__ import annotations

import torch


class FrozenRenderer(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        if model.config.camera_optimizer.mode != "off" or model.config.use_bilateral_grid:
            raise ValueError("Pilot requires fixed cameras and no bilateral grid")
        for key in ("means", "quats"):
            self.register_buffer(key, model.gauss_params[key].detach())
        self.register_buffer("scales", model.scales.detach().exp())
        self.register_buffer("opacities", model.opacities.detach().sigmoid().squeeze(-1))
        self.register_buffer("sh", torch.cat([model.features_dc[:, None], model.features_rest], dim=1).detach())
        self.register_buffer("background", model.background_color.detach().clone())
        self.degree = model.config.sh_degree
        self.mode = model.config.rasterize_mode

    def colors(self, camera, bank=None, dense_delta=None):
        from gsplat.cuda._wrapper import spherical_harmonics
        dirs = self.means - camera.camera_to_worlds[0, :3, 3]
        with torch.no_grad():
            base = (spherical_harmonics(self.degree, dirs, self.sh) + .5).clamp_min(0)
        if dense_delta is not None:
            return (base + dense_delta).clamp_min(0)
        if bank is None:
            return base
        coefficients = bank.effective_coefficients() if hasattr(bank, "effective_coefficients") else bank.coefficients
        delta = bank.bounded(spherical_harmonics(getattr(bank, "degree", 1), dirs[bank.indices], coefficients))
        if getattr(bank, "all_gaussians", False):
            return (base + delta).clamp_min(0)
        return base.index_add(0, bank.indices, delta).clamp_min(0)

    def geometry(self):
        return self.means, self.quats, self.scales, self.opacities

    def forward(self, camera, bank=None, dense_delta=None):
        from gsplat import rasterization
        from nerfstudio.models.splatfacto import get_viewmat
        colors = self.colors(camera, bank, dense_delta)
        means, quats, scales, opacities = self.geometry()
        render, alpha, _ = rasterization(means=means, quats=quats, scales=scales,
            opacities=opacities, colors=colors, viewmats=get_viewmat(camera.camera_to_worlds),
            Ks=camera.get_intrinsics_matrices().to(self.means.device), width=int(camera.width.item()), height=int(camera.height.item()),
            packed=False, near_plane=.01, far_plane=1e10, render_mode="RGB+ED", sh_degree=None,
            sparse_grad=False, absgrad=False, rasterize_mode=self.mode)
        return (render[..., :3] + (1-alpha)*self.background).clamp(0, 1)[0]
