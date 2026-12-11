####
# Copyright (c) 2010-2024, InterDigital All rights reserved.
# 
# Redistribution and use in source and binary forms, with or without modification,
# are permitted provided that the following conditions are met:
# * Redistributions of source code must retain the above copyright notice,
#   this list of conditions and the following disclaimer.
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation and/or
#   other materials provided with the distribution.
# * Neither the name of ISO/IEC nor the names of the Project where this contribution had been made
#   may be used to endorse or promote products derived from this software
#   without specific prior written permission.
# 
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS
# OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
# MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL
# THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
# GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
# ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
# OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE
####

from dataclasses import dataclass
from typing import Any, Dict, Tuple, Union

import torch
from fused_ssim import FusedSSIMMap

from gsplat.strategy.base import Strategy
from gsplat.strategy.ops import duplicate, remove, split
from gsplat.rendering import rasterization

@dataclass
class CAFeDensification(Strategy):
    """    
    The strategy will:

    - Re-distribute the per-pixel error and high-frequency information to each gaussian propotionally to their contribution to the pixel
    - Track the densification score across all views
    - Periodically clone GSs with high densification score and low scale
    - Periodically split GSs with high densification score and high scale
    - Periodically prune GSs with low opacity.

    Args:
        prune_opa_threshold (float): GSs with opacity below this value will be pruned. Default is 0.005.
        split_scale_threshold (float): GSs with 3d scale (normalized by scene_scale) below this
          value will be duplicated. Above will be split. Default is 0.01.
        prune_scale_threshold (float): GSs with 3d scale (normalized by scene_scale) above this
          value will be pruned. Default is 0.1.
        refine_start_iter (int): Start refining GSs after this iteration. Default is 500.
        refine_stop_iter (int): Stop refining GSs after this iteration. Default is 15_000.
        start_scale_pruning (int): Start pruning GSs based on scale after this iteration. Default is 3000.
        densify_every (int): Densify GSs every this steps. Default is 100.
        revised_opacity (bool) : Whether to use revised opacity formulation
          from Bulo et al. (arXiv:2404.06109). Default is False.
        verbose (bool): Whether to print verbose information. Default is False.
        
        densification_score_threshold (float) : GSs with densification score higher than this
          threshold will be densified (tau). Default is 50.0.
        use_high_frequency_info (bool) : Whether use frequency guidance from training image in 
          densification score computation. Default is True.
        use_high_frequency_compare (bool) : Whether use frequency-gap guidance from both training
          and rendered images. If used, use_high_frequency_info must also be True. Default is True.
        high_frequency_weight (float) : Weight for the frequency guidance component in
          densification score. Default is 0.1.
        smooth_reduction_value (float) : Opacity decrease for each GSs at each iteration from
          Bulo et al. (arXiv:2404.06109). Default is 0.001.

    Examples:

        >>> from gsplat import rasterization
        >>> from cafe_densification_strategy import CAFeDensification
        >>> params: Dict[str, torch.nn.Parameter] | torch.nn.ParameterDict = ...
        >>> optimizers: Dict[str, torch.optim.Optimizer] = ...
        >>> strategy = CAFeDensification()
        >>> strategy.check_sanity(params, optimizers)
        >>> strategy_state = strategy.initialize_state()
        >>> for step in range(1000):
        ...     render_image, render_alpha, info = rasterization(...)
        ...     strategy.step_pre_backward(params, optimizers, strategy_state, step, info)
        ...     loss = ...
        ...     loss.backward()
        ...     strategy.step_post_backward(params, optimizers, strategy_state, step, info)

    """

    prune_opa_threshold: float = 0.005
    split_scale_threshold: float = 0.01
    prune_scale_threshold: float = 0.1
    refine_start_iter: int = 500
    refine_stop_iter: int = 15_000
    start_scale_pruning: int = 3000
    densify_every: int = 100
    revised_opacity: bool = False
    verbose: bool = False
    
    densification_score_threshold : float = 50.0
    use_high_frequency_info: bool = True
    use_high_frequency_compare: bool = True
    high_frequency_weight: float = 0.1
    smooth_reduction_value: float = 0.001

    def initialize_state(self, 
                         params : Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
                         optimizers: Dict[str, torch.optim.Optimizer],
                         scene_scale: float = 1.0) -> Dict[str, Any]:
        """Initialize and return the running state for this strategy.

        The returned state should be passed to the `step_pre_backward()` and
        `step_post_backward()` functions.
        """
        # Postpone the initialization of the state to the first step so that we can
        # put them on the correct device.
        # - densification_score: running max of the per-gaussian densification score across views.
        # - count: running accum of how many times each GS is visible.
        state = {"densification_score": None, "count": None, "scene_scale": scene_scale}
        
        # Add a new scalar to each primitive initialize to zero
        N = params["means"].shape[0]
        params["error"] = torch.nn.Parameter(torch.zeros(N,1, device=params["means"].device), requires_grad=False)
        # We do not add optimizer for the error since we will not update it
        # Well I need to add one anyway since it's requiered foir gsplat 140
        optimizers["error"] = (torch.optim.Adam)(
            [{"params": params["error"], "lr": 0, "name": "error"}]
        )
        return state

    def check_sanity(
        self,
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        optimizers: Dict[str, torch.optim.Optimizer],
    ):
        """Sanity check for the parameters and optimizers.

        Check if:
            * `params` and `optimizers` have the same keys.
            * Each optimizer has exactly one param_group, corresponding to each parameter.
            * The following keys are present: {"means", "scales", "quats", "opacities"}.

        Raises:
            AssertionError: If any of the above conditions is not met.

        .. note::
            It is not required but highly recommended for the user to call this function
            after initializing the strategy to ensure the convention of the parameters
            and optimizers is as expected.
        """

        super().check_sanity(params, optimizers)
        # The following keys are required for this strategy.
        for key in ["means", "scales", "quats", "opacities"]:
            assert key in params, f"{key} is required in params but missing."

    def step_pre_backward(
        self,
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        optimizers: Dict[str, torch.optim.Optimizer],
        state: Dict[str, Any],
        step: int,
        info: Dict[str, Any],
    ):
        """Callback function to be executed before the `loss.backward()` call."""
        if params["error"].grad != None :
            params["error"].grad.zero_()
        
    def step_post_backward(
        self,
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        optimizers: Dict[str, torch.optim.Optimizer],
        state: Dict[str, Any],
        step: int,
        info: Dict[str, Any],
        render_color : torch.Tensor,
        pixels_gt : torch.Tensor,
        camtoworlds: torch.Tensor,
        Ks: torch.Tensor,
        width: int,
        height: int,
    ):
        """Callback function to be executed after the `loss.backward()` call.

        Args:
            render_color (torch.Tensor): Rendered color image from rasterization. Shape: (B, H, W, C).
            pixels_gt (torch.Tensor): Ground-truth image. Shape: (B, H, W, C).
            camtoworlds (torch.Tensor): Camera-to-world transform matrices. Shape: (B, 4, 4).
            Ks (torch.Tensor): Camera intrinsic matrices. Shape: (B, 3, 3).
            width (int): Image width in pixels.
            height (int): Image height in pixels.
        """
        if step >= self.refine_stop_iter:
            return

        # Update state
        self._update_state(params=params,
                           state=state,
                           info=info,
                           render_color=render_color,
                           pixels_gt=pixels_gt,
                           camtoworlds=camtoworlds,
                           Ks=Ks,
                           width=width,
                           height=height,
                           optimizers=optimizers
                           )

        if (
            step > self.refine_start_iter
            and step % self.densify_every == 0
        ):
            
            # grow GSs
            n_dupli, n_split = self._grow_gs(params, optimizers, state, step)
            if self.verbose:
                print(
                    f"Step {step}: {n_dupli} GSs duplicated, {n_split} GSs split. "
                    f"Now having {len(params['means'])} GSs."
                )

            # prune GSs
            n_prune = self._prune_gs(params, optimizers, state, step)
            if self.verbose:
                print(
                    f"Step {step}: {n_prune} GSs pruned. "
                    f"Now having {len(params['means'])} GSs."
                )
                          
            # reset running stats
            state["densification_score"].zero_()
            state["count"].zero_()
            torch.cuda.empty_cache()

        with torch.no_grad() :
            params["opacities"].sub_(self.smooth_reduction_value)

    def _update_state(
        self,
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        state: Dict[str, Any],
        info: Dict[str, Any],
        render_color : torch.Tensor,
        pixels_gt : torch.Tensor,
        camtoworlds: torch.Tensor,
        Ks: torch.Tensor,
        width: int,
        height: int,
        optimizers: Dict[str, torch.optim.Optimizer],
    ):
        for key in [
            "radii"
        ]:
            assert key in info, f"{key} is required but missing."

        # initialize state on the first run
        n_gaussian = len(list(params.values())[0])
        
        if state["densification_score"] is None:
            state["densification_score"] = torch.zeros(n_gaussian, device=params["means"].device)
        if state["count"] is None:
            state["count"] = torch.zeros(n_gaussian, device=params["means"].device)
            
        # Compute per gaussian score
        per_gaussian_densification_score = compute_per_gaussian_score(
            params=params,
            render_color=render_color,
            pixels_gt=pixels_gt,
            camtoworlds=camtoworlds,
            Ks=Ks,
            width=width,
            height=height,
            optimizers=optimizers,
            use_high_frequency_info=self.use_high_frequency_info,
            high_frequency_weight=self.high_frequency_weight,
            use_high_frequency_compare=self.use_high_frequency_compare
        ).flatten()
        
        state["densification_score"] = torch.max(state["densification_score"], per_gaussian_densification_score)

        is_visible = info["radii"] > 0.0        # [C, N]   Mark as True primitives that are visible
        visible_gs_ids = torch.where(is_visible)[1]  # [nnz]    Collect ids of visible gaussians
        state["count"].index_add_(
            0, visible_gs_ids, torch.ones_like(visible_gs_ids, dtype=torch.float32)
        )

    @torch.no_grad()
    def _grow_gs(
        self,
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        optimizers: Dict[str, torch.optim.Optimizer],
        state: Dict[str, Any],
        step: int,
    ) -> Tuple[int, int]:
        
        max_densification_score: torch.Tensor = state["densification_score"]
        device = max_densification_score.device

        # Mark gaussians candidates for densification
        is_score_high = max_densification_score > self.densification_score_threshold

        # Mark gaussians small enough for cloning
        is_small = (
            torch.exp(params["scales"]).max(dim=-1).values
            <= self.split_scale_threshold * state["scene_scale"]
        )
        # Mark gaussians candidate for cloning (score + small)
        is_dupli = is_score_high & is_small
        n_dupli = is_dupli.sum().item()

        # Mark gaussians large enough for splitting
        is_large = ~is_small
        # Mark gaussians candidate for splitting (score + large)
        is_split = is_score_high & is_large
        n_split = is_split.sum().item()

        # Perform cloning
        if n_dupli > 0:
            duplicate(params=params, optimizers=optimizers, state=state, mask=is_dupli)

        # correct is_split shape with new gaussians
        # new gaussians are ot candidate for splitting (0)
        is_split = torch.cat(
            [
                is_split,
                torch.zeros(n_dupli, dtype=torch.bool, device=device),
            ]
        )

        # Perform splitting
        if n_split > 0:
            split(
                params=params,
                optimizers=optimizers,
                state=state,
                mask=is_split,
                revised_opacity=self.revised_opacity,
            )
        return n_dupli, n_split

    @torch.no_grad()
    def _prune_gs(
        self,
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        optimizers: Dict[str, torch.optim.Optimizer],
        state: Dict[str, Any],
        step: int,
    ) -> int:
        # Mark primitive candidate for pruning (low opacity)
        is_prune = torch.sigmoid(params["opacities"].flatten()) < self.prune_opa_threshold
        
        # Do not perform scale pruning before at least one hard reset
        if step > self.start_scale_pruning:
            # Mark gaussians candidate for pruning (large)
            is_too_big = (
                torch.exp(params["scales"]).max(dim=-1).values
                > self.prune_scale_threshold * state["scene_scale"]
            )
              
            # Combine opacity and scale mark
            is_prune = is_prune | is_too_big

        n_prune = is_prune.sum().item()
        
        # Perform removal
        if n_prune > 0:
            remove(params=params, optimizers=optimizers, state=state, mask=is_prune)

        return n_prune


def srgb_to_linear(img: torch.Tensor) -> torch.Tensor:
    # img in [0,1], shape (B,C,H,W)
    SRGB_ALPHA = 0.055
    return torch.where(
        img <= 0.04045,
        img / 12.92,
        ((img + SRGB_ALPHA) / (1 + SRGB_ALPHA)) ** 2.4
    )

def normalize_tensor_shared(x_ref: torch.Tensor, x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Per-image, shared scaling: use x_ref's min/max to normalize both x_ref and x.
    Shapes: (B,1,H,W)
    """
    B = x_ref.shape[0]
    ref_flat = x_ref.view(B, -1)
    lo = ref_flat.min(dim=1, keepdim=True).values
    hi = ref_flat.max(dim=1, keepdim=True).values
    scale = (hi - lo + eps)
    # reshape to broadcast
    lo = lo.view(B, 1, 1, 1)
    scale = scale.view(B, 1, 1, 1)
    return (x - lo) / scale


def initialize(
    params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
    optimizers: Dict[str, torch.optim.Optimizer]
) :
    N = params["means"].shape[0]
    params["error"] = torch.nn.Parameter(
        torch.zeros(N,1, device=params["means"].device)
        , requires_grad=False
    )
    # We do not add optimizer for the error since we will not update it
    # Well I need to add one anyway (lr zero) since it's requiered for gsplat 140
    optimizers["error"] = (torch.optim.Adam)(
        [{"params": params["error"], "lr": 0, "name": "error"}]
    )

def laplacian_of_gaussian_filtering(
    image: torch.Tensor, # (B, C, H, W)
    kernel_size: int = 5,
    sigma: float = 1.0
) -> torch.Tensor:
    # Create Gaussian kernel
    def get_gaussian_kernel(kernel_size: int , sigma: float, device: torch.device):
        coords = torch.arange(kernel_size, dtype=torch.float32, device=device) - kernel_size // 2
        grid = coords.repeat(kernel_size).view(kernel_size, kernel_size)
        x = grid
        y = grid.t()
        kernel = torch.exp(-(x**2 + y**2) / (2 * sigma**2))
        kernel /= kernel.sum()
        return kernel
    
    device: torch.device = image.device
    gaussian_kernel = get_gaussian_kernel(
        kernel_size=kernel_size,
        sigma=sigma,
        device=device
    ).unsqueeze(0).unsqueeze(0) # (1, 1, k, k)
    
    # Apply gaussian blur to each channel
    blurred = []
    for c in range(image.shape[1]):
        channel = image[:, c:c+1, :, :]
        blurred_channel = torch.nn.functional.conv2d(channel, gaussian_kernel, padding=kernel_size // 2)
        blurred.append(blurred_channel)
    blurred_image = torch.cat(blurred, dim=1)
    
    laplacian_kernel = torch.tensor(
    [[0, 1, 0],
        [1, -4, 1],
        [0, 1, 0]], dtype=torch.float32, device=image.device
    ).unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, 3, 3)

    filtered = []
    for c in range(image.shape[1]):
        channel = blurred_image[:, c:c+1, :, :]
        filtered_channel = torch.nn.functional.conv2d(channel, laplacian_kernel, padding=1)
        filtered.append(filtered_channel)
    log = torch.cat(filtered, dim=1)
    
    return torch.linalg.vector_norm(log, dim=1, keepdim=True) # (B, 1, H, W)

def normalize_tensor(
    tensor : torch.Tensor
) -> torch.Tensor :
    tensor_min = tensor.min()
    tensor_max = tensor.max()
    return (tensor - tensor_min)/(tensor_max - tensor_min)
    
def compute_per_gaussian_score(
    use_high_frequency_info : bool,
    high_frequency_weight : float,
    render_color: torch.Tensor,
    pixels_gt: torch.Tensor,
    params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
    camtoworlds: torch.Tensor,
    Ks: torch.Tensor,
    width: int,
    height: int,
    optimizers: Dict[str, torch.optim.Optimizer],
    use_high_frequency_compare : bool
) -> torch.Tensor:
    
    if "error" not in params :
        initialize(params=params, optimizers=optimizers)
        
    # Detach for SSIM
    render_color_no_grad = render_color.detach().clone()

    # Compute SSIM loss map (1 - SSIM)
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    ssim_map = 1.0 - FusedSSIMMap.apply(
        C1, C2,
        render_color_no_grad.permute(0, 3, 1, 2),
        pixels_gt.permute(0, 3, 1, 2),
        "same", False
    )
    ssim_loss_map = ssim_map.mean(dim=1, keepdim=True)  # (B,1,H,W)

    # Prepare parameters for contribution rendering
    means_no_grad = params["means"].detach().clone()
    quats_no_grad = params["quats"].detach().clone()
    scales_no_grad = params["scales"].detach().clone()
    opacities_no_grad = params["opacities"].detach().clone()
    params["error"].requires_grad = True

    # Render contribution image (sum of e * transmittance)
    rendered_contributions, _, _ = rasterization(
        means=means_no_grad,
        quats=quats_no_grad,
        scales=torch.exp(scales_no_grad),
        opacities=torch.sigmoid(opacities_no_grad),
        colors=params["error"],
        viewmats=torch.linalg.inv(camtoworlds),
        Ks=Ks,
        width=width,
        height=height,
        packed=False,
        absgrad=False,
        sparse_grad=False,
        rasterize_mode='classic',
        distributed=False,
        camera_model="pinhole",
    )
    permuted_contributions = rendered_contributions.permute(0, 3, 1, 2)  # (B,1,H,W)

    if not use_high_frequency_info:
        # Pure error guidance (Bulo et al.)
        score_backprop_loss = (ssim_loss_map * permuted_contributions).sum()
        score_backprop_loss.backward(retain_graph=True)

    else:
        # ---- Frequency guidance (linear RGB, shared normalization, weighted, clamped) ----
        gt_lin = srgb_to_linear(pixels_gt.permute(0, 3, 1, 2).contiguous())
        render_lin = srgb_to_linear(render_color_no_grad.permute(0, 3, 1, 2).contiguous())

        hf_gt_raw = laplacian_of_gaussian_filtering(image=gt_lin)            # (B,1,H,W)
        if use_high_frequency_compare: # CAFe-GS
            hf_render_raw = laplacian_of_gaussian_filtering(image=render_lin)
            # normalize BOTH with GT stats to keep a meaningful "gap"
            hf_gt_norm = normalize_tensor_shared(hf_gt_raw, hf_gt_raw)
            hf_render_norm = normalize_tensor_shared(hf_gt_raw, hf_render_raw)
            # weighted, centered around 1
            hf_modulation = 1.0 + high_frequency_weight * (hf_gt_norm - hf_render_norm)
        else: # CAFe-GS using only high-frequency info of input image (Fig. 3)
            hf_gt_norm = normalize_tensor_shared(hf_gt_raw, hf_gt_raw)
            hf_modulation = 1.0 + high_frequency_weight * hf_gt_norm

        # keep modulation gentle
        hf_modulation = torch.clamp(hf_modulation, 0.8, 1.2)

        score_backprop_loss = (ssim_loss_map * hf_modulation * permuted_contributions).sum()
        score_backprop_loss.backward(retain_graph=True)

    # Per-Gaussian error = dL/d(color_g)
    per_gaussian_error = params["error"].grad.clone()
    optimizers["error"].zero_grad(set_to_none=False)

    return per_gaussian_error
