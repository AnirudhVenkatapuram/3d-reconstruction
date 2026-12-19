"""Isolated clone-opacity component port, not full Revised Densification."""
def corrected_duplicate(original, *, params, optimizers, state, mask):
    import torch
    with torch.no_grad():
        indices = torch.where(mask)[0]
        before = torch.sigmoid(params['opacities'][indices]).clone()
        # Stable evaluation of 1 - sqrt(1-alpha), with no RNG consumption.
        corrected = before / (1.0 + torch.sqrt(1.0 - before))
        params['opacities'].data[indices] = torch.logit(corrected)
        original(params=params, optimizers=optimizers, state=state, mask=mask)
        after = torch.sigmoid(params['opacities'][indices])
        if not torch.allclose(1.0 - (1.0-after)**2, before, atol=2e-7, rtol=2e-6):
            raise RuntimeError('clone opacity center-weight invariant failed')
    return len(indices)
