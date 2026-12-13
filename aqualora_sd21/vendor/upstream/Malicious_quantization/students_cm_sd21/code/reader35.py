"""Structure32 verifier built on SD3.5 Medium itself (replaces the frozen SD2.1 reader).

Same construction as the SD2.1 verifier, with SD3.5 in place of SD2.1:
    input      SD3.5 VAE posterior mean of the RGB image, (mu - shift_factor) * scaling_factor, FP32
    features   clean SD3.5 MMDiT at timestep 0, prompt-conditioned (encode_prompt, max_sequence_length 256);
               token mean of the image stream after the middle block (12 of 24)  -> 1536 dims
               (SD2.1: spatial mean of the UNet mid-block output at t = 0)
    carrier    PCA on the 5000 clean SD3.5 train images; the 32 most VAE-cycle-stable PCs among 8..64,
               key seed 0 (semantic_carrier.save_carrier, unchanged)
    threshold  1% FPR on 5000 clean SD3.5 calibration images (report.calibrate, comparison >=);
               sigma = pstdev of those scores; target T = threshold + kappa * sigma, kappa = 1
"""
import torch
from torch.utils.checkpoint import checkpoint

MID = 12
FEATURE = f'token mean of the image stream after MMDiT block {MID} of 24, timestep 0, FP32'


def check_finite(x, what):
    if not torch.isfinite(x).all():
        raise ValueError(f'nonfinite {what}')


class Cond:
    """Prompt conditioning (sequence, pooled); indexes like a tensor so callers can mask or slice it."""
    def __init__(self, pe, pp):
        self.pe, self.pp = pe, pp

    def __getitem__(self, index):
        return Cond(self.pe[index], self.pp[index])

    def __len__(self):
        return len(self.pe)


class Reader35:
    """Frozen parameters; gradients flow to the image/latent input (same interface as SemanticExtractor)."""
    def __init__(self, pipe, vae, net):
        self.pipe, self.vae, self.net = pipe, vae, net
        for m in (vae, net):
            m.eval().requires_grad_(False)
        if next(net.parameters()).dtype != torch.float32 or next(vae.parameters()).dtype != torch.float32:
            raise RuntimeError('reader must run in FP32')
        self.feature_dim = None

    def text(self, prompts):
        with torch.no_grad():
            pe, _, pp, _ = self.pipe.encode_prompt(prompt=list(prompts), prompt_2=None, prompt_3=None, device='cuda',
                                                   do_classifier_free_guidance=False, max_sequence_length=256)
        return Cond(pe.float(), pp.float())

    def image_latent(self, images):
        images = images.to(device='cuda', dtype=torch.float32)
        check_finite(images, 'image')
        return (self.vae.encode(images).latent_dist.mean - self.vae.config.shift_factor) * self.vae.config.scaling_factor

    def encode_image(self, images, prompts):
        return self.encode_latent(self.image_latent(images), prompts)

    def encode_latent(self, latents, prompts=None, text_hidden=None):
        cond = self.text(prompts) if text_hidden is None else text_hidden
        check_finite(latents, 'latent')
        net = self.net
        grad = torch.is_grad_enabled() and latents.requires_grad
        h = net.pos_embed(latents.float())
        temb = net.time_text_embed(torch.zeros(len(latents), device=latents.device), cond.pp.float())
        e = net.context_embedder(cond.pe.float())
        for block in net.transformer_blocks[:MID]:
            if grad:
                e, h = checkpoint(block, h, e, temb, None, use_reentrant=False)
            else:
                e, h = block(hidden_states=h, encoder_hidden_states=e, temb=temb, joint_attention_kwargs=None)
        features = h.float().mean(1)
        if self.feature_dim is None:
            self.feature_dim = features.shape[1]
        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise RuntimeError('feature dimension changed')
        check_finite(features, 'features')
        return features

    def cycle(self, latents):
        if torch.is_grad_enabled() and latents.requires_grad:
            return checkpoint(self._cycle, latents, use_reentrant=False)
        return self._cycle(latents)

    def _cycle(self, latents):
        image = self.vae.decode(latents.float() / self.vae.config.scaling_factor + self.vae.config.shift_factor).sample
        check_finite(image, 'cycle image')
        return self.image_latent(image.clamp(-1, 1))


@torch.no_grad()
def hook_parity(reader, latents, cond):
    """The truncated forward must equal the full transformer's image stream after block MID (forward hook)."""
    captured = []
    handle = reader.net.transformer_blocks[MID - 1].register_forward_hook(lambda m, a, out: captured.append(out[1]))
    try:
        reader.net(hidden_states=latents, encoder_hidden_states=cond.pe, pooled_projections=cond.pp,
                   timestep=torch.zeros(len(latents), device='cuda'), return_dict=False)
    finally:
        handle.remove()
    expected = captured[0].float().mean(1)
    actual = reader.encode_latent(latents, text_hidden=cond)
    return float((actual - expected).abs().max()), float(expected.abs().max())
