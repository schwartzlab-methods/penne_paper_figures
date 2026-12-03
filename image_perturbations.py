"""Image perturbation baselines for PCM/H&E gene expression interpretability."""

from __future__ import annotations

import torch

VALID_PERTURBATION_MODES: tuple[str, ...] = (
    "none",
    "global_pixel",
    "within_pixel",
    "phase_random",
    "hist_match",
    "row_col",
)


def _is_grayscale_replicated(x: torch.Tensor, atol: float = 1e-6) -> bool:
    """Return True when a 3-channel (B, 3, H, W) tensor has identical channels."""
    if x.shape[1] != 3:
        return False
    return bool(
        torch.allclose(x[:, 0], x[:, 1], atol=atol)
        and torch.allclose(x[:, 0], x[:, 2], atol=atol)
    )


def compute_dataset_pixel_reference(
    dataset,
    max_pixels_per_image: int = 65536,
    n_quantiles: int = 4096,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute dataset-wide pixel pool and mean quantile curves from a validation dataset.

    Args:
        dataset: Indexable PyTorch dataset yielding `img` or `(img, labels)`.
        max_pixels_per_image: Maximum pixels sampled per image for `reference_pool`.
        n_quantiles: Number of quantile bins for `reference_quantiles`.
        seed: Random seed for reproducible pixel subsampling.

    Returns:
        (reference_pool, reference_quantiles):
            reference_pool: Float32 CPU tensor of shape `(M, C)`.
            reference_quantiles: Float32 CPU tensor of shape `(C, n_quantiles)`.
    """
    n_items = len(dataset)
    if n_items == 0:
        raise ValueError("Cannot compute pixel reference from an empty dataset.")

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    total_cap = 2_000_000
    per_img_cap = min(int(max_pixels_per_image), max(1024, total_cap // max(n_items, 1)))

    pool_chunks: list[torch.Tensor] = []
    quantile_sum: torch.Tensor | None = None
    expected_channels: int | None = None

    for idx in range(n_items):
        item = dataset[idx]
        x = item[0] if isinstance(item, (tuple, list)) else item
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x)
        if x.ndim == 3:
            x = x.unsqueeze(0)
        if x.ndim != 4:
            raise ValueError(f"Expected 3D or 4D image tensor from dataset, got shape {tuple(x.shape)}.")

        x_cpu = x.detach().to(device="cpu", dtype=torch.float32)
        b, c, h, w = x_cpu.shape
        if expected_channels is None:
            expected_channels = c
            quantile_sum = torch.zeros((c, n_quantiles), dtype=torch.float32)
        elif c != expected_channels:
            raise ValueError(f"Inconsistent channel count in dataset: expected {expected_channels}, got {c}.")

        # Flatten (B, H, W, C) -> (B*H*W, C) so grayscale R==G==B triplets stay paired.
        pixels = x_cpu.permute(0, 2, 3, 1).reshape(-1, c)
        n_pix = pixels.shape[0]
        if n_pix <= per_img_cap:
            pool_chunks.append(pixels.clone())
        else:
            sample_idx = torch.randint(0, n_pix, (per_img_cap,), generator=gen)
            pool_chunks.append(pixels[sample_idx])

        # Compute sorted quantiles per channel and accumulate across images.
        is_gray = _is_grayscale_replicated(x_cpu)
        channels_to_compute = [0] if is_gray else list(range(c))
        q_pos = torch.linspace(0.0, float(n_pix - 1), n_quantiles, dtype=torch.float32)
        q_lo = q_pos.floor().long()
        q_hi = (q_lo + 1).clamp_max(n_pix - 1)
        q_w = q_pos - q_lo

        img_quantiles = torch.empty((c, n_quantiles), dtype=torch.float32)
        for ch in channels_to_compute:
            vals_sorted, _ = torch.sort(x_cpu[:, ch].reshape(-1))
            q_curve = vals_sorted[q_lo] * (1.0 - q_w) + vals_sorted[q_hi] * q_w
            img_quantiles[ch] = q_curve
        if is_gray:
            for ch in range(1, c):
                img_quantiles[ch] = img_quantiles[0]

        assert quantile_sum is not None
        quantile_sum += img_quantiles

    reference_pool = torch.cat(pool_chunks, dim=0).contiguous()
    if reference_pool.shape[0] > total_cap:
        keep_idx = torch.randint(0, reference_pool.shape[0], (total_cap,), generator=gen)
        reference_pool = reference_pool[keep_idx].contiguous()

    assert quantile_sum is not None
    reference_quantiles = (quantile_sum / float(n_items)).contiguous()
    return reference_pool, reference_quantiles


def apply_image_perturbation(
    x: torch.Tensor,
    mode: str = "none",
    seed: int = 42,
    reference_pool: torch.Tensor | None = None,
    reference_quantiles: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply a spatial or intensity perturbation to an image batch `(B, C, H, W)`.

    Args:
        x: Input tensor of shape `(B, C, H, W)` (or `(C, H, W)`).
        mode: One of `VALID_PERTURBATION_MODES`.
        seed: Deterministic seed controlling the perturbation RNG.
        reference_pool: `(M, C)` tensor required for `mode="global_pixel"`.
        reference_quantiles: `(C, Q)` tensor required for `mode="hist_match"`.

    Returns:
        Perturbed tensor matching `x`'s shape, device, and dtype.
    """
    if mode not in VALID_PERTURBATION_MODES:
        raise ValueError(f"Unknown perturbation mode {mode!r}; expected one of {VALID_PERTURBATION_MODES}.")
    if mode == "none":
        return x

    squeezed_input = x.ndim == 3
    if squeezed_input:
        x_in = x.unsqueeze(0)
    elif x.ndim == 4:
        x_in = x
    else:
        raise ValueError(f"Expected 3D or 4D image tensor, got shape {tuple(x.shape)}.")

    b, c, h, w = x_in.shape
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    if mode == "row_col":
        perm_h = torch.randperm(h, generator=gen).to(x_in.device)
        perm_w = torch.randperm(w, generator=gen).to(x_in.device)
        out = x_in[:, :, perm_h, :][:, :, :, perm_w].contiguous()

    elif mode == "within_pixel":
        n_pos = b * h * w
        perm = torch.randperm(n_pos, generator=gen).to(x_in.device)
        x_flat = x_in.permute(1, 0, 2, 3).reshape(c, n_pos)
        out = x_flat[:, perm].reshape(c, b, h, w).permute(1, 0, 2, 3).contiguous()

    elif mode == "global_pixel":
        if reference_pool is None:
            raise ValueError("`reference_pool` is required for mode='global_pixel'.")
        if reference_pool.ndim != 2 or reference_pool.shape[1] != c:
            raise ValueError(
                f"Expected reference_pool shape (M, {c}), got {tuple(reference_pool.shape)}."
            )
        n_pos = b * h * w
        idx = torch.randint(0, reference_pool.shape[0], (n_pos,), generator=gen)
        sampled = reference_pool[idx].reshape(b, h, w, c).permute(0, 3, 1, 2)
        out = sampled.to(device=x_in.device, dtype=x_in.dtype).contiguous()

    elif mode == "phase_random":
        # Shared 1-channel random Hermitian-symmetric unit phase preserves R==G==B and DC mean.
        noise = torch.randn((b, 1, h, w), generator=gen, dtype=torch.float32).to(x_in.device)
        x_f = x_in.float()
        x_fft = torch.fft.rfft2(x_f, dim=(-2, -1))
        n_fft = torch.fft.rfft2(noise, dim=(-2, -1))
        rand_unit = n_fft / n_fft.abs().clamp_min(1e-12)
        y_fft = x_fft.abs() * rand_unit
        y_fft[..., 0, 0] = x_fft[..., 0, 0]
        out_f = torch.fft.irfft2(y_fft, s=(h, w), dim=(-2, -1))

        x_min = float(x_f.min().item())
        x_max = float(x_f.max().item())
        if x_min >= -1e-5 and x_max <= 1.0 + 1e-5:
            out_f = out_f.clamp(0.0, 1.0)
        else:
            out_f = out_f.clamp(x_min, x_max)
        out = out_f.to(dtype=x_in.dtype).contiguous()

    elif mode == "hist_match":
        if reference_quantiles is None:
            raise ValueError("`reference_quantiles` is required for mode='hist_match'.")
        if reference_quantiles.ndim != 2 or reference_quantiles.shape[0] != c:
            raise ValueError(
                f"Expected reference_quantiles shape ({c}, Q), got {tuple(reference_quantiles.shape)}."
            )
        ref_q = reference_quantiles.to(device=x_in.device, dtype=torch.float32)
        n_q = ref_q.shape[1]
        x_f = x_in.float()
        n_pos = b * h * w
        pos = torch.linspace(0.0, float(n_q - 1), n_pos, device=x_in.device, dtype=torch.float32)
        idx_lo = pos.floor().long()
        idx_hi = (idx_lo + 1).clamp_max(n_q - 1)
        weight = pos - idx_lo

        is_gray = _is_grayscale_replicated(x_f)
        channels = [0] if is_gray else list(range(c))
        out_f = torch.empty_like(x_f)

        # Deterministic tiny jitter breaks exact ties without scanline ordering bias.
        jitter = (1e-7 * torch.rand((n_pos,), generator=gen, dtype=torch.float32)).to(x_in.device)
        for ch in channels:
            vals = x_f[:, ch].reshape(-1)
            order = torch.argsort(vals + jitter)
            ref_vals = ref_q[ch, idx_lo] * (1.0 - weight) + ref_q[ch, idx_hi] * weight
            matched = torch.empty_like(vals)
            matched[order] = ref_vals
            out_f[:, ch] = matched.reshape(b, h, w)

        if is_gray:
            for ch in range(1, c):
                out_f[:, ch] = out_f[:, 0]
        out = out_f.to(dtype=x_in.dtype).contiguous()

    else:  # pragma: no cover - guarded above
        out = x_in

    return out.squeeze(0) if squeezed_input else out
