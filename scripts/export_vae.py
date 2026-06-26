#!/usr/bin/env python3
"""Export a pretrained Stable Diffusion VAE to TorchScript encoder/decoder.

This produces two TorchScript module files that the C++/LibTorch application
loads at runtime:

    encoder.pt   image  [1,3,H,W] in [-1,1]  ->  latent [1,4,H/8,W/8]
    decoder.pt   latent [1,4,H/8,W/8]         ->  image  [1,3,H,W] in [-1,1]

The encoder returns the *deterministic posterior mean* (no sampling and no
0.18215 scaling factor) so that encode followed by decode is a faithful
reconstruction, which is what the real-time perturbation pipeline expects.

Usage:
    pip install torch diffusers
    python scripts/export_vae.py --out models

The default model is ``stabilityai/sd-vae-ft-mse``.
"""

import argparse
import os

import torch
from diffusers import AutoencoderKL


class Encoder(torch.nn.Module):
    """Wrap AutoencoderKL so forward(image) -> latent mean.

    The mean is computed directly from the encoder + quant_conv rather than via
    ``encode(x).latent_dist`` so the traced graph does not contain the unused
    variance/sampling operations of DiagonalGaussianDistribution.
    """

    def __init__(self, vae: AutoencoderKL):
        super().__init__()
        self.vae = vae

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        moments = self.vae.quant_conv(self.vae.encoder(x))
        mean, _logvar = torch.chunk(moments, 2, dim=1)
        return mean


class Decoder(torch.nn.Module):
    """Wrap AutoencoderKL so forward(latent) -> image."""

    def __init__(self, vae: AutoencoderKL):
        super().__init__()
        self.vae = vae

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.vae.decode(z).sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="stabilityai/sd-vae-ft-mse",
                        help="Hugging Face model id or local path.")
    parser.add_argument("--out", default="models",
                        help="Output directory for encoder.pt / decoder.pt.")
    parser.add_argument("--size", type=int, default=512,
                        help="Example image size used for tracing.")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # MPS does not support float64; keep everything in float32.
    torch.set_default_dtype(torch.float32)

    print(f"Loading {args.model} ...")
    vae = AutoencoderKL.from_pretrained(args.model).to(torch.float32)
    vae.eval()

    encoder = Encoder(vae).eval()
    decoder = Decoder(vae).eval()

    # Example tensors for tracing (the modules are fully convolutional, so the
    # traced graph still works for other spatial sizes that are multiples of 8).
    example_image = torch.zeros(1, 3, args.size, args.size)
    with torch.no_grad():
        example_latent = encoder(example_image)

    with torch.no_grad():
        scripted_encoder = torch.jit.trace(encoder, example_image)
        scripted_decoder = torch.jit.trace(decoder, example_latent)

    enc_path = os.path.join(args.out, "encoder.pt")
    dec_path = os.path.join(args.out, "decoder.pt")
    scripted_encoder.save(enc_path)
    scripted_decoder.save(dec_path)

    print(f"Saved: {enc_path}")
    print(f"Saved: {dec_path}")
    print(f"Latent shape for {args.size}x{args.size}: "
          f"{tuple(example_latent.shape)}")


if __name__ == "__main__":
    main()
