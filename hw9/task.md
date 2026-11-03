Be sure to follow the same step 0 instructions as was shown in assignment 1. You may skip having to create a second model with different hyperparameter configurations for this assignment, as the VAE and diffusion models will be 2 trained models.

Build, evaluate, and analyze a Latent Diffusion Model (LDM) operating in a Variational Autoencoder (VAE) compressed latent space with cross-attention conditioning and latent space denoising.

VAE Compression & Latent Representation
Load a pretrained VAE encoder-decoder model (such as stabilityai/sd-vae-ft-mse)
Encode input images from the FashionMNIST dataset into latent representations.
Scale the latent space representation using the standard VAE latent scaling factor s=0.18215.
Verify reconstruction capability by passing scaled latens back through the decoder and measuring the mean squared error (MSE) relative to the original inputs.

Forward Diffusion in Latent Space
Define a forward Gaussian diffusion process that operates directly on the latent space z0:
q(zt|z0) = N(zt; sqrt(alpha_bar_t) * z0, (1 - alpha_bar_t) * I)
with T=1000 diffusion timesteps and a linear beta schedule beta_t in [1e-4, 0.02].
Implement a noise injection function and visualize the decoded image representations from noisy latents zt across timesteps t in {0, 200, 500, 800, 1000}.

Conditional Denoising Architecture (U-Net with Self Attention)
Implement a U-Net denoiser operating on latents
The U-net must have the following architecture:
Input: The latent space of the VAE.
Base channels: 64, channel multipliers: (1, 2, 4)
Sinusoidal time embedding + MLP
Residual blocks + GroupNorm + SiLU
Self-attention at 16x16 + bottleneck
Downsampling, upsampling, and skip connections

Classifier-Free Guidance
Add label embeddings (10 classes + 1 null label)
Combine label + time embeddings
During training, drop labels with probability 0.1 (use null label)

Training
Epochs: 50, LR: 2e-5. Train model to predict noise.

Sampling
Generate both conditional and unconditional predictions
Combine using:
eps = (1 + w) * eps_cond - w * eps_uncond
Use guidance scale w=3
Generate a 64-image conditional sample grid using Fashion-MNIST class labels 0-9 repeated.
