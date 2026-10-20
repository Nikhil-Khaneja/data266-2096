# AI_USE.md — HW7 (SID4=2096)

1. **Which parts did you use an assistant for, and which did you write yourself?**
   I wrote pseudocode for all the problems and gave it to an AI assistant, which converted it into working code
   and full written text. For Parts 1-3 (GAN architecture, mode collapse, GAN variants), my pseudocode/outline
   listed the points to cover, and the assistant turned it into the written answers. For Part 4, my pseudocode
   described the FC-AE and VAE models, the training loop, the tuning step (more epochs, cosine learning-rate decay,
   KL warm-up), the SSIM and Fréchet distance metrics, and the evaluation classifier. The assistant converted it
   into PyTorch code in the notebook.
   I made the design choices for the comparison. Both models have the same size and the same reconstruction loss,
   so the KL term is the only difference between them. I judged the generated images with a classifier trained
   only on real FashionMNIST, and I used CLS_A/CLS_B for the interpolation. I asked for the code to be kept simple
   and the explanations to be in plain language. I ran the notebook, went through the figures, and checked the
   conclusions against the numbers.

2. **Give one specific thing it produced that was wrong. Paste the wrong output.**
   In the first converted version, the autoencoder's `loss()` returned a plain Python `0.0` for the KL term, and
   the training loop used `float(kl)` so it would work for both models. For the VAE, `kl` is a tensor that is still
   part of the autograd graph, so every VAE run printed this warning:

   ```
   UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
   Consider using tensor.detach() first.
     kl_sum += float(kl) * len(x)
   ```

   Also, in the generated-samples figure the overall title was drawn on top of the middle panel's title
   ("FC-AE, prior N(0,I)"), so neither could be read.

3. **How did you find out? What did the failure look like?**
   The warning appeared in the console output under the VAE training cell (the output is also saved in
   RUN_LOG.txt). The numbers were still correct, because only the logged value went through `float()`, not the
   loss used for `backward()`. Still, it was the wrong way to read a value that only goes into a log. The figure
   problem was visible when opening `figures/generated_samples.png`.

4. **What did you change, and why does your version work?**
   The autoencoder now returns `torch.zeros(1)` for its KL term, so both models return a tensor and the training
   loop logs it with `.item()`. That is the normal way to read a scalar for logging, and the warning is gone in
   the final run. For the figure, the overall title was moved up (`suptitle(..., y=1.03)`). The notebook was rerun
   after each change and the metrics stayed the same, so the fixes did not change any result.

   I also checked these things in the output instead of trusting the code:
   - The VAE's KL plot showed that 9 of its 16 latent dimensions were unused in the 30-epoch baseline (posterior
     collapse). That is why I added the tuning step with KL warm-up, which brought it to 10 active dimensions.
   - The quick tuning sweep and the notebook's tuning table gave different VAE validation MSE for the same
     settings (0.01121 vs 0.01328). They were measuring different things. The sweep rebuilt images from the mean
     code, and the notebook's validation function uses a random code, the same way as in training. Neither is
     wrong, but the two numbers can't be compared. I chose the settings using the notebook's own numbers and added
     a note to the tuning section saying which code each number uses.
   - I expected the VAE to beat the autoencoder at generation in every setting. It only wins when both models use
     codes from N(0, I). The autoencoder with a Gaussian fitted to its codes scores slightly better (FD 68.4 vs
     75.8 after tuning), so I wrote the conclusion to match what I measured.
