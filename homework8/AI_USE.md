# AI Use Disclosure -- HW8

AI assistance (Claude, via Claude Code) was used for this assignment as
follows:

- Installing `torchvision`, `nbformat`, `nbclient`, and `ipykernel` into the
  existing local Python environment (the same one set up for the GPU
  Assignment II homework), and registering a Jupyter kernelspec for it.
- Writing all of the notebook's code: the noise schedule, `q_sample` forward
  diffusion, the timestep-conditioned CNN noise predictor, the training
  loop, DDPM ancestral sampling, and DDIM sampling.
- Writing a small script (`nbformat`-based) to assemble the notebook cells,
  and another to execute the notebook end to end via `nbclient` so every
  output (forward-diffusion figure, loss curve, generated image grids,
  timing numbers) in `ddpm_ddim.ipynb` is a real run on this machine's RTX
  5090, not a fabricated or hand-written result.
- Debugging a real issue: the first execution attempt crashed writing the
  executed notebook back to disk with a `UnicodeEncodeError` (Windows'
  default `cp1252` encoding couldn't represent a character in matplotlib's
  output), which also silently truncated the notebook file to empty before
  failing. Fixed by writing with explicit UTF-8 encoding, and by noticing
  (via `Glob` search) that the training artifacts (figures, MNIST download,
  loss CSV) had been saved relative to the *execution script's* working
  directory rather than the notebook's own folder, then moving them into
  `hw8/` and hardening the notebook's path logic (`os.getcwd()` instead of
  an `__file__`-based guess, which doesn't reliably exist inside a notebook
  kernel) for anyone re-running it normally from Jupyter.
- Looking at the actual generated sample grids and writing the discussion
  section's assessment of image quality and DDPM-vs-DDIM differences
  honestly from what the images and timing numbers actually show, rather
  than assuming or asserting a result before the run.

All numbers in the notebook (training loss per epoch, sampling timings,
generated images) come from an actual run on this machine's RTX 5090, not
from AI estimation.
