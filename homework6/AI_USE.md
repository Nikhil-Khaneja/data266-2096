# AI_USE.md — HW6 (SID4=2096)

1. **Which parts did you use an assistant for, and which did you write yourself?**
   I used an assistant to write the first version of the notebook: loading STL-10 into memory, the
   stratified 500-image subset, the training loops for the three parts, the NT-Xent loss, the
   frozen linear probe and the nearest-neighbor / precision@5 code. I compared it step by step with
   Demo 6 and had it changed where it did not match (augmentations, optimizer, batch size, the demo's
   printouts and visualizations). I chose the settings that the assignment leaves open (50 images per
   class, SimCLR subset starting at SLICE, query classes CLS_A / CLS_B plus two picked with SEED), ran
   the final notebook on an RTX 5090, checked the outputs and figures, and wrote the comparison and
   conclusions from my own results.

2. **Give one specific thing it produced that was wrong. Paste the wrong output.**
   The first SimCLR augmentation did not match the demo, even though the assignment says to use the
   4 augmentations from the demo. It looked like a normal SimCLR pipeline and trained without errors:

   ```python
   simclr_aug = T.Compose([
       T.RandomResizedCrop(96, scale=(0.2, 1.0)),
       T.RandomHorizontalFlip(),
       T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
       T.RandomGrayscale(p=0.2),
       T.ToTensor(),
   ])
   ```

   The demo uses `RandomResizedCrop(32, scale=(0.6, 1.0))` and applies `ColorJitter(0.4, 0.4, 0.4, 0.1)`
   every time, not with p = 0.8. These are the settings from the SimCLR paper, not from our demo. The
   rotation part had the same kind of problem: no random crop (the demo uses `RandomCrop(32, padding=4)`
   + flip), and SGD lr 0.1 with cosine decay instead of the demo's Adam lr 3e-4.

3. **How did you find out? What did the failure look like?**
   Nothing crashed, the problem only showed up when I put the notebook next to Demo 6 and compared the
   transforms line by line. With scale=(0.2, 1.0) the crops are much more aggressive (a view can be
   only 20% of the image), so the two views are often a background patch and the object, which is a
   different and harder task than the one in the demo. I also noticed the SGD version was unstable at
   the start: in a 1-epoch smoke test the rotation loss was 4.69, much higher than ln 4 = 1.39 for random
   guessing on 4 classes.

4. **What did you change, and why does your version work?**
   I changed the SimCLR augmentation to the demo's 4 transforms (only the crop size changes from 32 to
   96) and the rotation augmentation to the demo's crop + flip, with padding 12 on 96x96 so it is the
   same fraction of the image as padding 4 on 32x32. Both pretraining runs now use the demo's Adam
   lr 3e-4, weight decay 1e-4, batch size 128. The full run was restarted with these settings, and the
   first-batch SimCLR loss before training is 5.50, close to the demo's 5.53 and to ln(255) = 5.54
   for 256 views, which is what an untrained encoder should give.

   I kept one difference from the demo on purpose. The demo rotates the image and then flips it. A
   horizontal flip of an image rotated by 90 degrees looks exactly like the flipped image rotated by
   270 degrees, so about half of the 90/270 labels are wrong. I crop and flip first and rotate last, so
   the label always matches the image.

   Two smaller errors: the frozen-encoder check summed the weights in float64 on the GPU and crashed on
   my Mac with `TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework doesn't
   support float64.`, fixed by doing the sum on the CPU. And `F.one_hot` in the 5-NN code failed with
   `RuntimeError: one_hot is only applicable to index tensor of type LongTensor.` because STL-10 labels
   are uint8, fixed by converting the labels to int64 when loading.
