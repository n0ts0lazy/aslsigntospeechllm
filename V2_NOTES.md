# V2 engineering notes

## Windows ensemble replay · 13 December 2026

**Preserve V1-alt for comparison.** Keep the original webcam input conversion, 16-frame buffer, index truncation and raw score. Keep the separate confidence experiment reproducible. Any changes to selection, temporal sampling, preprocessing or calibration belong to V2. The frozen V1 host and the Windows host remain distinct references. The Windows preview already decodes each head independently. The saved score still uses the old arithmetic.

### Issues to reproduce before changing V2

1. **Incompatible class indices.** The legacy path averages the 29 ResNet logits with the first 29 of 2,000 word logits. Index zero means alphabet A and word “a” in these exports, and the remaining positions have no alignment guarantee. Only 35 of 2,878 test clips had targets in the reachable word range. The best pair's shared index matched 3 words. A raw maximum can be negative or greater than one. Keep this as a regression test, never a probability.
2. **Input mismatch.** The webcam uses BGR scaled to [0, 1] and a rolling 16-frame window. Training uses normalized RGB and samples MViT across a whole clip. Best MViT alone recognized 111/2,878 words on the final webcam window and 1,030/2,878 in the training-style control. The control changes color, normalization and sampling together. Test those changes separately in V2. Whole-clip access also differs from streaming.
3. **Confidence selection favors letters.** On word clips, the best pair's median maximum softmax was 82.30% for ResNet versus 12.00% for MViT. Only 49 clips went to MViT. ResNet predicted K on 2,023 word clips. The selector discarded 97 of 111 correct word predictions. Even the input control discarded 844 of 1,030. Compare explicit task choice against a learned selector or calibrated abstention on validation data. Report selection errors separately from recognition errors.
4. **Evaluation coverage.** The 28 alphabet test images were reused in ResNet validation. Repeating a still for 16 frames is a smoke check. Test footage shares signers and some exact content with development splits. Build an independent mixed recording set with idle periods, letters, isolated words, transitions and new signers. Measure end-to-end latency separately from model calls. Do not tune on these replay outcomes.


See the [V1 release](https://github.com/n0ts0lazy/sign-to-speech-with-temporal-correction/releases/tag/v1.0-optimized) for historical context.
