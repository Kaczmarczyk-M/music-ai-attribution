# X5 \- One page plan

First steps:

1. Compute the artifact spectrum for `MusicGen_medium` and `AudioLDM2` from `FakeMusicCaps` (use a batch of 200 clips). Create a test set of different clips (50 clips from  `MusicGen_medium,` 50 from `AudioLDM2,`100 real clips from [MusicCaps](https://huggingface.co/datasets/google/MusicCaps) (join by ytid, no duplicates from the test set). Compare performance of this simple detector vs a “learned detector” (e.g. [deezer/deepfake-detector](https://github.com/deezer/deepfake-detector) `-` but tbd, make sure it matches the dataset`).` Metrics tbd, probably acc, AUC \+ recall.  
2. Compute attribution maps with Captum’s [integrated\_gradients](https://captum.ai/docs/extension/integrated_gradients) on 50 `MusicGen_medium` test clips that the detector correctly classifies as fake. Calculate the share of mass on the predicted peak frequencies. Predicted peaks come from the decoder architecture: the strides of its upsampling layers fix the peak positions ([FourierExplanation](https://arxiv.org/abs/2506.19108) §3).   
3. **Refuting result**: artifact mass is similar to random control. Confirming result is artifact mass to be significantly higher than the random control. 

**Part A, Explanation**  
**Q:** Do learned detectors classify AI music by looking at upsampling artifacts, or by looking at something else?  
**Small scale experiment:**  Compute attribution maps for 1 XAI method (point 2 from "first steps"). Notch-filter the artifact peaks out of the 50 fake clips and measure the change in the detector's "fake audio" probability. Control: re-encoding alone, shifted notch between peaks, difference between two different clips. Listening check that the filter is inaudible.  
**Refuting result:**  same as in First steps point 2 \+ the notch on the peaks changes the detector's "fake audio" probability no more than the shifted notch, within the difference between two different clips.  
**Part A, generator attribution**  
**Q:** Does the artifact fingerprint explain which generator a detector confuses an unseen generator with, under generator shift?  
**Small scale experiment:** Compute fingerprints for all 5 FakeMusicCaps generators and for the real MusicCaps clips. Use the same caption-based split as stated above. For each generator train the interpretable criterion (LR on fakeprints) on the other 4 generators plus real and record where the held-out generator’s test clips are assigned. Correlate these confusion shares with the cosine similarity of the mean fakeprints.  
**Refuting result:** confusions do not follow fakeprint similarity or held-out generator is mostly classified as real.  
**Part B validation**  
**Q:** Which attribution method (embedding, gradient similarity, n-gram match) ranks training songs the same way as retraining the model without top 20 songs?   
**Small scale experiment:** Data: Lakh Clean MIDI, 1000 songs. Small GPT like model \~5M params, MidiTok Remi. Generate 100 songs, score them against each from training songs (embedding similarity CLamp, gradient similarity GradCos, dattari, n-gram match). For every method we perform retraining without top-20 songs, and twice without random 20 songs. We measure how much log p(X) drops from the base model to each retrained model. If top-20 removals lower log p(X) more than random removals, scale to 20 generated songs (60 retrainings plus 4 random controls).  
**Refuting result:** None of the removals lowers log p(x), log-likelihood more than removing 20 random songs   
**Part B memorization audit**   
**Q**: Does the generated song copy the training songs chosen by method?   
**Small experiment**: For each of the generated songs we pick from method top-20 songs and look for the longest interval n-gram they share with it. To set a baseline we take 200 new songs from Lakh Clean MIDI. A song with longer shared fragments counts as copied. We report log p(X) drop and the share of copied songs.   
**Refuting result**: X% of top 20 songs pass the threshold, so generated songs do not copy the songs the method points to. If most songs pass it the method copied songs rather than influence.