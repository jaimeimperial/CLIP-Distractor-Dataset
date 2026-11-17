# Final Project Plan

Nov 2, 2026 · Jaime Imperial · Live version: https://claude.ai/artifact/6qibjqnFD4EnhgdMBAPZJh

## Overview

This project tests whether a distractor object's visual similarity to a target object, and its distance from it, makes CLIP worse at picking the caption with the correct spatial relation. It also tests whether LoRA fine-tuning recovers that accuracy.

- **Research question:** Does the spatial proximity of visually similar and dissimilar distractors affect CLIP's ability to distinguish spatial relationships?
- **Hypothesis:** Accuracy drops as the distractor becomes more similar to the main object and moves closer to it. No meaningful drop across similarity and distance would refute it.
- **Models:** pretrained CLIP ViT-B/32 as the baseline, against LoRA fine-tuned variants (rank 8 and 16).
- **Gap:** ARO (Yuksekgonul et al., 2023) and Auto-Comp (Sbrolli et al., 2026) show CLIP fails at relations and composition, but neither isolates distractor similarity or proximity. SpaRRTa (Kargin et al., 2026) targets perspective rather than these variables.

## Scope and deliverables

The project probes one model, CLIP ViT-B/32, on one original synthetic dataset, and delivers code, results and a presentation by Week 12.

**In scope**

- A procedural generator for 6,400 labelled images with correct and incorrect captions
- Zero-shot evaluation of pretrained CLIP ViT-B/32
- LoRA fine-tuning (rank 8 and 16, 3 seeds each) with a pairwise logistic ranking loss
- Ablations that vary distractor similarity and proximity on their own and together

**Out of scope**

- Other vision-language models or CLIP backbones
- Real photographs, and relations beyond left, right, above and below
- Full fine-tuning of CLIP's weights

| Deliverable | Due |
| --- | --- |
| Dataset generator and dataset (images, captions, labels, splits) | Week 8 |
| Baseline results for pretrained CLIP | Week 9 |
| Fine-tuning pipeline and trained LoRA adapters | Week 10 |
| Fine-tuned and ablation results | Week 11 |
| Analysis, figures and presentation | Week 12 |

## Technical approach

A procedurally generated dataset crosses 5 similarity levels, 3 proximity levels and 4 directions over 100 base scenes, and CLIP must pick the one correct caption out of 4.

### Dataset design

| Factor | Levels | Detail |
| --- | --- | --- |
| Base scenes | 100 | Each has a fixed main object and a fixed supplementary object |
| Distractor similarity | 5 | Most to least similar to the main object |
| Distractor proximity | 3 | Distance between the distractor and the main object |
| Direction | 4 | Main object left of, right of, above or below the supplementary object |
| Images with a distractor | 6,000 | 100 × 5 × 3 × 4 |
| Control images, no distractor | 400 | 100 × 4 |
| Split (train / val / test) | 80 / 10 / 10 | 5,120 / 640 / 640 images |

- **Captions:** the correct caption names the main object first, then the relation, then the supplementary object ("a golden retriever left of a bench"). The 3 incorrect captions use the other directions. The distractor is never named.
- **Prediction:** the model picks the caption with the highest image–text similarity, so chance is 25%.

### Model and training

| Setting | Value |
| --- | --- |
| Base model | CLIP ViT-B/32, pretrained |
| Adapter | LoRA, rank 8 and rank 16 |
| Loss | Pairwise logistic ranking: correct caption scored above each incorrect one |
| Optimizer | AdamW, hyperparameters chosen on the validation set |
| Epochs and batch size | 10 epochs, batch 32 (160 steps per epoch, 1,600 per run) |
| Precision | BF16 mixed precision |
| Runs | 6 (2 ranks × 3 seeds) |

For an image with similarity s⁺ to the correct caption and s⁻ to an incorrect one, the loss averages over the 3 incorrect captions:

```latex
\mathcal{L} = \frac{1}{3}\sum_{j=1}^{3} \log\left(1 + e^{-(s^{+} - s^{-}_{j})}\right)
```

### Compute

Training runs on Colab Pro with an A100. At about 0.75 s per step, the 6 runs take about 2 GPU-hours. Baselines, ablations and debugging bring the total to about 6 GPU-hours.

## Timeline and milestones

The plan runs five one-week phases, with a go/no-go check on fine-tuning at the start of Week 11.

| Week | Phase | Work |
| --- | --- | --- |
| 8 | Build dataset | Scene generator, 6,400 images, captions + splits |
| 9 | Baseline | Zero-shot CLIP on the control set and all conditions |
| 10 | Fine-tune | LoRA rank 8 and 16, 3 seeds each, start evaluation |
| **Gate (start of Week 11)** | **Fine-tuning done?** | **If not, cut scenes and epochs** |
| 11 | Experiments | Fine-tuned eval, ablations, seed averages |
| 12 | Wrap-up | Presentations, last ablations, data analysis |

If fine-tuning is not finished when Week 11 starts, the fallback cuts the number of base scenes and the training time so every experiment still finishes.

## Task breakdown

Each week ends with one checkable output; the Week 10 fine-tuning tasks are the critical path.

**Week 8: Build the dataset**

- [ ] Choose the 100 base scenes (main and supplementary object pairs)
- [ ] Pick 5 distractors per main object, ranked from most to least similar
- [ ] Define the 3 proximity distances and the placement rules for the 4 directions
- [ ] Write the generator for the 6,000 distractor images and 400 controls
- [ ] Generate 1 correct and 3 incorrect captions per image, plus the labels
- [ ] Make the 80/10/10 split and save it with fixed seeds
- [ ] Spot-check a sample of images and captions by eye

**Week 9: Baseline**

- [ ] Write the caption-selection evaluation loop for pretrained CLIP
- [ ] Run the control (no-distractor) images
- [ ] Run all distractor conditions and save per-image predictions
- [ ] Tabulate accuracy by similarity, proximity and direction

**Week 10: Fine-tune**

- [ ] Add LoRA adapters to CLIP and implement the pairwise logistic ranking loss
- [ ] Tune AdamW hyperparameters on the validation set
- [ ] Train rank 8 and rank 16 across 3 seeds (6 runs), checkpointing each epoch
- [ ] Begin test-set evaluation of finished runs

**Week 11: Experiments**

- [ ] Finish evaluating all fine-tuned runs on the test set
- [ ] Run the similarity, proximity and combined ablations
- [ ] Average results over seeds and record the spread

**Week 12: Analysis and presentation**

- [ ] Finish any remaining ablations
- [ ] Make figures: accuracy by similarity, by proximity, and the 5 × 3 grid
- [ ] Write up whether the hypothesis holds
- [ ] Build and rehearse the presentation

## Evaluation plan

The one metric is caption-selection accuracy: the share of images where the model scores the correct caption above all 3 incorrect ones (chance = 25%).

| Experiment | Models | Compares | Answers |
| --- | --- | --- | --- |
| Control | Pretrained, fine-tuned | No-distractor images | How well does each model do with no distractor? |
| Distractor effect | Pretrained, fine-tuned | All distractor images vs control | How much does any distractor cost? |
| Similarity ablation | Pretrained, fine-tuned | 5 similarity levels, proximity pooled | Does a more similar distractor hurt more? |
| Proximity ablation | Pretrained, fine-tuned | 3 proximity levels, similarity pooled | Does a closer distractor hurt more? |
| Combined effect | Pretrained, fine-tuned | 5 × 3 grid of similarity and proximity | Do the two effects compound? |
| Fine-tuning gain | Rank 8, rank 16, 3 seeds each | Fine-tuned vs pretrained, per condition | Does LoRA help, and does it narrow the distractor gap? |

- **Reporting:** fine-tuned results as mean ± standard deviation over the 3 seeds; a breakdown by direction shows whether left/right and above/below differ.
- **Hypothesis check:** accuracy should fall as similarity rises and distance shrinks. A flat trend across both factors refutes the hypothesis.
- **Sample size:** the 640-image test split leaves about 40 images per similarity × proximity cell. Pretrained CLIP is never trained, so it can be scored on all 6,400 images (400 per cell) for a sharper baseline.

## Risks and mitigations

The biggest schedule risk is fine-tuning slipping past Week 10; the biggest validity risk is the same base scene appearing in both training and test data.

| Risk | Effect | Mitigation |
| --- | --- | --- |
| Fine-tuning not done by the start of Week 11 | Experiments incomplete before presentations | Fall back to fewer base scenes and fewer epochs (from the proposal) |
| A base scene appears in both train and test | Fine-tuned accuracy is inflated by memorised scenes | Split by base scene: 80 / 10 / 10 scenes, each with all its images |
| Similarity levels are not truly ordered | The similarity ablation is confounded | Rank distractors by a measured score, such as CLIP image-embedding cosine to the main object |
| About 40 test images per cell | Noisy per-cell estimates | Score the baseline on all 6,400 images; report the spread over seeds |
| Colab session drops mid-run | Lost training time | Save a checkpoint to Google Drive every epoch |
| Model learns shortcuts in the synthetic images | Gains do not reflect spatial reasoning | Hold out whole scenes; vary backgrounds and object scale in the generator |

## Open questions

These decisions should be settled in Week 8, before the generator is written.

- [ ] What calendar dates do Weeks 8–12 fall on, and when is your presentation slot?
- [ ] How are images made: 2D compositing of object cutouts on backgrounds, or rendered 3D scenes?
- [ ] How is distractor similarity measured, so the 5 levels are defined by a score rather than by judgement?
- [ ] What are the 3 proximity distances, in pixels or as a fraction of image width?
- [ ] Which libraries: Hugging Face `transformers` with `peft`, or `open_clip` with a custom LoRA?
- [ ] Is the split by base scene (recommended) or by individual image?
