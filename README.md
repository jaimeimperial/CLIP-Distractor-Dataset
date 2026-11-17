# Does a Look-Alike Confuse CLIP?

CIS 6930 Generative AI final project. Jaime Imperial.

**Question.** Does a distractor that looks like the main object, or sits close to it, make CLIP worse at choosing the caption with the correct spatial relation (left, right, above or below)?

**Hypothesis.** CLIP picks the correct spatial caption less often as the distractor becomes more similar to the main object and closer to it.

**Verdict: not supported.**
* Pretrained CLIP ViT-B/32, CLIP ViT-L/14 and SigLIP So400m choose the spatial caption at chance (26–31%, chance 25%), although they recognise the objects almost perfectly. Distractor similarity and proximity have no meaningful effect.
* LoRA fine-tuning of ViT-B/32 raises accuracy to 86–90%, but the models map the scene's layout to a direction word without binding it to the named object (13–20% when the caption's subject and object are swapped).
* What hurts the fine-tuned models is where a second object sits relative to the reference object (right angle 33–48 points, opposite side 8–14, same side about 0), not what it looks like.

## Repository layout

| Path | Contents |
| --- | --- |
| `CLIP Spatial Reasoning - Final Presentation.pptx` | Final presentation (13 slides plus appendix, with speaker notes) |
| `Project Plan.md`, `Gen AI - Project Proposal.pdf` | Project plan and original proposal |
| `dataset/build_clip_spatial_dataset.ipynb` | Colab notebook that generates all three image sets |
| `dataset/clip_spatial_dataset/` | Main set (6,400 images): metadata, scenes, catalog, similarity ladders, contact sheets |
| `dataset/clip_spatial_conflict/` | Opposite-side distractor set (2,400 images): metadata and contact sheets |
| `dataset/clip_spatial_probes/` | Probe set (2,000 images): metadata and contact sheets |
| `experiments/clip_spatial_all.ipynb` | All results in one notebook, with saved outputs, an overview and conclusions |
| `experiments/old/` | The individual notebooks the combined one was built from, and their unrun versions |

The images themselves (about 1 GB) and the dataset zips are **not in the repository**. Every image is described in its set's `metadata.jsonl`, and `build_clip_spatial_dataset.ipynb` regenerates them deterministically (fixed seeds).

## Dataset

* **100 base scenes** = 20 main objects × 5 supplementary objects, each on its own generated overhead background.
* **6,400 images** = 100 scenes × 4 directions × (5 similarity levels × 3 proximities + 1 without a distractor).
* Split by scene: 5,120 / 640 / 640 (train / val / test).
* Objects and backgrounds generated with SDXL-Turbo, cut out with BiRefNet (rembg), cutouts chosen and similarity ladders ordered by CLIP ViT-L/14, and composited by a layout engine with verified geometry.
* Two diagnostic sets: a distractor mirrored on the opposite side (2,400 images) and probes (main object alone, right-angle distractor, exact copy; 2,000 images).

## Running it

The notebooks are written for Google Colab with an A100 GPU and a `clip_spatial/` folder on Google Drive:

1. `dataset/build_clip_spatial_dataset.ipynb`: generates the assets and the main set (`clip_spatial_dataset.zip`); sections 9 and 10 add the conflict and probe sets.
2. The notebooks in `experiments/old/`: `clip_spatial_experiments` (baseline and LoRA fine-tuning), `clip_spatial_followups`, `clip_spatial_probes` and `clip_spatial_zeroshot_models_2`. Each reads the zips from Drive and caches its results in `clip_spatial/results/`.
3. `experiments/clip_spatial_all.ipynb` combines their saved outputs for reading.

## Related work

* Yuksekgonul et al., *When and why vision-language models behave like bags-of-words, and what to do about it?*, ICLR 2023.
* Kamath, Hessel & Chang, *What's "up" with vision-language models? Investigating their struggle with spatial reasoning*, EMNLP 2023.
* Sbrolli, Yamasaki & Matteucci, *Beyond Bag-of-Words: Diagnosing Compositional Binding Failures in Vision-Language Models*, NeurIPS 2026 (to appear), arXiv:2602.02043.
* Kargin et al., *SpaRRTa: A Synthetic Benchmark for Evaluating Spatial Intelligence in Visual Foundation Models*, 2026.
