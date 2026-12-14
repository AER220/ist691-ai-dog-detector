# Real or Rendered? Detecting AI-Generated Dog Images Under Social-Media Compression

**Live Demo:** [Try our AI Dog Image Detector on Hugging Face](https://huggingface.co/spaces/Edouardagbor/ist691-ai-dog-detector)

**IST 691: Deep Learning in Practice (Fall 2026)**
Syracuse University, School of Information Studies (iSchool)
**Instructor:** Michael C. Mulligan
**Group 1**

## Live Demo

Anyone can try our detector in the browser, with no install needed: **[huggingface.co/spaces/Edouardagbor/ist691-ai-dog-detector](https://huggingface.co/spaces/Edouardagbor/ist691-ai-dog-detector)**

[![Live Hugging Face Space running the AI golden puppy example, flagged as AI-Generated with a Grad-CAM heatmap](assets/charts/hf_space_demo.png)](https://huggingface.co/spaces/Edouardagbor/ist691-ai-dog-detector)

*Our live demo on Hugging Face, checking one of the bundled AI-generated golden puppy examples with ResNet-50. The app gives a verdict ("AI-Generated Dog Image"), a probability bar, and a Grad-CAM heatmap showing where the model looked. Visitors can switch between our two trained checkpoints, ResNet-50 and EfficientNet-B0, turn on the marketplace compression toggle to see how the result changes after a scam-style compression pass, and pick from six example photos (four real, two AI-generated).*

## Team

1. Edouard Agbor (Team Project Lead)
2. Cheikh Fall
3. Kyle Smith
4. Marcus Johnson
5. Presley Zhang

## Why we built this

Online pet and puppy adoption scams often use AI-generated dog photos. A scammer posts a few perfect-looking puppy pictures, collects a deposit, and the puppy never exists. Buyers usually see these photos after they have been screenshotted, resized, and re-compressed by social media or marketplace sites, which can hide the tiny clues a detector relies on.

So our question was not only "can a model tell real dogs from AI dogs?" but also "does it still work after a marketplace-style compression pass?" We trained four detectors and tested each one on clean images and on compressed "scam-style" images.

## What we did

- Built a balanced dataset of **6,000 real dog photos** (Stanford Dogs, 120 breeds) and **6,120 AI-generated dog images** from three generators: Stable Diffusion 1.5, Stable Diffusion XL, and SDXL Turbo (2,040 images each).
- Matched the image shapes of real and AI images so the model cannot cheat on orientation (see the table below).
- Trained four detectors: a CLIP linear probe, ResNet-50, EfficientNet-B0, and a small CNN trained from scratch.
- Tested on clean images, on compressed images that simulate social-media and marketplace uploads (`test_scam`), and on real dogs from breeds the models never saw in training.
- Tested whether a detector still works on a generator it never trained on (Leave-One-Generator-Out).
- Used Grad-CAM heatmaps to check what the model looks at.

## Dataset

Our AI-generated images (6,620 images from Stable Diffusion 1.5, SDXL and SDXL-Turbo, with the prompts and seeds we used) are published on Hugging Face: [Edouardagbor/ist691-ai-dog-detector-dataset](https://huggingface.co/datasets/Edouardagbor/ist691-ai-dog-detector-dataset). We did not publish the real Stanford Dogs photos because of their licensing.

We checked that real and AI images have the same mix of shapes, so orientation is not a shortcut.

| Orientation | Real | AI |
|---|---|---|
| Landscape | 70.6% | 70.5% |
| Portrait | 27.6% | 27.7% |
| Square | 1.8% | 1.8% |

Quality control: 0 corrupt images, and 278 images (4.5%) flagged for review.

![Real vs AI balance check: width, aspect ratio, and count per breed](assets/charts/real_vs_ai_comparison.png)

Here is a sample grid of SDXL images from our generated set.

![Grid of SDXL generated dog images](assets/charts/grid_sdxl.png)

### Splits

| Split | Images | What it is |
|---|---|---|
| `train` | 8,477 | Training data |
| `val` | 1,822 | Validation, used to tune each model's decision threshold |
| `test` | 1,821 | Clean test set (900 real, 921 AI) |
| `test_scam` | 1,000 | Test images re-compressed to simulate social media and marketplace uploads (500 real, 500 AI) |
| `test_unseen` | 960 | Real dogs from unseen breeds (real only) |
| `test_scam_unseen` | 500 | Compressed real dogs from unseen breeds (real only) |

The three main splits add up to 12,120 images, which is our 6,000 real plus 6,120 AI images.

## Results

We report accuracy, false positive rate (FPR, the share of real dogs wrongly flagged as AI), and ROC-AUC. FPR matters a lot for our use case, because wrongly calling a real puppy photo "fake" hurts honest sellers.

### Clean test set

| Model | Accuracy | FPR | ROC-AUC |
|---|---|---|---|
| CLIP Linear Probe | 0.973 | 0.054 | 0.999 |
| ResNet-50 | 0.969 | 0.060 | 0.999 |
| EfficientNet-B0 | 0.964 | 0.064 | 0.998 |
| SmallCNN (from scratch) | 0.914 | 0.072 | 0.971 |

### Clean vs. scam-compressed performance

| Model | Clean accuracy | Scam accuracy | Scam FPR | Scam ROC-AUC | `test_scam_unseen` FPR |
|---|---|---|---|---|---|
| ResNet-50 | 0.969 | 0.916 | 0.062 | 0.977 | 0.050 |
| EfficientNet-B0 | 0.964 | 0.917 | 0.070 | 0.976 | 0.062 |
| CLIP Linear Probe | 0.973 | 0.856 | 0.254 | 0.968 | 0.236 |
| SmallCNN (from scratch) | 0.914 | 0.849 | 0.108 | 0.918 | 0.106 |

On clean images the three pretrained models are almost tied. After compression, ResNet-50 and EfficientNet-B0 hold up much better than the CLIP probe.

### Confusion matrices and ROC curves

ResNet-50 (panels: `test`, `test_scam`, `test_scam_unseen`, and ROC):

![ResNet-50 confusion matrices and ROC curve](assets/charts/cm_roc_resnet50_s0_report.png)

CLIP linear probe (same layout):

![CLIP linear probe confusion matrices and ROC curve](assets/charts/cm_roc_clip_probe_report.png)

We use the `_report` versions here because they are larger and easier to read. The full five-panel versions that also include `test_unseen` are in the same folder (`cm_roc_resnet50_s0.png` and `cm_roc_clip_probe.png`).

### Leave-One-Generator-Out (LOGO) with CLIP

For each row we trained the CLIP probe on two generators and tested on the third one it never saw.

| Held-out generator | Accuracy | FPR | ROC-AUC |
|---|---|---|---|
| Stable Diffusion 1.5 (`sd15`) | 0.952 | 0.054 | 0.995 |
| Stable Diffusion XL (`sdxl`) | 0.971 | 0.038 | 0.999 |
| SDXL Turbo (`sdxl_turbo`) | 0.972 | 0.036 | 0.999 |

### Grad-CAM: what is the model looking at?

Each figure has the photo on top and the ResNet-50 heatmap below it (red means the area mattered most). From left to right: AI images it missed, real photos it wrongly flagged, real photos it got right, and AI images it caught.

Clean test images:

![Grad-CAM for ResNet-50 on clean test images](assets/charts/gradcam_resnet50_s0_test.png)

Scam-compressed test images (these also carry listing-style extras such as price text and banners):

![Grad-CAM for ResNet-50 on scam-compressed test images](assets/charts/gradcam_resnet50_s0_test_scam.png)

## Key takeaways

1. **Compression is the real test.** All four models do well on clean images, but accuracy drops once images are compressed like they would be on social media or a marketplace.
2. **ResNet-50 and EfficientNet-B0 beat CLIP under compression.** Both finetuned CNNs stay above 91% accuracy with FPR at or below 7%. The CLIP probe falls to 0.856 accuracy and its FPR jumps to 0.254.
3. **Threshold sensitivity explains much of the CLIP drop.** CLIP's decision threshold was tuned on clean validation images and came out at 0.157. Under compression that low threshold flags too many real dogs. With a plain 0.5 threshold, CLIP reaches 0.895 accuracy on `test_scam`. The ranking quality (AUC 0.968) is still good, so the problem is mostly where we draw the line, not that CLIP lost all signal. The practical lesson is that a detector's threshold should be tuned on images that look like the ones it will actually see.
4. **Unseen generators are still caught.** In the LOGO test, CLIP's AUC stayed at 0.995 or higher on every held-out generator, including Stable Diffusion 1.5, which was the hardest one.
5. **Grad-CAM gives some reassurance.** When ResNet-50 catches an AI image, its attention is usually on the dog (heads, ears, and long flowing fur). On compressed listing images it still mostly looks at the dog and not at the price text or banner. Mistakes are more mixed: some missed AI images have heat on corners or the ground, and some real photos it wrongly flagged have heat on the chest and legs. We only looked at a handful of examples, so we treat this as a useful check and not as proof.

## Repository structure

```
ist691-ai-dog-detector/
├── README.md
├── .gitignore
├── notebooks/
│   ├── 01_Data_Analysis_and_Generation.ipynb   # explore real photos, plan the dataset, generate AI dogs
│   └── 02_AI_Dog_Detector.ipynb                # preprocessing, training, evaluation, Grad-CAM
├── results/
│   ├── results_20261211_2048.csv               # metrics for every model and test split
│   ├── breakdown_20261211_2048.csv             # share flagged as AI by generator and split
│   └── logo_clip_20261211_2048.csv             # Leave-One-Generator-Out results for CLIP
├── assets/
│   └── charts/                                 # figures used in this README
└── docs/
    └── IST691_Group1_AI_Dog_Detector_Slides.pdf
```

## How to run the notebooks

We built both notebooks to run in Google Colab. The notebooks save their data and outputs to Google Drive, so the full dataset and trained models are not stored in this repo.

1. Open [Google Colab](https://colab.research.google.com/) and choose `File > Upload notebook` (or open the notebook straight from this GitHub repo with `File > Open notebook > GitHub`).
2. Set the runtime to a GPU: `Runtime > Change runtime type`, then pick an L4 (preferred) or T4.
3. Run `notebooks/01_Data_Analysis_and_Generation.ipynb` first. It looks at the real Stanford Dogs photos, builds a balanced plan, and generates the matching AI dogs.
4. Run `notebooks/02_AI_Dog_Detector.ipynb` second. It reads the folders and manifests that notebook 01 writes, then trains and evaluates the detectors.
5. Run each notebook from top to bottom and follow the instructions in its text cells. Allow Google Drive access when prompted.

Note: some text cells in the notebooks still say IST 692, and notebook 02 refers to itself as `AI_Dog_Detector.ipynb`. The code and steps are the ones we used for this project.

## Presentation slides

- [Slide deck (PDF)](docs/IST691_Group1_AI_Dog_Detector_Slides.pdf)

## Live demo link

- [Hugging Face Space: IST 691 AI Dog Image Detector](https://huggingface.co/spaces/Edouardagbor/ist691-ai-dog-detector)

## Raw results

The numbers in the tables above come straight from the CSV files in [`results/`](results/).

## Acknowledgments

Thank you to Professor Michael C. Mulligan for guidance throughout IST 691. The real dog photos come from the Stanford Dogs dataset. The AI images were generated with Stable Diffusion 1.5, Stable Diffusion XL, and SDXL Turbo.
