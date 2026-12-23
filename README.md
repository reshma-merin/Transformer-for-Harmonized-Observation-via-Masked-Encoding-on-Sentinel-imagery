# THOMAS

**Transformer for Harmonized Observation via Masked Autoencoding on Sentinel imagery**

Reshma Merin Thomas, Bonaventure Chidube Molokwu
College of Engineering and Computer Science, California State University, Sacramento

**[Project page](https://reshma-merin.github.io/ViT-THOMAS/)** ·
[Model weights](https://huggingface.co/reshma-merin-thomas/Transformer-for-Harmonized-Observation-via-Masked-Autoencoding-on-Sentinel-imagery) ·
[Pretraining data](https://huggingface.co/datasets/reshma-merin-thomas/Transformer-for-Harmonized-Observation-via-Masked-Autoencoding-on-Sentinel-imagery) ·
[Wildfire benchmark](https://huggingface.co/datasets/reshma-merin-thomas/thomas-wildfire-s2)

## Overview

THOMAS is a ViT-Small encoder (21.6M parameters) pretrained from scratch with masked autoencoding on about 930,000 unlabeled Sentinel-2 RGB tiles (512×512). NASA FIRMS fire records are used only to choose where and when to sample images. Wildfire classification (fire vs. no-fire) tests what the encoder learned.

![Sample tiles](assets/samples.jpg)

## Results

| Protocol | Test images | Accuracy | AUC |
|---|---|---|---|
| k-NN (k=5), frozen | 750 | 89.07% | 0.9395 |
| Linear probe, frozen | 86,444 | 95.50% | 0.9915 |
| Linear probe, random encoder | 86,444 | 83.96% | 0.9050 |
| Full fine-tuning* | 115,256 | 98.51% | 0.9990 |

Test sets differ, so compare rows only at the same test size.
\*The best epoch was selected on the test set, from a separate 80/20 split.

With 30 labeled images, a linear probe on the pretrained encoder reaches 0.9163 AUC. The randomly initialized encoder reaches 0.8808 with 3,000.

## Method

1. Split each tile into 1,024 patches of 16×16 pixels.
2. Mask 75% of the patches.
3. Encode the visible patches (12 blocks, width 384).
4. Reconstruct the hidden pixels with a small decoder (4 blocks, width 192).
5. Discard the decoder and evaluate the encoder.

![Architecture](assets/arch.jpg)

## Download the weights

```bash
pip install huggingface_hub torch
```

```python
from huggingface_hub import hf_hub_download

path = hf_hub_download(
    "reshma-merin-thomas/Transformer-for-Harmonized-Observation-via-Masked-Autoencoding-on-Sentinel-imagery",
    "mae_vit_small_best.pt",
)
```

The model definition is in `model_mae.py` in the same Hugging Face repository.

## Limitations

- One pretraining run and one random seed.
- Evaluation images belong to the pretraining pool.
- Location and season explain much of the label signal (a location and month lookup reaches 89.51% accuracy).
- RGB bands only.

## Repository contents

This repository holds the project page (`index.html` and `assets/`). Evaluation code will be released upon publication.

## Citation

```bibtex
@unpublished{thomas2026thomas,
  title  = {Pretraining a Vision Transformer on Big Earth-Observation Data via
            Masked Autoencoding: A Case Study on Sentinel-2 Satellite Imagery},
  author = {Thomas, Reshma Merin and Molokwu, Bonaventure Chidube},
  year   = {2026},
  note   = {Preprint}
}
```

## Acknowledgements

Contains modified Copernicus Sentinel data (2015–2025). Fire-event locations from NASA FIRMS.
