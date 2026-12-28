# **CAST-PR: Camera-Aware Scene Tokens for Pose Refinement**

![CAST-PR Teaser (ACCV 2026)](./assets/teaser.svg)

## Map Construction

```bash
python construction.py \
    --config ./configs/7scenes/chess.yaml
```

## Localization

```bash
python localization.py \
    --config ./configs/7scenes/chess.yaml \
    --estimator ace # dfnet, marepo, ace, glace, or ulfloc
```

## Benchmark

```bash
bash scripts/7scenes.sh
bash scripts/aachen.sh
bash scripts/cambridge.sh
bash scripts/indoor6.sh
bash scripts/mars.sh
```

### Reproduced Results by this Repository

Checkpoints of constructed maps and visual localizationr results will be released soon.

#### **Aachen (60,000 Iterations)**

Aachen Day-Night is not in metric scale. Its translation errors are camera-centre distances in COLMAP units × 100, the same convention as the paper.

| Initial pose estimator | CAST-PR | Source | Day-Night |
|:--|:-:|:-:|:-:|
| ULF-Loc<sub>S</sub> | ✗ | Paper<sup>†</sup> | 68.0/4.70 |
| ULF-Loc<sub>S</sub> | ✓ | Paper | 31.0/2.08 |
| ULF-Loc<sub>S</sub> | ✓ | Reproduced | 20.8/2.13 |

<sup>†</sup> ULF-Loc<sub>S</sub> on the paper's 30,000-iteration map.

#### **MARS (60,000 Iterations)**

| Initial pose estimator | CAST-PR | Source | 0011 | 0015 | 0037 | 0041 | Avg. |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| ULF-Loc<sub>S</sub> | ✗ | Paper<sup>†</sup> | 19.7/0.45 | 54.7/1.27 | 190/2.65 | 16.2/0.25 | 70.1/1.16 |
| ULF-Loc<sub>S</sub> | ✓ | Paper | 3.68/0.07 | 3.63/0.12 | 4.07/0.05 | 4.76/0.06 | 4.03/0.08 |
| ULF-Loc<sub>S</sub> | ✓ | Reproduced | 3.95/0.07 | 3.47/0.11 | 2.92/0.04 | 3.97/0.05 | 3.58/0.07 |

<sup>†</sup> ULF-Loc<sub>S</sub> on the paper's 30,000-iteration map.

#### **Indoor-6 (60,000 Iterations)**

| Initial pose estimator | CAST-PR | Source | 1 | 2a | 3 | 4a | 5 | 6 | Avg. |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| ACE-G | ✗ | Paper | 3.5/0.6 | 3.9/0.4 | 3.8/0.8 | 3.2/0.8 | 5.1/0.8 | 2.7/0.6 | 3.7/0.67 |
| ACE-G | ✓ | Paper | 2.9/0.5 | 3.0/0.2 | 1.8/0.4 | 2.1/0.5 | 4.0/0.7 | 1.4/0.3 | 2.6/0.42 |
| ACE-G | ✓ | Reproduced | 2.9/0.5 | 2.8/0.2 | 2.1/0.4 | 2.4/0.6 | 4.2/0.7 | 1.4/0.2 | 2.6/0.44 |
| ULF-Loc<sub>S</sub> | ✗ | Paper<sup>†</sup> | 10/1.4 | 5.3/0.5 | 6.4/0.9 | 4.4/0.8 | 8.7/1.1 | 12/2.0 | 7.8/1.12 |
| ULF-Loc<sub>S</sub> | ✓ | Paper | 5.3/0.9 | 3.2/0.2 | 2.0/0.4 | 2.4/0.6 | 4.6/0.7 | 2.2/0.4 | 3.3/0.53 |
| ULF-Loc<sub>S</sub> | ✓ | Reproduced | 4.6/0.7 | 3.1/0.2 | 2.1/0.4 | 2.5/0.6 | 4.2/0.7 | 2.0/0.3 | 3.1/0.49 |

<sup>†</sup> ULF-Loc<sub>S</sub> on the paper's 30,000-iteration map.


## Citation

```
@InProceedings{The_2026_ACCV,
    author    = {The, Kent Selwyn and Chen, Hang-Hsi and Ito, Koichi and Chen, Hwann-Tzong and Aoki, Takafumi},
    title     = {Camera-Aware Scene Tokens for Pose Refinement},
    booktitle = {Proceedings of the Asian Conference on Computer Vision (ACCV)},
    month     = {December},
    year      = {2026},
    pages     = {1135-1153}
}
```