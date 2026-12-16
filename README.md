# **CAST-PR: Camera-Aware Scene Tokens for Pose Refinement**

![CAST-PR Teaser (ACCV 2026)](./assets/teaser.png)
![CAST-PR Teaser Legend (ACCV 2026)](./assets/teaser_legend.png)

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

### Citation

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