conda run --no-capture-output python construction.py --config ./configs/7scenes/head.yaml

conda run --no-capture-output python localization.py --config ./configs/7scenes/head.yaml --estimator dfnet
conda run --no-capture-output python localization.py --config ./configs/7scenes/head.yaml --estimator marepo
conda run --no-capture-output python localization.py --config ./configs/7scenes/head.yaml --estimator ace
conda run --no-capture-output python localization.py --config ./configs/7scenes/head.yaml --estimator glace
conda run --no-capture-output python localization.py --config ./configs/7scenes/head.yaml --estimator ulfloc
