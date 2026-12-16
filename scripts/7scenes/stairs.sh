conda run --no-capture-output python construction.py --config ./configs/7scenes/stairs.yaml

conda run --no-capture-output python localization.py --config ./configs/7scenes/stairs.yaml --estimator dfnet
conda run --no-capture-output python localization.py --config ./configs/7scenes/stairs.yaml --estimator marepo
conda run --no-capture-output python localization.py --config ./configs/7scenes/stairs.yaml --estimator ace
conda run --no-capture-output python localization.py --config ./configs/7scenes/stairs.yaml --estimator glace
conda run --no-capture-output python localization.py --config ./configs/7scenes/stairs.yaml --estimator ulfloc
