conda run --no-capture-output python construction.py --config ./configs/7scenes/pumpkin.yaml

conda run --no-capture-output python localization.py --config ./configs/7scenes/pumpkin.yaml --estimator dfnet
conda run --no-capture-output python localization.py --config ./configs/7scenes/pumpkin.yaml --estimator marepo
conda run --no-capture-output python localization.py --config ./configs/7scenes/pumpkin.yaml --estimator ace
conda run --no-capture-output python localization.py --config ./configs/7scenes/pumpkin.yaml --estimator glace
conda run --no-capture-output python localization.py --config ./configs/7scenes/pumpkin.yaml --estimator ulfloc
