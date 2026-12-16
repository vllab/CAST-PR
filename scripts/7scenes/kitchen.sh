conda run --no-capture-output python construction.py --config ./configs/7scenes/kitchen.yaml

conda run --no-capture-output python localization.py --config ./configs/7scenes/kitchen.yaml --estimator dfnet
conda run --no-capture-output python localization.py --config ./configs/7scenes/kitchen.yaml --estimator marepo
conda run --no-capture-output python localization.py --config ./configs/7scenes/kitchen.yaml --estimator ace
conda run --no-capture-output python localization.py --config ./configs/7scenes/kitchen.yaml --estimator glace
conda run --no-capture-output python localization.py --config ./configs/7scenes/kitchen.yaml --estimator ulfloc
