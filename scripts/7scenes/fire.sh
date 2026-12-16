conda run --no-capture-output python construction.py --config ./configs/7scenes/fire.yaml

conda run --no-capture-output python localization.py --config ./configs/7scenes/fire.yaml --estimator dfnet
conda run --no-capture-output python localization.py --config ./configs/7scenes/fire.yaml --estimator marepo
conda run --no-capture-output python localization.py --config ./configs/7scenes/fire.yaml --estimator ace
conda run --no-capture-output python localization.py --config ./configs/7scenes/fire.yaml --estimator glace
conda run --no-capture-output python localization.py --config ./configs/7scenes/fire.yaml --estimator ulfloc
