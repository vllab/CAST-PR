conda run --no-capture-output python construction.py --config ./configs/7scenes/office.yaml

conda run --no-capture-output python localization.py --config ./configs/7scenes/office.yaml --estimator dfnet
conda run --no-capture-output python localization.py --config ./configs/7scenes/office.yaml --estimator marepo
conda run --no-capture-output python localization.py --config ./configs/7scenes/office.yaml --estimator ace
conda run --no-capture-output python localization.py --config ./configs/7scenes/office.yaml --estimator glace
conda run --no-capture-output python localization.py --config ./configs/7scenes/office.yaml --estimator ulfloc
