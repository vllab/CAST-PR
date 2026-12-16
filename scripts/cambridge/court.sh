conda run --no-capture-output python construction.py --config ./configs/cambridge/court.yaml

conda run --no-capture-output python localization.py --config ./configs/cambridge/court.yaml --estimator ace
conda run --no-capture-output python localization.py --config ./configs/cambridge/court.yaml --estimator ulfloc
