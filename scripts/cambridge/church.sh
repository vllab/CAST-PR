conda run --no-capture-output python construction.py --config ./configs/cambridge/church.yaml

conda run --no-capture-output python localization.py --config ./configs/cambridge/church.yaml --estimator dfnet
conda run --no-capture-output python localization.py --config ./configs/cambridge/church.yaml --estimator ace
conda run --no-capture-output python localization.py --config ./configs/cambridge/church.yaml --estimator glace
conda run --no-capture-output python localization.py --config ./configs/cambridge/church.yaml --estimator ulfloc
