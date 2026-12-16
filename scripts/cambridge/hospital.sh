conda run --no-capture-output python construction.py --config ./configs/cambridge/hospital.yaml

conda run --no-capture-output python localization.py --config ./configs/cambridge/hospital.yaml --estimator dfnet
conda run --no-capture-output python localization.py --config ./configs/cambridge/hospital.yaml --estimator ace
conda run --no-capture-output python localization.py --config ./configs/cambridge/hospital.yaml --estimator glace
conda run --no-capture-output python localization.py --config ./configs/cambridge/hospital.yaml --estimator ulfloc
