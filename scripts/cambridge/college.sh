conda run --no-capture-output python construction.py --config ./configs/cambridge/college.yaml

conda run --no-capture-output python localization.py --config ./configs/cambridge/college.yaml --estimator dfnet
conda run --no-capture-output python localization.py --config ./configs/cambridge/college.yaml --estimator ace
conda run --no-capture-output python localization.py --config ./configs/cambridge/college.yaml --estimator glace
conda run --no-capture-output python localization.py --config ./configs/cambridge/college.yaml --estimator ulfloc
