conda run --no-capture-output -n Tohoku python construction.py --config ./configs/cambridge/shop.yaml

conda run --no-capture-output -n Tohoku python localization.py --config ./configs/cambridge/shop.yaml --estimator dfnet
conda run --no-capture-output -n Tohoku python localization.py --config ./configs/cambridge/shop.yaml --estimator ace
conda run --no-capture-output -n Tohoku python localization.py --config ./configs/cambridge/shop.yaml --estimator glace
conda run --no-capture-output -n Tohoku python localization.py --config ./configs/cambridge/shop.yaml --estimator ulfloc
