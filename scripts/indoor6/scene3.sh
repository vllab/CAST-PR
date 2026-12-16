conda run --no-capture-output -n Tohoku python construction.py --config ./configs/indoor6/scene3.yaml

conda run --no-capture-output -n Tohoku python localization.py --config ./configs/indoor6/scene3.yaml --estimator ace-g
conda run --no-capture-output -n Tohoku python localization.py --config ./configs/indoor6/scene3.yaml --estimator ulfloc
