conda run --no-capture-output -n Tohoku python construction.py --config ./configs/indoor6/scene4a.yaml

conda run --no-capture-output -n Tohoku python localization.py --config ./configs/indoor6/scene4a.yaml --estimator ace-g
conda run --no-capture-output -n Tohoku python localization.py --config ./configs/indoor6/scene4a.yaml --estimator ulfloc
