conda run --no-capture-output -n Tohoku python construction.py --config ./configs/indoor6/scene1.yaml

conda run --no-capture-output -n Tohoku python localization.py --config ./configs/indoor6/scene1.yaml --estimator ace-g
conda run --no-capture-output -n Tohoku python localization.py --config ./configs/indoor6/scene1.yaml --estimator ulfloc
