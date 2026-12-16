conda run --no-capture-output -n Tohoku python construction.py --config ./configs/mars/41.yaml --iterations 60000 --feature_lr 0.0005 --aggregator_lr 0.0005

conda run --no-capture-output -n Tohoku python localization.py --config ./configs/mars/41.yaml --estimator ulfloc
