conda run --no-capture-output python construction.py --config ./configs/7scenes/chess.yaml

conda run --no-capture-output python localization.py --config ./configs/7scenes/chess.yaml --estimator dfnet
conda run --no-capture-output python localization.py --config ./configs/7scenes/chess.yaml --estimator marepo
conda run --no-capture-output python localization.py --config ./configs/7scenes/chess.yaml --estimator ace
conda run --no-capture-output python localization.py --config ./configs/7scenes/chess.yaml --estimator glace
conda run --no-capture-output python localization.py --config ./configs/7scenes/chess.yaml --estimator ulfloc
