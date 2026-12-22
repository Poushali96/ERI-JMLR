# Data sources

Raw data sets are not stored in this repository.

| Data | Used in | Source |
|---|---|---|
| CIFAR-10 | Main paper | Downloaded by the scripts |
| ImageNetV2, matched frequency | Main paper | Recht et al. (2019) |
| MNIST | Main paper (Quantus benchmark) | Downloaded through torchvision |
| Digits, Breast Cancer (WDBC), Wine | Main paper | Included in scikit-learn |
| UCI HAR, UCI EEG Eye State | Main paper, Online Appendix | UCI Machine Learning Repository |
| Mauna Loa carbon dioxide, US macroeconomic series | Extended notes | Included in Statsmodels |
| NordicDat | Online Appendix, extended notes | https://zenodo.org/records/10964584 |
| CICV5G | Extended notes | https://github.com/zxr805/CICV5G |

NordicDat and CICV5G were collected by others and are not redistributed. `NETWORK_INPUT_SHA256SUMS.txt` identifies the exact input files. To rerun the network studies, place the files at the paths listed there and run `python scripts/verify_checksums.py NETWORK_INPUT_SHA256SUMS.txt`. Follow the terms of each source.
