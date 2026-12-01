# Reliability ranking of gradient-based explanations for a dermoscopic image classifier using spatial features and audited interventions

**Eduard Kinshakov · Yuliia Parfenenko**

[View the notebook](Reliability_ranking_of_gradient_based_explanations.ipynb) · [Browse the Python source](src/) · [Cite this repository](CITATION.cff)

This study ranks the reliability of gradient-based explanations for a frozen EfficientNet-B0 classifier. A random forest selects a fixed-area candidate mask for each image and predicts its risk of failure. The selector uses spatial and intervention features available without a reference mask at inference. The outcome combines agreement with the reference lesion, probability changes under area-matched perturbations, and map validity.

![Workflow from a dermoscopic image through the frozen classifier, candidate maps and masks, and the random forest to a selected mask and risk score](figures/method_overview.png)

## Results

The table reports area under the risk–coverage curve (AURC). Lower values indicate better selective performance. Values are mean ± standard deviation over five selector splits.

| Policy | ISIC 2017 (593 images) | PH² (200 images) |
| --- | ---: | ---: |
| **Adaptive selector** | **0.405 ± 0.010** | **0.328 ± 0.020** |
| Fixed candidate with learned risk scoring | 0.556 ± 0.013 | 0.453 ± 0.027 |
| Adaptive Gaussian control | 0.518 ± 0.025 | 0.495 ± 0.040 |
| Grad-CAM with classifier confidence | 0.733 ± 0.007 | 0.621 ± 0.015 |

![AURC, mean IoU and joint failure by policy on ISIC 2017 and PH²](figures/dataset_comparison.png)

The PH² runs used the frozen ISIC-trained classifier and selectors. Removing the spatial feature group increased AURC on both datasets. Removing `prior_overlap` alone left AURC approximately unchanged. The ISIC test set was examined in earlier iterations, so the reported ISIC results are exploratory. The calibrated policy had zero coverage at a 20% risk budget.

## Review or reproduce

**Review the measured outputs.** Open the [notebook](Reliability_ranking_of_gradient_based_explanations.ipynb) in GitHub or a local Jupyter viewer. The aggregate tables and figures are embedded. Individual dermoscopic images are excluded from the public preview.

**Replay or recompute.** Use Python 3.11 and the pinned dependencies in the authors’ separate `Skin_Lesion_Adaptive_XAI_Reproducibility.zip` package. Ask the corresponding author for the archive if it has not been supplied with the manuscript.

1. Extract the archive into the notebook directory. The notebook expects `data/` and `results/` there. The archive supplies the frozen model checkpoint, role assignments, fitted selectors, protocol, and measured outputs.
2. Install the archive’s dependencies with `python -m pip install -r requirements_reproduction.txt`, then open the notebook from that directory.
3. Keep `RUN_MISSING_STAGES = False` to replay archived results. Set it to `True` to compute missing stages. The runner uses the frozen completion records to avoid rerunning completed evaluations.

The [Python modules](src/) mirror the notebook's module cells. The eight core modules match the SHA-256 checksums recorded in the frozen protocol.

## Data sources

- [ISIC 2017 Skin Lesion Analysis Challenge](https://challenge.isic-archive.com/landing/2017/).
- [PH² database, ADDI project](https://www.fc.up.pt/addi/ph2%20database.html).

Obtain images and annotations from the original dataset providers.
