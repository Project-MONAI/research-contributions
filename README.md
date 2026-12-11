**MONAI Research Contributions** is a space built to showcase cutting-edge research in medical AI and multimodal health models. This enables the community to see emerging research “in action” and researchers to gain visibility for their work. Building on the MONAI community’s research best practices, the repository promotes reproducibility, collaboration, and shared learning. The repository is regularly reviewed, and selected contributions that have demonstrated their popularity or relevance may be integrated into MONAI components in a second step.

Contributions are welcome! Follow the [contribution guidelines](#contribution-guidelines) below and file a pull request.

**Contents:**

- [Contributions](#contributions)
- [Contribution guidelines](#contribution-guidelines)

## Contributions

### Medical imaging

| Contribution | Description |
|---|---|
| [UNETR](UNETR/BTCV) | Vision-transformer encoder for 3D multi-organ segmentation |
| [Swin UNETR](SwinUNETR) | Swin transformer for 3D segmentation, with self-supervised pre-training |
| [SwinMM](SwinMM) | Masked multi-view self-supervised learning for 3D segmentation |
| [DAE](DAE) | Disruptive autoencoders for 3D medical image pre-training |
| [DiNTS](DiNTS) | Differentiable network topology search for 3D segmentation |
| [Auto3DSeg](auto3dseg) | Algorithm templates for automated 3D segmentation |
| [COPLE-Net](coplenet-pneumonia-lesion-segmentation) | COVID-19 pneumonia lesion segmentation in CT |
| [LAMP](lamp-automated-model-parallelism) | Automated model parallelism for large segmentation networks |
| [SkullRec](SkullRec) | CNNs for automatic craniofacial reconstruction |
| [Prostate MRI lesion segmentation](prostate-mri-lesion-seg) | MONAI Deploy app for prostate organ and lesion segmentation |

### Multimodal health models

| Contribution | Description |
|---|---|
| [HealthFormer](healthformer) | Generative transformer for longitudinal patient health trajectories |

## Contribution guidelines

1. Contributions are required to be published and have successfully undergone peer review. If the contributor is not an author of the work, no approval from the paper’s authors is required, but the contribution needs to be clearly labeled as a “Third-party contribution.”

2. The implementation should advance medical AI or multimodal health research. Use of MONAI components is encouraged where appropriate, but is not required.

3. Contributions are required to include a script (e.g., shell or Python) that makes it easy for reviewers to reproduce the paper’s main results. Any steps that cannot be automated, such as downloading datasets that require registration, should be documented in the README.

4. Under the hood, code quality does not have to match the standards of the MONAI main repository, as the Research Contributions repository aims to provide a fast track for sharing code and demonstrating cutting-edge research ideas, guided by the MONAI community’s research best practices.

5. Contributions using MONAI will be given a MONAI version tag, visible in the associated README, according to the version used. This avoids the need to maintain compatibility with subsequent MONAI releases. All contributions should document relevant software versions and dependencies to support reproducibility.
