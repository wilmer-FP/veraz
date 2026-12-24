# Third-party material

The code in this repository is under the [MIT licence](LICENSE). It was written for this project from the papers and the layout of the published weights. The weights and the typeface belong to their authors and keep their own licences, which are in [`licenses/`](licenses/).

## Model weights

They are not stored in the repository. `veraz download` gets them and checks each one against the SHA-256 pinned in [`src/veraz/weights.py`](src/veraz/weights.py).

| File | Size | Used for | Author | Licence |
|---|---:|---|---|---|
| `drunet_color.pth` | 130.6 MB | Cleaning noise and JPEG, filling damage | [KAIR](https://github.com/cszn/KAIR), Kai Zhang | [MIT](licenses/KAIR.txt) |
| `ffdnet_color.pth` | 3.4 MB | Enlarging, sharpening, large photos | [KAIR](https://github.com/cszn/KAIR), Kai Zhang | [MIT](licenses/KAIR.txt) |
| `RealESRGAN_x4plus.pth` | 67.0 MB | Rebuilding detail | [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), Xintao Wang | [BSD-3-Clause](licenses/Real-ESRGAN.txt) |
| `face_detection_yunet_2023mar.onnx` | 0.2 MB | Finding faces | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), Shiqi Yu | [MIT](licenses/YuNet.txt) |
| `face_recognition_sface_2021dec.onnx` | 38.7 MB | Checking that a face still looks like itself | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | [Apache-2.0](licenses/SFace.txt) |
| `GFPGANv1.4.pth` | 348.6 MB | Redrawing faces | [GFPGAN](https://github.com/TencentARC/GFPGAN), Tencent | [Apache-2.0, except some components](licenses/GFPGAN.txt) |

All but the last are also attached, unchanged, to the [`models-v1`](https://github.com/wilmer-FP/veraz/releases/tag/models-v1) release of this repository, so that Veraz keeps working if a link disappears. A [workflow](.github/workflows/models.yml) copies them from their authors and checks them.

**GFPGAN is limited to non-commercial use.** Its licence excludes two components from Apache-2.0: StyleGAN2, under NVIDIA's licence for research or evaluation, and DFDNet, under CC BY-NC-SA 4.0. That is why this repository does not redistribute it: it is always downloaded from its authors. For commercial work, do not install it, or turn off «Mejorar caras» (`--no-faces`).

## Other

- The typeface [Archivo](https://github.com/Omnibus-Type/Archivo) is under the [SIL Open Font License](src/veraz/static/archivo-LICENSE.txt).
- The photo in the screenshots is Chelsea the cat, by Stefan van der Walt, from [scikit-image](https://scikit-image.org/) (CC0). It was blurred, given noise and scratched for the example.
