# Veraz

Photo restoration that runs on your own computer, in two modes that are never mixed up:

- **Rebuild** removes noise and draws the missing detail with a network trained on real photos. The result is sharp, and part of it is made up. It can also fill in cracks, scratches and stains that you mark.
- **Faithful** reduces noise, JPEG artifacts and slight blur without adding anything that contradicts the file. The result is softer and comes with measurements that show it.

Both can enlarge ×2 or ×4, and both show exactly what they changed.

![A blurred and scratched photo of a cat on the left, rebuilt on the right](docs/interface.jpg)

The interface and messages are in Spanish.

## The problem

A photo that lost detail can be cleaned or completed, not both at once. Popular enhancers complete it: where the photo has no information they fill in plausible texture, usually without saying so. That is what most people want for a family photo, and wrong for a document or evidence.

Veraz offers both and says which one was used. In rebuild mode the report warns about it, a view shows the generated detail on its own, and the PNG carries a note inside.

![The same photo in the view of what was made up: fur, whiskers and reflections in the eyes](docs/invented.jpg)

A test photo shows why it matters: the network turned a blurred "Express yourself" on a ribbon into a drawing of a spine.

## Faithful mode

No method can prove that a recovered detail is true. What can be proved is that the result **does not contradict the data**:

| Input | What is guaranteed | How |
|---|---|---|
| Noisy photo | No neighbourhood changes more than the noise level, measured or chosen | Whatever was removed beyond that is given back as detail; the average colour of each region is restored |
| JPEG | Compressing the result again gives the same stored values | Every cosine coefficient is kept inside the interval that the file's rounding allows |
| Enlarged photo | Reducing the result gives back the input | Conjugate gradient solves for the image closest to the proposal that meets that condition |
| Sharpened photo | No pixel is brighter or darker than its neighbours were, beyond 2 levels of 255 | The result is clamped to that range, so there are no halos |

The guarantee is enforced after the model runs, so it does not depend on trusting the model. [`tests/test_guarantees.py`](tests/test_guarantees.py) checks the JPEG one with a "model" that returns random pixels.

## Rebuild mode

The network is the generator of Real-ESRGAN, trained adversarially to undo blur, noise and compression at once. What Veraz adds around it:

- **Strength.** The photo is reduced before the network sees it, by 1 to 3 times. The network draws detail of about its own pixel size, so a smaller input makes it replace coarser detail too. That is what a blurred photo needs, and with the maximum strength it can change someone's features.
- **Colours and shapes come from the photo.** The average colour of every region is put back, and the report measures whether anything larger than the generated detail moved.
- **Faces.** Each face found is redrawn by GFPGAN, a network trained only on portraits, because general networks deform small eyes and mouths. Only its light and shade are used: skin and lip colours stay as in the photo. The report compares the result with the original using a face recognition network, and warns when a face was too small or blurred to be sure that it is still the same person.
- **Repair.** Marked damage is filled from its surroundings with the denoiser as prior, alternating its proposals with the pixels that are known. Unmarked pixels do not change in this step.

## What it does not do

- Faithful mode does not fill cracks, rebuild blurred faces or add texture. That requires inventing.
- Rebuild mode does not recover what was there: it draws something plausible. Do not use it to read text, to identify a person or as evidence.
- Only faces have a network of their own. Hands, hair and clothes are drawn by the general one, which can get fingers wrong.
- It does not colour black and white photos or correct faded colours.

## Install on Windows

1. [Download the project](https://github.com/wilmer-FP/veraz/archive/refs/heads/main.zip) and extract it, or clone it with Git.
2. Run `instalar.bat`. It installs [uv](https://docs.astral.sh/uv/) if needed, Python 3.13, the PyTorch build that suits your graphics card, and the models (589 MB).
3. Run `iniciar.bat`. The interface opens in your browser at `http://127.0.0.1:8765`.

On Linux or macOS:

```sh
uv venv --python 3.13
uv pip install --torch-backend=auto -e .
.venv/bin/veraz download
.venv/bin/veraz open
```

An NVIDIA GPU is used when there is one. Without it everything works, more slowly: about three minutes per megapixel to rebuild a photo on two cores, and more if there is damage to fill.

Photos never leave the computer. The server listens on `127.0.0.1` only, rejects requests from other sites, and keeps the last four photos in memory, never on disk. The internet is used once, to download the models.

## Command line

```sh
veraz fix photo.jpg --rebuild 1.5        # rebuild; from 1 (fine detail) to 4 (coarse)
veraz fix photo.jpg --rebuild 1.5 --mask damage.png   # white where there is damage
veraz fix photo.jpg                      # faithful; writes photo_veraz.png
veraz fix photo.jpg --noise 8 --sharpen 0.4   # set by hand, for grain it does not detect
veraz fix photo.jpg --scale 2 --report   # also the report and what changed
veraz analyse photo.jpg                  # measured noise and compression
```

Results are PNG: saving them as JPEG would undo the JPEG guarantee.

## How the faithful mode works

```
file ──> analysis ──> cleaning (noise or JPEG) ──> size and sharpness ──> report
            │                    │                          │
            │                    └──── prior ⇄ consistency ─┘
            └── nothing to correct: the original is returned
```

**Analysis** ([`noise.py`](src/veraz/noise.py)). Camera noise is not white: demosaicing and JPEG correlate neighbouring pixels, so measuring it only at full resolution misses most of it. Veraz measures it on an image pyramid, in the quietest blocks of each level, and cleans from the coarsest level to the finest.

**Prior** ([`priors.py`](src/veraz/priors.py)). A denoiser that proposes a cleaner image: DRUNet or FFDNet, both trained with a pixel-wise loss and no adversarial term, so when in doubt they smooth instead of making texture up. Total variation, solved with the Chambolle–Pock method, is the baseline that needs no network.

**Consistency** ([`jpeg.py`](src/veraz/jpeg.py), [`operators.py`](src/veraz/operators.py), [`fidelity.py`](src/veraz/fidelity.py)). Pulls each proposal back to what the file allows. Alternating the two steps is known as Plug-and-Play restoration: one denoiser solves several problems, and only the consistency step changes.

**Report**. The measurements shown next to the result: how much was removed against the noise measured, whether it follows the outlines of the picture, colour shift, agreement with the JPEG or with the original size, and halos.

## Results

Measured with [`benchmarks/run.py`](benchmarks/run.py) and default options; the full tables and conditions are in [`docs/benchmarks.md`](docs/benchmarks.md).

| | Before | After |
|---|---|---|
| Moderate camera noise | 34.41 dB | 36.54 dB |
| Strong camera noise | 29.30 dB | 33.05 dB |
| JPEG quality 20 | 28.09 dB | 29.35 dB |
| Enlarge ×2, against bicubic | 27.65 dB | 29.31 dB |

Average PSNR over six Kodak photos with simulated degradations, in faithful mode. Of the 24 clean photos in that set, 21 come back untouched.

| Blurred and noisy photo | Input | Faithful | Rebuilt |
|---|---|---|---|
| Sharpness, against the real photo | 31 % | 25 % | 79 % |
| PSNR | 25.66 dB | 25.24 dB | 27.35 dB |

## Development

```sh
uv pip install --torch-backend=auto -e . --group dev
pytest
ruff check . && ruff format --check . && mypy
```

The tests that need the models are skipped if they are not downloaded; `VERAZ_REQUIRE_MODELS=1` makes them fail instead. CI runs both ways, on Linux and Windows.

## Limitations

- 8 bits per channel. RAW, HEIC, CMYK and 16-bit files are not read.
- Noise is assumed similar across the photo. Collages, or photos whose shadows were strongly lifted, are cleaned according to their quietest part.
- Very dense texture (gravel, foliage, water) can be taken for noise and lose some detail. The "removed" view shows it; lower the noise level.
- Noise already smoothed by the camera is underestimated on purpose, so that texture is not mistaken for it. Many phone photos and screenshots measure as clean for this reason: set the level by hand.
- In JPEGs whose size is not a multiple of 8 (16 with reduced colour), the guarantee is approximate in the blocks cut by the border.
- Sharpening is chosen by hand and only undoes slight blur: neither camera shake nor strong defocus. The report warns when the photo was not that blurred.
- Real photos were not benchmarked: there is no clean version to compare them with. The camera noise in the tables is simulated.

## Licence and credits

The code is under the [MIT licence](LICENSE). The model weights belong to their authors and keep their own licences: MIT, BSD-3-Clause and Apache-2.0. **The face model, GFPGAN, is limited to non-commercial use**; for commercial work turn off «Mejorar caras» or do not install it. [THIRD_PARTY.md](THIRD_PARTY.md) has the details.

- K. Zhang, W. Zuo, L. Zhang. *FFDNet: Toward a Fast and Flexible Solution for CNN-Based Image Denoising*. IEEE TIP, 2018.
- K. Zhang et al. *Plug-and-Play Image Restoration with Deep Denoiser Prior*. IEEE TPAMI, 2021.
- X. Wang, L. Xie, C. Dong, Y. Shan. *Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data*. ICCVW, 2021.
- X. Wang, Y. Li, H. Zhang, Y. Shan. *Towards Real-World Blind Face Restoration with Generative Facial Prior*. CVPR, 2021.
- A. Chambolle, T. Pock. *A First-Order Primal-Dual Algorithm for Convex Problems with Applications to Imaging*. JMIV, 2011.
- J. Immerkær. *Fast Noise Variance Estimation*. CVIU, 1996.
