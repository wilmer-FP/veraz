# Benchmarks

PSNR (dB) / SSIM against the clean photo, averaged. Higher is better. Everything runs with the default options: Veraz is not told how much noise there is.

| Cleaning | Input | tv | ffdnet | drunet |
|---|---|---|---|---|
| White noise, 15/255 | 24.71 / 0.574 | 28.90 / 0.813 | 32.73 / 0.901 | 33.13 / 0.905 |
| Camera noise, moderate | 34.41 / 0.892 | 34.97 / 0.928 | 35.89 / 0.940 | 36.54 / 0.947 |
| Camera noise, strong | 29.30 / 0.752 | 31.67 / 0.872 | 32.63 / 0.891 | 33.05 / 0.898 |
| Camera noise, strong, saved as JPEG 92 | 28.27 / 0.741 | 29.87 / 0.842 | 29.84 / 0.844 | 29.87 / 0.842 |
| JPEG 20 | 28.09 / 0.823 | 28.70 / 0.829 | 29.32 / 0.845 | 29.35 / 0.848 |
| JPEG 50 | 31.12 / 0.896 | 31.70 / 0.901 | 32.25 / 0.913 | 32.32 / 0.914 |

| Size and sharpness | Bicubic / input | tv | ffdnet |
|---|---|---|---|
| Enlarge x2 | 27.65 / 0.832 | 28.56 / 0.870 | 29.31 / 0.882 |
| Enlarge x4 | 23.89 / 0.628 | 24.34 / 0.665 | 24.49 / 0.672 |
| Blur of 1 px and light grain | 27.17 / 0.806 | 29.20 / 0.860 | 29.70 / 0.881 |

Cleaning time per megapixel: tv 4.2 s, ffdnet 4.3 s, drunet 39.2 s.

## Rebuild mode

Four photos (05, 09, 15, 19), 384 × 384 crops. Sharpness is the strength of the gradients against those of the clean photo.

| Degradation | | Input | Faithful | Rebuilt, 1 | Rebuilt, 1.5 | Rebuilt, 2 |
|---|---|---|---|---|---|---|
| Camera noise, strong, JPEG 92 | PSNR / SSIM | 29.14 / 0.723 | 31.24 / 0.851 | 30.15 / 0.878 | 29.80 / 0.868 | |
| Blur of 2 px, noise 4/255, JPEG 85 | PSNR / SSIM | 25.66 / 0.708 | 25.24 / 0.693 | | 27.35 / 0.789 | 27.62 / 0.787 |
| Blur of 2 px, noise 4/255, JPEG 85 | Sharpness | 31 % | 25 % | | 79 % | 72 % |

With noise alone, the faithful mode stays closer to the original pixel by pixel. With blur, the rebuilt photo is both sharper and closer: the edges it draws are mostly where the real ones were. In the blurred case the faithful mode was asked to remove noise of 8/255 and nothing else.

These are averages over whole photos. They say nothing about small text or faces, where a small error changes the meaning.

### Faces

Similarity to the real photo according to a face recognition network (1 is identical; above 0.36 it considers them the same person). Two Kodak photos, blurred by 2 to 2.5 px with noise 5/255 and JPEG 80.

| Photo | Face size | Damaged | Rebuilt | Rebuilt, with face network |
|---|---|---|---|---|
| 04 | about 125 px between the eyes | 0.94 | 0.91 | 0.94 |
| 18 | about 21 px between the eyes | 0.55 | 0.61 | 0.59 |

The face network makes faces look far more natural, but it does not recover identity: in the small face, neither version gets closer to the real person. That is what the similarity warning in the report is for.

RestoreFormer was tried as well and dropped: it deformed the nose of a tilted, blurred face and scored lower PSNR than GFPGAN on both close-ups.

## Conditions

- Six photos from the Kodak set (one in four: 01, 05, 09, 13, 17, 21), 768 × 512 pixels.
- Two-core CPU without GPU, Python 3.13, PyTorch 2.16. The times depend on the machine; the scores do not.
- Camera noise is simulated: photon and read noise on a Bayer sensor, demosaicing, gamma and, in one row, JPEG. The reference is the same photo through the same process without noise.
- Enlarging starts from a version reduced with the same bicubic filter that Veraz assumes, and sharpening from a Gaussian blur of known size plus noise of 1.5/255. With real photos neither is known exactly, so expect less.
- `drunet` is missing from the second table because Veraz always uses the small network there.

## Reading them

- Every engine beats the input in every row. That was not so at first: with moderate noise, FFDNet scored below the noisy photo (33.9 against 34.4 dB), because it also removed detail. Giving back what the noise level cannot explain fixed it.
- Sharpening used to invert the blur exactly. It scored 35.6 dB on a blur without grain, and ruined real photos: with 1.5/255 of grain it fell below the blurred input (25.4 against 30.5 dB on three photos). It now trusts the input less and cannot create halos.
- The averages hide the hardest case. In photo 13, all rocks and water, texture is taken for noise and FFDNet still ends below the input (32.3 against 34.4 dB with moderate noise, in the test that led to the current settings).
- Once noise has gone through JPEG, the three engines are equal: most of the remaining error is detail the file no longer has.
- Of the 24 clean photos in the set, 21 are returned untouched. Three with dense texture (13, 14 and 18) are wrongly found to be noisy.

## Reproduce

```sh
python benchmarks/run.py FOLDER_WITH_KODAK_PNGS --every 4
```
