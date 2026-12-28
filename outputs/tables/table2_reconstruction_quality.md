### TABLE II
### RECONSTRUCTION QUALITY AT RATE BUDGET 1/8 (AVERAGE OVER LTE/5G FADING)

| Method                            |   PSNR (dB) ↑ |   SSIM ↑ |   LPIPS ↓ |   Simulated PSNR (dB) |   Simulated SSIM |   Simulated LPIPS |
|:----------------------------------|--------------:|---------:|----------:|----------------------:|-----------------:|------------------:|
| Uniform DeepJSCC                  |          28.4 |    0.821 |     0.214 |                 27    |            0.66  |             0.27  |
| Saliency-guided JPEG              |          27.1 |    0.793 |     0.246 |                 24.52 |            0.611 |             0.288 |
| Saliency-guided fixed-rate SemCom |          28.9 |    0.846 |     0.198 |                 27.9  |            0.724 |             0.24  |
| Proposed                          |          29.6 |    0.874 |     0.172 |                 28.75 |            0.806 |             0.22  |