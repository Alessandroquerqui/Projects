# Technical Solution: WSENSE Underwater Neural Compression Challenge

**Competition:** WSENSE Training Camp at Sapienza University of Rome (Kaggle) — September 2026  
**Team:** Alessandro Querqui, Leonardo Paiella, Axel Romanelli  
**Final Result:** **1st place out of 27 teams** — Private Leaderboard Score: **1.2446** (Organisers' baseline reference: 1.00; Public Leaderboard: 1.2426)

---

## 1. Problem Formulation & Evaluation Metrics

Underwater acoustic and optical communication links suffer from severely constrained bandwidth. The goal of this challenge was to build learned image codecs capable of extreme compression ratios while preserving visual and structural fidelity on underwater imagery across three distinct tasks:

1. **Task 1 — Single-Image Learned Compression:** Find the optimal rate–distortion operating point for individual underwater images.
2. **Task 2 — Fixed Byte-Budget Compression:** Compress every image strictly within a specified byte limit (`budget_bytes`, including all headers and metadata). Any payload exceeding the budget defaults to a compression ratio of 1 (uncompressed).
3. **Task 3 — Same-Scene Group Compression:** Compress batches of images captured from the same underwater scene jointly, exploiting inter-frame redundancy.

### Scoring Function
For an uncompressed uint8 RGB image of dimensions $H \times W$ (reference size $3HW$ bytes), fidelity and compression are measured after full decoding and resampling back to native resolution:

$$\mathrm{PSNR} = 10 \log_{10}\left(\frac{255^2}{\mathrm{MSE}}\right), \qquad \mathrm{CR} = \mathrm{clip}\left(\frac{3HW}{|\mathrm{payload}|}, 1, 5000\right)$$

Structural similarity ($\mathrm{MS\text{-}SSIM}$) is computed across 5 scales using an $11 \times 11$ Gaussian window ($\sigma = 1.5$). Each task score averages three normalized components against task-specific reference targets ($P_{\text{ref}}, M_{\text{ref}}, CR_{\text{ref}}$), and the final competition score is the unweighted mean across the three tasks:

| Task | $P_{\text{ref}}$ (dB) | $M_{\text{ref}}$ | $CR_{\text{ref}}$ |
| :--- | :---: | :---: | :---: |
| **Task 1 (Single Image)** | 34.0 | 0.975 | 120 |
| **Task 2 (Byte Budget)** | 30.0 | 0.930 | 400 |
| **Task 3 (Scene Group)** | 34.0 | 0.975 | 150 |

---

## 2. Core Methodology: Real-Bitstream Operating-Point Search

Rather than designing a new neural network from scratch, we built a **deterministic, content-adaptive operating-point selector** on top of a portfolio of strong pretrained neural codecs and domain-adapted decoders.
