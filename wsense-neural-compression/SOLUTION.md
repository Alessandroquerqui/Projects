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

```text
Input Image / Scene
│
▼
┌──────────────────────────────────────────────────────────┐
│  Candidate Grid (Model, Scale, Quantisation Step, Mode)  │
└───────────────────────────┬──────────────────────────────┘
                            │  For each candidate:
                            ▼
1. Downscale & pad input image
2. Neural encode ──► Real entropy-coded bitstream (bytes)
3. Discard immediately if len(payload) > effective_budget
4. Decode bitstream ──► Unpad & resample to native (H, W)
5. Apply transmitted per-channel RGB bias correction
6. Compute exact PSNR, MS-SSIM, and CR from true payload size
                            │
                            ▼
┌──────────────────────────────────────────────────────────┐
│  Rank by: (Quality Constraints Met, Empirical Proxy, -Size)│
└───────────────────────────┬──────────────────────────────┘
                            │
                            ▼
                 Optimal Binary Payload

### Key Design Principles
* **True Bitstream Evaluation (No Likelihood Approximations):** Many learned compression pipelines estimate bitrate via latent cross-entropy ($-\log_2 p(\hat{y})$). Instead, our encoder executes a real entropy encode/decode round-trip for every candidate configuration, counting the exact byte length of the serialized binary container (model ID, native/working dimensions, quantization step, latent shapes, RGB bias offsets, and entropy stream).
* **Encoder-Only Search & Strict Isolation:** The encoder uses the ground-truth image solely to select the best configuration. At decode time, the decoder receives **only** the transmitted binary payload and shared model weights, running in an isolated worker process.
* **Selection Ranking & Quality Guardrails:** Candidates are ranked lexicographically by `(quality_ok, proxy, -payload_bytes)`:
  1. **Quality guardrail (`quality_ok`):** Enforces $18.0 \le \mathrm{PSNR} \le 45.0\text{ dB}$ and $\mathrm{MS\text{-}SSIM} \ge 0.60$ (with automatic fallback scales if no primary candidate qualifies).
  2. **Empirical rate–distortion proxy:**
     $$J = 0.3\,\frac{\overline{\mathrm{PSNR}}}{P_{\text{ref}}} + 0.3\,\frac{\overline{\mathrm{MS\text{-}SSIM}}}{M_{\text{ref}}} + 0.4\,\frac{\log(\overline{\mathrm{CR}})}{\log(CR_{\text{ref}})}$$
     Slightly weighting the logarithmic compression term ($0.4$) encouraged aggressive bandwidth savings when visual fidelity remained high.
  3. **Tie-breaker:** Smallest payload size in bytes.
* **Color Bias Compensation:** Because underwater imagery exhibits strong channel-specific attenuation (red absorption, blue/green dominance) and downscaling/quantization can introduce mean intensity shifts, our binary container optionally transmits 3 quantized per-channel RGB mean offsets (step size $0.25$ uint8 levels) to align decoded color balance at negligible byte cost.

---

## 3. Model Portfolio & Domain Adaptation

Credibility in applied machine learning requires clearly distinguishing external pretrained weights from team-developed training and engineering. We combined 10 checkpoints across 3 model families:

| Model Key | Base Architecture & Source | Provenance | Role in Pipeline |
| :--- | :--- | :--- | :--- |
| `im_mse_q1`, `im_mse_q2` | CompressAI `mbt2018-mean` (MSE, $q \in \{1, 2\}$) | **Public pretrained** | Fast single-image baselines & scene references |
| `im_msssim_q1` | CompressAI `mbt2018-mean` (MS-SSIM, $q=1$) | **Public pretrained** | Perceptual/structural single-image candidate |
| `ft_im_mse_q1` | CompressAI `mbt2018-mean` (MSE, $q=1$) | **Decoder fine-tuned by us** | Underwater-adapted MSE image & scene codec |
| `ft_im_msssim_q1` | CompressAI `mbt2018-mean` (MS-SSIM, $q=1$) | **Decoder fine-tuned by us** | Underwater-adapted structural image & scene codec |
| `vid_mse_q1`, `vid_mse_q2` | CompressAI `ssf2020` (Scale-Space Flow) | **Public pretrained** | Neural video coding for dynamic Task 3 scenes |
| `hpcm_1b` | HPCM-1B ($\lambda = 0.0483$, MSE) | **Public pretrained** (Flickr2W) | High-efficiency hierarchical context image/scene codec |
| `hpcm_large_mse` | HPCM-Large ($\lambda = 0.0018$, MSE) | **Public pretrained** (Flickr2W) | Low-bitrate high-fidelity image/scene codec |
| `hpcm_large_ms` | HPCM-Large ($\lambda = 2.4$, MS-SSIM) | **Public pretrained** (Flickr2W) | Low-bitrate perceptual image/scene codec |

### Underwater Decoder Fine-Tuning (`ft_im_*`)
To adapt CompressAI models to underwater lighting, turbidity, and color distributions without altering bitstream syntax or retraining entropy tables:
* **Frozen Backbone:** Encoder ($g_a$), hyperprior ($h_a, h_s$), and entropy bottleneck / Gaussian conditional probability models were kept **completely frozen**. Only the synthesis transform (decoder $g_s$) was updated.
* **Training Setup:** Sampled up to 240 images across the competition training splits (resized to max side 768 px, min side 256 px), trained on random $256 \times 256$ crops (batch size 6, random horizontal flips) using Adam ($\text{lr} = 2 \times 10^{-5}$, gradient norm clipped at $1.0$) for up to 800 steps.
* **Hybrid Loss:**
  $$\mathcal{L} = 100 \cdot \mathrm{MSE}(x, \hat{x}) + \big(1 - \mathrm{MS\text{-}SSIM}(x, \mathrm{clip}(\hat{x}, 0, 1))\big)$$

### Integrating HPCM into the Codec Contract
We integrated Hierarchical Progressive Context Model (`HPCM-1B` and `HPCM-Large`) checkpoints via a custom adapter:
* Applied dynamic reflection/zero padding to multiples of 256 pixels as required by HPCM's progressive context blocks, storing true unpadded dimensions in our outer container header.
* Handled legacy checkpoint compatibility (initializing unregistered `adaptive_params_list` buffers to ones as in pre-`bfd3514` upstream releases while enforcing `strict=True` on all learned weights) and regenerated 60 log-spaced entropy CDF tables ($\in [0.12, 64]$) paired with the compiled rANS C++ coder.

---

## 4. Task-Specific Strategies

### Task 1: Single-Image Compression (54 Candidates)
* Searches across `mbt2018-mean` (original and fine-tuned) and all three `HPCM` checkpoints.
* Varies input downsampling scales ($0.0625$ to $0.35$) and latent quantization step multipliers (`qstep` $\in \{1.0, 1.25, 1.5, 1.75, 2.0, 2.5\}$ for CompressAI models, dividing latents/scales/means at encode time and rescaling prior to $g_s$ at decode time).

### Task 2: Fixed Byte-Budget Compression (85 Candidates)
* Evaluates a denser grid covering scales up to $1.0$ (full native resolution for `HPCM-Large`) and finer quantization steps.
* **Strict Budget Filtering:** Every candidate's complete binary payload (including container headers and bias metadata) is checked against $\min(\text{budget\_bytes}, 5500)$ prior to ranking.
* *Design Note on the 5,500-Byte Cap:* During early development, we introduced a conservative `BUDGET_CAP = 5500` bytes. While the evaluation harness later passed a `16,384`-byte budget, keeping the conservative cap yielded high compression ratios while comfortably clearing quality thresholds (see Section 6 for ablation details).

### Task 3: Same-Scene Group Compression (13 Candidates)
To exploit spatial and temporal correlation across frames of the same underwater scene without cross-image leakage, we evaluated two competing paradigms per scene and selected the one with the best **scene-amortized rate–distortion score** (total scene pixels divided by total bytes across all group payloads):

1. **Shared Reference + Quantized Residual Grids (11 configurations):**
   * Computes the pixel-wise scene mean image $x_0$ and compresses it once using a high-efficiency neural image codec (`ft_im_msssim_q1`, `ft_im_mse_q1`, `im_mse_q2`, or `HPCM`).
   * **Crucial Decoder-Sync Detail:** Residuals are computed against the *decoded* reference $\hat{x}_0$ (never the uncompressed original $x_0$) in signed `int16` arithmetic to prevent uint8 wrap-around and quantization drift.
   * Transmits a coarse shared correction grid (`common_grid` $\in \{16, 24, 32\}$) plus a per-frame residual grid (`frame_grid` $\in \{8, 16\}$) quantized at step size $4$. All grid bytes are fully accounted for in the scene payload.
2. **Neural Video Coding via SSF2020 (2 configurations):**
   * For scenes with significant camera motion or water-column turbidity shifts where a static mean reference becomes costly, frames are ordered using a visual similarity heuristic (`temporal_order`), compressed in both forward and reverse directions using CompressAI `ssf2020` (Scale-Space Flow), and the shorter bitstream is selected along with the permutation indices needed to restore original frame order.

---

## 5. Validation & Ablation Results

Before generating the final submission, we ran a deterministic audit on fixed validation splits (`seed=866216`: 12 images for Task 1, 15 images for Task 2, and 3 multi-frame scenes for Task 3). Comparing our earlier portfolio (`v1.6`, Public LB `1.2400`) against the final HPCM-integrated pipeline (`v2.0.1`, Public LB `1.2426`, Private LB `1.2446`):

| Metric | Portfolio v1.6 (Pre-HPCM) | Final Portfolio v2.0.1 (+HPCM) | Delta / Impact |
| :--- | :---: | :---: | :--- |
| **Task 1: Mean PSNR (dB)** | 25.74 | 25.49 | $-0.25\text{ dB}$ |
| **Task 1: Mean MS-SSIM** | 0.7516 | 0.7253 | $-0.0263$ |
| **Task 1: Mean Payload Size** | 1,823.6 B | **1,423.8 B** | **$-21.9\%$ bytes** |
| **Task 1: Local Equal-Weight Score** | 1.0814 | **1.0839** | $+0.0025$ |
| **Task 2: Mean PSNR (dB)** | 20.59 | **23.04** | **$+2.45\text{ dB}$** |
| **Task 2: Mean MS-SSIM** | 0.8701 | **0.9192** | **$+0.0491$** |
| **Task 2: Mean Payload Size** | 2,559.9 B | 4,094.7 B | Within budget (max 4,363 B) |
| **Task 2: Local Equal-Weight Score** | 0.8682 | **0.8868** | **$+0.0186$** |
| **Public Leaderboard Score** | 1.2400 | **1.2426** | $+0.0026$ ($+0.21\%$) |
| **Private Leaderboard Score** | — | **1.2446** | **1st / 27 teams** |

### Key Takeaways from Validation
* **No Single Model Dominates Everywhere:** In Task 1, our underwater fine-tuned `ft_im_mse_q1` won **6/12** validation images, `im_mse_q2` won **3/12**, `HPCM-Large MSE` won **2/12**, and `HPCM-1B` won **1/12**. In Task 2, `HPCM-Large MSE` won all **15/15** validation images.
* **Adaptive Scene Strategy Selection:** On Task 3 validation scenes, static/low-motion scenes selected the shared reference + residual grid (`9870_Gerres` dropped from 10,868 B to **7,600 B** using `HPCM-1B` as reference while increasing PSNR from $33.46$ to $33.60\text{ dB}$), whereas dynamic scenes (`7398_F2`) retained neural video coding (`ssf2020`, 4,890 B).

---

## 6. Negative Results & Discarded Experiments

A disciplined engineering workflow requires rejecting changes that fail validation criteria:

1. **End-to-End Fine-Tuning of HPCM-Large MSE (Rejected):**
   * *Hypothesis:* Fine-tuning all components (encoder, decoder, hyperprior, and context model) of `HPCM-Large MSE` ($\lambda = 0.0018$) on `task2/train` for 2,000 steps ($\text{lr} = 10^{-5} \to 5 \times 10^{-6}$, loss $\text{bpp} + 0.0018 \cdot 255^2 \cdot \text{MSE}$) would improve underwater rate–distortion performance.
   * *Outcome:* While reconstruction quality edged up slightly over training, real encoded file sizes inflated dramatically because the differentiable training rate estimate diverged from actual rANS bitstream lengths on full-resolution validation images:
     * **Baseline (Step 0):** $23.02\text{ dB}$ PSNR | $0.9197$ MS-SSIM | $4,105.3\text{ B}$ | Score: **$0.8867$**
     * **Step 250:** $23.02\text{ dB}$ PSNR | $0.9198$ MS-SSIM | $4,104.1\text{ B}$ | Score: $0.8867$ (gain $< 0.0005$ acceptance threshold)
     * **Step 1,000:** $23.12\text{ dB}$ PSNR | $0.9233$ MS-SSIM | $4,633.3\text{ B}$ | Score: $0.8824$
     * **Step 2,000:** $23.12\text{ dB}$ PSNR | $0.9236$ MS-SSIM | $5,003.6\text{ B}$ ($+21.9\%$ bytes) | Score: $0.8781$
   * *Decision:* Discarded (`enabled=false` in model manifest); retained the unmodified public `HPCM-Large` weights.

2. **Raising the Task 2 Byte Cap from 5,500 B to 16,384 B (Not Submitted):**
   * *Outcome:* Removing the conservative 5,500 B cap allowed `HPCM-Large` to spend an average of $8,773.9\text{ B}$ on validation images, boosting validation PSNR from $23.04\text{ dB}$ to $26.92\text{ dB}$ and validation score from $0.8868$ to $0.9038$. However, on the public test split it produced a byte-for-byte identical submission CSV (`SHA-256: 299d1813...`), so we kept the verified `1.2426` submission as our final entry.

---

## 7. Engineering Constraints & Limitations

* **Reproducibility & Offline Determinism:** All dependencies (`compressai==1.2.8`, `numpy==1.26.4`, `pytorch-msssim==1.0.0`, compiled rANS encoder) and the 10 model checkpoints were bundled as offline Kaggle datasets and verified at startup via **SHA-256 checksums**. Inference ran in an isolated worker process with fixed random seeds (`seed=2026`), disabled cuDNN benchmarking/TF32, and deterministic CUDA workspace settings.
* **Compute & Storage Footprint:** Evaluating up to 85 real encode/decode round-trips per image across 10 checkpoints (~5.14 GB total shared model weights) required ~28 minutes on dual NVIDIA T4 GPUs. While ideal for offline competition benchmarking, deploying this pipeline on low-power underwater edge hardware would require distilling the portfolio into a single lightweight multi-rate model or replacing exhaustive search with a learned rate–distortion predictor.

---

## 8. Acknowledgments & References

* **Team Members:** Alessandro Querqui, Leonardo Paiella, Axel Romanelli (Sapienza University of Rome).
* **Competition Organisers:** WSENSE S.r.l. & Sapienza University of Rome (WSENSE Training Camp, September 2026).
* **Pretrained Architectures & Codebases:**
  * **HPCM:** *Hierarchical Progressive Context Model for Learned Image Compression* (`HPCM-1B` and `HPCM-Large` official checkpoints).
  * **CompressAI:** Bégaint et al., *CompressAI: a PyTorch library and evaluation platform for end-to-end compression research* (`mbt2018-mean`, `ssf2020`).
