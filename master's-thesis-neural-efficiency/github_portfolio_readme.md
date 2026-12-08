# Master's Thesis: Analysis of EEG Functional Networks
**A Network-Based Statistic Study of Neural Efficiency in Novice and Expert Drone Pilots**

[![PDF Thesis](https://img.shields.io/badge/Thesis-Download_PDF-blue.svg)](./thesis_document.pdf)
[![R](https://img.shields.io/badge/Language-R-276DC3.svg)](https://www.r-project.org/)
[![MATLAB](https://img.shields.io/badge/Software-MATLAB-orange.svg)](https://www.mathworks.com/)

* **Candidate:** Alessandro Querqui | Master's Degree in Data Science, Sapienza University of Rome
* **Advisors:** Dr. Walter Quattrociocchi, Dr. Niccolò Di Marco
* **Data Acquisition:** Neuroscience Unit, Department of Medicine and Surgery, University of Parma (October 2026)

---

## Overview & Research Question
Unlike traditional manned aviation, a drone pilot perceives flight almost entirely through the onboard camera's visual feedback. While **neural efficiency** suggests that experts perform tasks with lower or more focused cortical engagement, most existing literature focuses on single-region activation amplitude rather than inter-regional network interactions. 

This thesis investigates **whether piloting expertise modulates functional brain connectivity during the observation of drone footage, and whether this modulation depends on the drone's flight trajectory**.

---

## Dataset & Experimental Design
* **Cohorts ($N = 50$):**
  * **Novices (`G1`):** $32$ participants with no piloting experience.
  * **Experts (`G2`):** $18$ certified drone pilots.
* **EEG Acquisition:** High-density 128-channel net ($101$ channels retained after preprocessing), sampled at $250\text{ Hz}$ and bandpass filtered ($1\text{--}30\text{ Hz}$).
* **Paradigm:** Observation of $3\text{ s}$ first-person drone video clips across three flight conditions—**Ascent**, **Descent**, and **Still** (~53–56 trials per condition).
* **Segmentation:** Baseline resting window (`PRE`: $-3\text{ s}$ to $-2\text{ s}$) vs. active stimulus window (`POST`: $0\text{ s}$ to $+3\text{ s}$).

---

## Analytical Pipeline
The computational pipeline was first prototyped and validated on a single expert pilot before scaling to the full cohort:

1. **Functional Connectivity Modeling (R):**
   * Trial-by-trial computation of all-to-all Pearson correlation matrices across the $101$ channels ($5,050$ unique edges) separately for `PRE` and `POST` windows.
   * Calculation of subject-level task-induced change matrices: $\Delta = \text{mean } R(\text{POST}) - \text{mean } R(\text{PRE})$ per participant and flight condition.
2. **Network-Based Statistic — NBS (MATLAB):**
   * Non-parametric permutation testing controlling the Family-Wise Error Rate (FWER) at the connected sub-network level rather than treating the $5,050$ edges independently.
   * Between-group comparisons (`G1` vs. `G2`) overall and stratified by flight condition (`Ascent`, `Descent`, `Still`).
3. **Post-Hoc Within-Group Testing (R):**
   * Extraction of significant NBS sub-networks as Regions of Interest (ROIs) to perform paired *t*-tests across flight conditions within each group (Bonferroni-corrected, $\alpha = 0.05/12 \approx 0.0042$).
4. **Functional Cartography (R & BrainNet Viewer):**
   * Topological node-role classification using `igraph` via **Within-Module Degree ($z$)** and **Participation Coefficient ($P$)** mapped onto macro-anatomical regions (*Frontal, Central, Parietal, Temporal, Occipital*).

---

## Key Findings

### 1. Novices vs. Experts: Two Complementary Circuits
Between-group NBS analysis across all conditions revealed that novices and experts reorganize two complementary functional circuits in opposite directions, supporting the **neural efficiency hypothesis**:
* **Posterior Visuo-Spatial Circuit (`G1 > G2`, `dorsal-stream_all`):** A parieto-occipital sub-network ($23\text{ nodes}$, $88\text{ edges}$, $p = 0.002$) showing increased coupling in novices ($\Delta = +0.033$) and decoupling in experts ($\Delta = -0.057$).
* **Fronto-Posterior Integration Circuit (`G2 > G1`, `fronto-central_all`):** A network linking frontal/central sites to posterior regions ($22\text{ nodes}$, $35\text{ edges}$, $p < 0.001$) showing strong recruitment in experts ($\Delta = +0.071$) compared to near-zero change in novices ($\Delta = +0.008$).

### 2. Flight Conditions: Modulated by Movement, Not Direction
* **Condition-Specific Group Differences:** While posterior decoupling in experts was consistent across all conditions (a shared 13-node core), the fronto-central hyper-coupling (`G2 > G1`) was statistically prominent in the **Descent** condition ($26\text{ nodes}$, $103\text{ edges}$, containing $95\%$ of `fronto-central_all` nodes).
* **Within-Group Trajectory Effects:** Post-hoc paired *t*-tests in experts ($17\text{ df}$) demonstrated no significant difference between **Descent** and **Ascent** ($p \ge 0.75$), whereas both dynamic trajectories differed significantly from **Still** footage (e.g., `Ascent - Still` in `fronto-central_desc`: $\Delta = +0.0199$, $p = 0.00024$). Novices showed no condition-specific effects surviving correction. **In experts, cortical reconfiguration is triggered by the presence of drone movement, regardless of vertical direction.**

### 3. Functional Cartography: Stable Network Hierarchy
* **No Topological Hubs:** Across both groups, partitions, and sub-networks, no electrode reached the hub threshold ($z \ge 2.5$). Node trajectories from `PRE` to `POST` remained short and structurally stable.
* **Sub-Network Shift:** Within `dorsal-stream_desc`, experts exhibited a small, consistent shift toward inter-regional occipito-parietal integration (mean $P: 0.342 \rightarrow 0.363$, $p = 0.003$) without altering node roles—indicating that **expertise modifies connection weights rather than the global hierarchical topology of the network**.

---

## Tech Stack & Toolboxes
* **Languages:** R (`tidyverse`, `data.table`, `igraph`, `R.matlab`, `abind`), MATLAB
* **Neuroimaging & Visualization:** Network-Based Statistic (NBS), BrainNet Viewer, EEGLAB

---

## Full Thesis Document
For complete mathematical formulations, methodological limitations (scalp-level volume conduction, zero-lag broadband correlation, cohort demographics), and 3D brain visualizations, please refer to the full PDF:

📄 **[Read the Full Thesis (PDF)](./thesis_document.pdf)** *(Update this link with the exact filename of your uploaded PDF)*