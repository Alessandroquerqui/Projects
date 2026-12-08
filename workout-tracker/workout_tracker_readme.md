# Workout Tracker

**Personal Project | 2026 – ongoing**

A multi-user workout logging and performance analytics application built with **AppSheet** on top of **Google Sheets**. Designed for fast mobile logging during gym sessions, routine templating, and quantitative tracking of progressive overload over time.

---

## Key Features

### Operational & Logging Workflows
- **Multi-User Architecture:** User-level data isolation via `[Email]` filtering across logs, exercise catalogs, baselines, and session evaluations.
- **Exercise Instance Logging:** Mobile-optimized forms to record sets, reps (including dropsets/annotations), top/working loads, and session notes, enriched with target ranges and historical cues.
- **Saved Routines & Bulk Session Generation:** Support for storing standard training splits/routines and generating an entire workout session in bulk rather than logging exercises one by one.
- **Calendar View:** Color-coded chronological overview of training sessions categorized by workout split/routine.
- **Bodyweight Tracking:** Dedicated input form, detail view, and trend chart to monitor body weight progression alongside training metrics.

### Analytics & Performance Engine
- **Load & Efficiency Progression:** Time-series charts tracking load and normalized efficiency per exercise and muscle group, isolating distinct exercise contexts/variants to avoid pre-fatigue distortion.
- **Training Distribution Histograms:** Frequency breakdowns across muscle groups and individual exercises to monitor volume allocation over time.
- **Progressive Overload Alert (`❗`):** Automated visual indicator triggered when an exercise's `Efficiency` exceeds its `1st Set Load` for **two consecutive valid sessions** at the **same working weight**, signaling readiness for load progression.

---

## Quantitative Metrics & Formulas

### 1. Exercise Efficiency (`Efficienza`)
A normalized performance index designed to be directly comparable to the exercise's first-set load (`Carico 1a serie`). It combines peak estimated strength (`Massimale Migliore`, $e1RM$) and total session volume (`Volume Totale`), scaled by a routine-specific normalization coefficient (`Coeff`):

$$\text{Efficiency} = \frac{(\text{Best } e1RM)^{0.7} \times (\text{Total Volume})^{0.3}}{3.4 \times \text{Coeff}}$$

Where $\text{Coeff}$ is retrieved per user and base exercise from the routine configuration (`Coeff Schema`):

$$\text{Coeff Schema} = \left(1 + \frac{\text{Target Reps}}{30}\right)^{0.7} - \frac{(\text{Target Sets} \times \text{Target Reps})^{0.3}}{3.4}$$

- **Interpretation:** $\text{Efficiency} > \text{1st Set Load}$ indicates output above the target expectation for that load; $\text{Efficiency} < \text{1st Set Load}$ indicates underperformance.

### 2. Rolling Baseline & Clamped Delta
To evaluate whether a performance represents a meaningful improvement over recent history, each valid exercise log is compared against a **3-session rolling average** (`Baseline Efficienza`) computed strictly over prior valid sessions for the same user and exercise:

$$\Delta = \max\left(-10,\; \min\left(10,\; \frac{\text{Efficiency} - \text{Baseline}}{\text{Baseline}} \times 100\right)\right)$$

Clamping $\Delta$ within $[-10\%, +10\%]$ prevents single-session outliers or exercise transitions from skewing overall workout scores.

### 3. Session Score (`Voto Allenamento`)
Individual exercise deltas are aggregated into a weighted session average (`Delta Seduta`, weighted by exercise importance `Peso Esercizio`) and mapped onto a **1–10 scale** via a logistic (sigmoid) function:

$$\text{Session Score} = 1.0 + \frac{9.0}{1.0 + e^{-(\text{Session Delta} / 4.2)}}$$

- A neutral session ($\text{Session Delta} = 0$) yields a baseline score of **5.5**, smoothly scaling toward **10** for consistent positive progression or toward **1** for negative trends (computed only when valid exercises exceed the minimum session weight threshold).

---

## Architecture & Data Model

- **Google Sheets (Backend Database):** Structured relational tabs separating raw workout logs (`Risposte Allenamento`), user-specific exercise catalogs and target schemes (`Esercizi Scheda`), saved routines, and bodyweight logs.
- **AppSheet (Frontend & Logic Layer):**
  - **Virtual Columns:** Real-time calculation of $e1RM$, total reps parsing (handling dropset strings), rolling baselines, sigmoid session scores, overload alerts, and dynamic calendar color mapping.
  - **Slices & Views:** Dedicated data slices (e.g., excluding `N/D` / uncalibrated baseline sessions from trend charts while preserving them in daily summaries) powering Form, Detail, Calendar, and Chart views.

---

## Screenshots

| Workout Logging (Contextual Hints) | Routine Template & Bulk Generation |
| :---: | :---: |
| <img src="screenshots/form_logging.png" width="260" alt="Workout Logging Form"> | <img src="screenshots/routine_generator.png" width="260" alt="Routine Generator"> |
| *Dynamic exercise selection with last session reference, target sets/reps, and notes.* | *Saved routine view with 1-click bulk generation of all linked exercises.* |

| Load & Efficiency Progression | Session Score Dashboard |
| :---: | :---: |
| <img src="screenshots/progression.png" width="260" alt="Load and Efficiency Chart"> | <img src="screenshots/session_scores.png" width="260" alt="Session Scores"> |
| *Time-series comparing calculated Efficiency against 1st-set load and reps.* | *Sigmoid-based session ratings (1–10 scale) with N/D fallback for uncalibrated routines.* |

---

## Tech Stack

- **AppSheet** (UI/UX, Expressions, Slices, Virtual Columns, Automations)
- **Google Sheets** (Relational Data Modeling & Storage)
