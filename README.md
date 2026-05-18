```markdown
# 🏗️ Project Janus (CASEI Atlas Framework) — Public Repository Manifest

**Repository Link:** [Project Janus Google Drive Shared Folder](https://drive.google.com/drive/folders/1cQGyx5kAxiA5VDH4BDj0ZOkpisch2_KB?usp=sharing)

This public directory contains the core tensor checkpoints, architecture definition matrices, pipeline outlines, and interpretability telemetry logs generated during the research and execution of **Project Janus**. Project Janus serves as the production implementation of the **CASEI Framework** (Corpus Agnostic Syntactic Entity Indexing), an independent research project dedicated to mapping natural language syntactic entities directly into non-Euclidean geometric topology.

The main objective is to measure structural dependency distributions across multiple distinct linguistic panels (encyclopedic prose, synthetic narrative, and scripted conversational registers) to construct a localized, register-invariant geometric baseline of language geometry.

---

### 🗂️ Core Architectural Manifest

Because this directory spans development iterations from late 2025 through May 2026, the files are structured across a multi-tier pipeline layout:


```

Project Janus Root
├── data/                       # Dataset shards, tokenizers, and packed tensors
│   ├── wt103_packed_dataset/   # Pre-tokenized WikiText-103 text matrices
│   └── *_tokenizer.json        # Unified vocabulary files (Unigram allocations)
├── checkpoints/                # PyTorch system weights (.pt and .pth blocks)
│   ├── janus_v4_step*.pth      # Chronological step metrics from the GeoNative run
│   └── janus_v4_final.pth      # Final frozen baseline weights
├── Stanza-CornellMovieDialogs/ # Panels handling conversational register metrics
│   ├── data/processed/         # Clean intermediate data arrays
│   └── reports/                # Anomaly logs, audits, and CP1252 validation frames
└── src/                        # Direct codebase modules
├── model.py                # Hyperbolic/Lorentzian network layout definition
├── train.py                # Single cross-entropy objective & gradient splitter
└── telemetry.py            # SVD, Dynamic Dispersion, and Stratification logging

```

---

### 🔬 Technical Components & Naming Taxonomy

To safely navigate the directory files or parse specific artifacts without invoking runtime errors or representational collapse, use this analytical guide:

#### 1. Core Manifold Baselines (`checkpoints/` & `models/`)
* **`janus_baseline.pt` & `janus_v3_final.pt`:** Ground-state weights testing steering-aware attention mechanics with a PID-controlled adaptive homeostat loop.
* **`janus_v4_step*.pth`:** The fixed gradient budget *GeoNative* run. These checkpoints record a critical transition to a clean, single cross-entropy objective after removing auxiliary geometric loss patches that were exhausting the network’s gradient allocation. 

#### 2. Head-Isolated Sparse Autoencoders (`sae_control_*` vs `sae_adaptive_*`)
Parallel sparse feature extractions built to map activation fields across explicit structural horizons. 
* **The Coordinates:** Files mapped out as `sae_[type]_LX_HX.pt` correspond precisely to **Layer X, Head X** (specifically auditing parallel metrics across Layers 3, 6, and 9 from Heads 0 to 7).
* **The Diagnostic Vector:** Compare the `control` runs against the `adaptive` blocks to view tensor behavior under shifting marketing constraints and analyze feature splitting.

#### 3. Syntactic Entity Matrices (`janus_*_best.pt`)
The final optimization weights produced during composite batch ablation passes. These matrices map Universal Dependencies (UD) linguistic structures into geometric vector slots:
* **`janus_upos_best.pt` / `janus_xpos_best.pt`:** Universal vs. language-specific Part-of-Speech coordinate matrices.
* **`janus_deprel_best.pt`:** Unified dependency relation mappings.
* **`janus_lemmas_best.pt`:** Morphological base vector structures.
* **`janus_is_header_section_level_best.pt`:** Fused geometric layer tracking structural hierarchy, document topology, and text transitions.

#### 4. High-Fidelity Telemetry Blocks (`data/*.parquet`)
* **`janus_v4_telemetry_wt103.parquet`:** Complete logging metrics recording tracking metrics including Effective Stable Rank via SVD, Embedding Norm Stratification (Spearman $\rho$), and Dynamic Dispersion to catch latent shell-collapse events before backprop degradation occurs.

---

### 🛠️ Hardware & Execution Primitives
* **Pipeline Infrastructure:** Scripts are formatted as standalone Google Colab cells featuring localized path structures and locked dependencies (`pandas 2.2.2`, `pyarrow 18.1.0`, `torch 2.x`).
* **Manifold Geometries:** Hyperbolic layer definitions utilize **`geoopt`** to execute physical Minkowski inner products natively ($\langle x, p \rangle_L = -x_0p_0 + x_s \cdot p_s$) inside a bounded spatial bottleneck using custom `LorentzPreMapNorm` constraints to avoid runtime float32 explosions.

***

**Standard System Disclaimer:** Tensors are provided as raw research outputs. If deploying half-precision (`bfloat16`) scripts, run local validation probes to guard against edge distortion. Payments made in therapy credits to mitigate *Re:Zero* existential burnout will be processed with priority sorting.

```
