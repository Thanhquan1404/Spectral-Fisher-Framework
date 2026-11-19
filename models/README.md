# Standalone Models & SFF-OD Version Evolution

This directory contains standalone detector implementations decoupled from `src/`. In accordance with Clean Architecture principles, all models in this directory:
- Contain pure algorithmic logic with no direct dependencies on `src/` (zero imports of `src.domain`, `src.application`, or `src.infrastructure`).
- Receive preprocessed and scaled feature matrices directly from upstream `src/infrastructure/data/` pipelines (no duplicate internal scalers).
- Comply with the unified contract defined in `models/_base.py::StandaloneDetectorBase`.

---

## 1. SFF-OD Evolution Spectrum

The Spectral Fisher Framework for Outlier Detection (SFF-OD) has evolved through three distinct evolutionary milestones to address the trade-off between global manifold structure, computational efficiency, and local intrinsic geometry.

```mermaid
flowchart TD
    subgraph SFF_Evolution["SFF-OD Version Evolution"]
        V1["SFF-OD v1.0 (models/sff_od.py)
        - Projection: Algorithm 1 (S_glob + S_int)
        - Scoring: 1-NN Euclidean Distance"]
        
        V12["SFF-OD v1.2 (models/sff_od_v1_2.py)
        - Projection: Algorithm 1 (S_glob + S_int)
        - Scoring: Algorithm 3 Local Tangent-Plane PCA (Eq. 10)"]
        
        V2["SFF-OD v2.0 (models/sff_od_v2.py)
        - Projection: Algorithm 2 (Direct S_int)
        - Scoring: Algorithm 3 Local Tangent-Plane PCA (Eq. 10)"]
    end

    V1 -->|"Ablation: Change Scoring to Local Tangent Plane"| V12
    V12 -->|"Evolution: Streamline Projection (Cancel S_glob)"| V2
```

---

## 2. Comparative Matrix: v1.0 vs v1.2 vs v2.0

| Feature / Dimension | SFF-OD v1.0 (`sff_od.py`) | SFF-OD v1.2 (`sff_od_v1_2.py`) | SFF-OD v2.0 (`sff_od_v2.py`) |
| :--- | :--- | :--- | :--- |
| **Stage Role** | Original paper baseline | Intermediate ablation variant | Full streamlined evolution |
| **Training Algorithm** | **Algorithm 1**: Two-stage Fisher spectral decomposition on $(\mathbf{S}_{glob}, \mathbf{S}_{int} + \gamma \mathbf{I})$ | **Algorithm 1**: Two-stage Fisher spectral decomposition on $(\mathbf{S}_{glob}, \mathbf{S}_{int} + \gamma \mathbf{I})$ | **Algorithm 2**: Single-stage direct intrinsic scatter decomposition on $\mathbf{S}_{int} + \gamma \mathbf{I}$ |
| **Scatter Matrices** | $\mathbf{S}_{int} = \mathbf{X}^\top \mathbf{L} \mathbf{X}$ and $\mathbf{S}_{glob} = \mathbf{X}^\top \mathbf{D} \mathbf{X}$ | $\mathbf{S}_{int} = \mathbf{X}^\top \mathbf{L} \mathbf{X}$ and $\mathbf{S}_{glob} = \mathbf{X}^\top \mathbf{D} \mathbf{X}$ | $\mathbf{S}_{int} = \mathbf{X}^\top \mathbf{L} \mathbf{X}$ ($\mathbf{S}_{glob}$ cancelled via Corollary 2) |
| **Eigendecompositions** | **Two**: $\operatorname{eigh}(\mathbf{S}_{glob})$ and $\operatorname{eigh}(\mathbf{S}_\gamma)$ | **Two**: $\operatorname{eigh}(\mathbf{S}_{glob})$ and $\operatorname{eigh}(\mathbf{S}_\gamma)$ | **One**: $\operatorname{eigh}(\mathbf{S}_{int})$ |
| **Regularization $\gamma$** | $\gamma = \frac{\epsilon}{r} \operatorname{Tr}(\mathbf{Q}_r^\top \mathbf{S}_{int} \mathbf{Q}_r)$ | $\gamma = \frac{\epsilon}{r} \operatorname{Tr}(\mathbf{Q}_r^\top \mathbf{S}_{int} \mathbf{Q}_r)$ | $\gamma = \frac{\epsilon}{d} \operatorname{Tr}(\mathbf{S}_{int})$ |
| **Projection Matrix $\mathbf{\Theta}$** | $\mathbf{\Theta} = \mathbf{Q}_r \mathbf{\Sigma}_r^{-1/2} \mathbf{B} (\mathbf{\Lambda}')^{-1/2}$ | $\mathbf{\Theta} = \mathbf{Q}_r \mathbf{\Sigma}_r^{-1/2} \mathbf{B} (\mathbf{\Lambda}')^{-1/2}$ | $\mathbf{\Theta} = \mathbf{V} (\mathbf{\Lambda} + \gamma \mathbf{I})^{-1/2}$ |
| **Scoring / Decision Function** | Standard 1-NN Euclidean distance: $s(\mathbf{x}) = \|\mathbf{z} - \mathbf{p}_{1\text{st}}\|$ | **Algorithm 3 (Eq. 10)**: Local Tangent-Plane PCA error + out-of-boundary displacement | **Algorithm 3 (Eq. 10)**: Local Tangent-Plane PCA error + out-of-boundary displacement |
| **Local Tangent Space $U_q$** | N/A | SVD on centered $k$-NN: $\sum_{i \le q} \lambda_i \ge 0.90 \sum \lambda_i$ | SVD on centered $k$-NN: $\sum_{i \le q} \lambda_i \ge 0.90 \sum \lambda_i$ |
| **Training Complexity** | $O(dn \log n + d^2 n + 2 d^3)$ | $O(dn \log n + d^2 n + 2 d^3)$ | $O(dn \log n + d^2 n + d^3)$ |
| **Inference Complexity** | $O(d \cdot d_{proj} + \log n)$ | $O(d \cdot d_{proj} + \log n + k \cdot d^2)$ | $O(d \cdot d_{proj} + \log n + k \cdot d^2)$ |
| **Configuration File** | `configs/model/sff_od.yaml` | `configs/model/sff_od_v1_2.yaml` | `configs/model/sff_od_v2.yaml` |
| **Adapter Key** | `sff_od` | `sff_od_v1_2` | `sff_od_v2` |

---

## 3. Mathematical Details of Evolution Steps

### 3.1 SFF-OD v1.0 (Baseline Paper Detector)
- Solves the multi-direction Rayleigh quotient:
  $$\max_{\mathbf{\Theta}} \operatorname{Tr}(\mathbf{\Theta}^\top \mathbf{S}_{glob} \mathbf{\Theta}) \quad \text{s.t.} \quad \mathbf{\Theta}^\top (\mathbf{S}_{int} + \gamma \mathbf{I}) \mathbf{\Theta} = \mathbf{I}_m$$
- Projects query observation $\mathbf{z} = \mathbf{x} \mathbf{\Theta}$.
- Anomaly score is the Euclidean distance to the nearest training point in the subspace:
  $$s(\mathbf{x}) = \min_{\mathbf{p} \in \mathbf{P}_{train}} \|\mathbf{z} - \mathbf{p}\|$$

### 3.2 SFF-OD v1.2 (Hybrid Tangent-Scoring Ablation)
- Keeps the exact two-stage projection matrix $\mathbf{\Theta}$ of Version 1.
- Replaces the 1-NN distance with Algorithm 3 (Eq. 10) Local Tangent-Plane PCA:
  $$s(\mathbf{x}) = \sqrt{ \|(\mathbf{I} - \mathbf{U}_q \mathbf{U}_q^\top)\mathbf{\Delta}\|^2 + \max\left(0, \|\mathbf{U}_q^\top \mathbf{\Delta}\| - r_k\right)^2 }$$
- **Research Role**: Directly isolates the impact of Local Tangent-Plane scoring from the projection matrix geometry, demonstrating how much detection improvement originates from tangent manifold sensitivity versus nearest-neighbor proximity.

### 3.3 SFF-OD v2.0 (Streamlined Manifold Detector)
- Exploits Corollary 2 from `AD_with_Quan_revised_v2.pdf`: when all directions are retained, $\mathbf{\Omega} = \mathbf{\Theta}\mathbf{\Theta}^\top = (\mathbf{S}_{int} + \gamma \mathbf{I})^{-1}$ regardless of $\mathbf{S}_{glob}$.
- Eliminates $\mathbf{S}_{glob}$ construction and its associated eigendecomposition, setting:
  $$\mathbf{\Theta} = \mathbf{V} (\mathbf{\Lambda} + \gamma \mathbf{I})^{-1/2}, \quad [\mathbf{V}, \mathbf{\Lambda}] = \operatorname{eigh}(\mathbf{S}_{int})$$
- Pairs this optimal regularized intrinsic projection directly with Algorithm 3 Local Tangent-Plane PCA scoring.

---

## 4. Module Directory Structure

```text
models/
├── README.md               # SFF-OD evolution documentation and baseline guide
├── _base.py                # StandaloneDetectorBase interface definition
├── w_matrix.py             # Graph adjacency & weight matrix construction (construct_W)
├── sff_od.py               # SFF-OD Version 1.0 (Algorithm 1 + 1-NN scoring)
├── sff_od_v1_2.py          # SFF-OD Version 1.2 (Algorithm 1 + Algorithm 3 scoring) [Planned]
├── sff_od_v2.py            # SFF-OD Version 2.0 (Algorithm 2 + Algorithm 3 scoring)
├── dvm_ad.py               # Author baseline: Discriminant Vector Machine
├── knfst.py                # Author baseline: Kernel Null Foley-Sammon Transform
├── drlad.py                # Author baseline: Decomposed Representation Learning
└── neutralad.py            # Author baseline: Neural Transformation Learning
```

---

## 5. Supporting Modules
- **`models/w_matrix.py`**: Constructs symmetric CSR adjacency matrices supporting:
  - `"binary"`: Mutual $k$-NN connectivity graph ($W_{ij} = 1$ if $x_j \in K(i) \wedge x_i \in K(j)$).
  - `"heat"`: Gaussian kernel decay $W_{ij} = \exp(-\|x_i - x_j\|^2 / t)$.
  - `"cosine"`: Directional cosine similarity on mutual $k$-NN edges.
  - `"identity"`: Identity matrix for no-graph ablations.
- **`models/_base.py`**: Minimal scikit-learn compatible detector interface defining `fit`, `decision_function`, and `predict`.
