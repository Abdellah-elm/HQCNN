#  HQCNN — Hybrid Quantum-Classical Neural Network for Medical Images

Implementation of the **HQCNN architecture** from Shahjalal et al. (arXiv:2509.14277, Sep 2025) using **PennyLane** and **PyTorch**.

The model combines a classical CNN backbone with a **4‑qubit variational quantum circuit (VQC)** featuring **U3 encoding**, **superpositional entanglement**, and **Quantum Attention-Fourier (QAF) layers**, evaluated on **PathMNIST** from **MedMNIST v2**.

---

##  Main Features

### Classical Backbone

* **CNN Architecture:** 5-layer convolutional backbone (Conv → BN → ReLU → Pool) for hierarchical feature extraction from medical images.
* **Dataset:** PathMNIST (colon histopathology images, binary classification: class 0 vs class 1).
* **Output:** Flattened features → FC layer → 4-dimensional embedding for quantum encoding.

### Quantum Circuit (4 qubits)

**Module 1 — State Encoding**

* Angle embedding (RY gates)
* Cyclic U3 encoding (θ, φ, λ parameters with cyclic wire mapping)

**Module 2 — Superpositional Entanglement**

* Hadamard (superposition)
* Pauli-Z (phase encoding)
* Cyclic CNOT gates for full qubit entanglement

**Module 3 — Quantum Attention-Fourier (QAF)**

* Toffoli gates + RX(π/2) for attention
* CPhase gates with Fourier-inspired weights (π/2^(i-j))
* Hadamard basis transformation

**Module 4 — Measurement**

* Dual-basis measurement: ⟨Z⟩ + ⟨X⟩ expectations (8 quantum features from 4 qubits)

### Classical Head

* **FC₂:** 8 quantum features → 128 hidden units (ReLU)
* **FC₃:** 128 → num_classes with softmax/sigmoid output

---

##  Tech Stack

* **Language:** Python 3.10+
* **Quantum ML:**

  * pennylane
  * pennylane-lightning (optimized simulator)
* **Deep Learning:** torch, torchvision
* **Medical Data:** medmnist (PathMNIST from MedMNIST v2)
* **Analysis & Visualization:** numpy, matplotlib, seaborn
* **ML Utilities:** scikit-learn (classification report, confusion matrix, ROC-AUC)
* **Recommended Environment:** Jupyter Lab / VS Code with CUDA GPU support

---

##  Local Installation

1. **Clone the repository:**

```bash
git clone https://github.com/Abdellah-elm/HQCNN_MedMNIST.git
cd HQCNN_MedMNIST
```

2. **Create a virtual environment (recommended):**

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows
```

3. **Install dependencies:**

```bash
pip install pennylane pennylane-lightning torch torchvision medmnist scikit-learn matplotlib seaborn
```

4. **Launch Jupyter:**

```bash
jupyter lab
```

Then open `HQCNN_MedMNIST.ipynb`.

>  The notebook includes automatic setup cells for library installation and GPU detection. Perfect for Google Colab as well.

---

##  Notebook Usage

1. Open `HQCNN_MedMNIST.ipynb` in Jupyter / VS Code / Colab.
2. Run the environment setup cells (PennyLane, PyTorch, MedMNIST installation).
3. Execute the configuration cell to set hyperparameters (qubits=4, layers, batch size, epochs, etc.).
4. Load the PathMNIST dataset and visualize sample colon histopathology images.
5. Define and train the HQCNN:

   * Classical CNN backbone
   * 4-qubit VQC (encoding → entanglement → QAF → measurement)
   * Full end-to-end training with parameter-shift gradients
6. Optional: Run ablation studies (remove QAF layer, entanglement, U3 encoding, or dual-basis measurement).
7. Evaluate on the test set with accuracy, AUC, confusion matrix, and classification report.

You will see:

* Dataset statistics and sample PathMNIST images
* Detailed quantum circuit diagrams for each module
* Training curves (loss, accuracy) for the full HQCNN
* Ablation results comparing full HQCNN vs simplified versions
* Final test metrics and performance tables

---

##  Results (Reported in Paper)

| Dataset                   | HQCNN Accuracy | HQCNN AUC | Best Classical Baseline |
| ------------------------- | -------------- | --------- | ----------------------- |
| PathMNIST (binary)        | 99.91%         | 100.00%   | 91.1% (ResNet-50)       |
| OrganAMNIST (multi-class) | 97.99%         | 99.95%    | 93.5% (ResNet-18)       |
| BreastMNIST (binary)      | 87.18%         | 90.04%    | 89.1% (MedViT)          |
| PneumoniaMNIST (binary)   | 96.16%         | 98.89%    | 94.6% (AutoML)          |

**Key ablation study findings:**

* QAF layer contributes the most to performance
* Entanglement is essential for capturing non-local features
* U3 encoding > simpler RX encoding
* Dual-basis measurement (Z+X) doubles feature extraction without extra qubits

---

##  Project Structure

* `HQCNN_MedMNIST.ipynb` — Main notebook containing:

  * Theoretical background (hybrid QNNs, VQCs, parameter-shift rule, data encoding)
  * Mathematical formulation of all 4 quantum modules
  * Environment setup (GPU detection, library installation)
  * Centralized configuration (4 qubits, hyperparameters)
  * PathMNIST data loading via MedMNIST
  * Full HQCNN implementation (classical backbone → VQC → classical head)
  * End-to-end training pipeline with PyTorch + PennyLane integration
  * Ablation studies (remove QAF, entanglement, etc.)
  * Evaluation and visualization of results

