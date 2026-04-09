# SAID: Spatial and Interaction-Aware Directed Heterogeneous Graph Neural Network

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Conference](https://img.shields.io/badge/ICPR-2026-blue.svg)](https://www.icpr2026.org/)

**SAID** is a directed heterogeneous graph neural network for gene mutation prediction from histopathology whole slide images (WSIs), published at **ICPR 2026**.

## 🏗️ Architecture

![SAID Architecture](SAID.jpg)

## 💻 Installation

### Prerequisites

- Python 3.10+
- CUDA 12.4 (for GPU acceleration)
- PyTorch 2.5.1


## 🚀 Quick Start

### 1. Configure Data Paths

Edit `config/tcga_egfr_config.yaml` to set your data paths:

```yaml
egfr_feat_path: "path/to/features"
egfr_coords_path: "path/to/coordinates"
egfr_type_path: "path/to/node_types"
```

### 2. Train Model

```bash
cd src
python tcga_egfr_main.py --config ../config/tcga_egfr_config.yaml
```

Runs 5-fold cross-validation with automatic checkpointing.

### 3. Evaluate

```python
from src.tcga_egfr_main import test
test()  # Returns ACC, F1, AUC metrics
```

## 🧠 Interpretability

SAID provides statistical analysis of meta-path attention weights.

![Interpretability Results](src/utils/fig_interpretability.png)

### Generate Analysis

```python
from src.utils.SIADVisualization import SIADVisualizer

visualizer = SIADVisualizer(metadata)
visualizer.process_batch(meta_data_list, output_dir="results/analysis")
```

### Output

- `statistical_significance_all_paths.csv`: Statistical results
- `significance_table.png`: Top discriminative meta-paths

### Metrics

- **Cohen's d**: Effect size measuring group differences
- **P-value**: Welch's t-test significance
- **P_FDR**: False discovery rate correction
- **Direction**: Indicates which class shows higher attention

## 📝 Citation

If you use SAID in your research, please cite our paper:

```bibtex
@inproceedings{wang2026said,
  title={SAID: Spatial and Interaction-Aware Directed Heterogeneous Graph Neural Network for Gene Mutation Prediction from Histopathology Whole Slide Images},
  author={Wang, Yifei and Shi, Jun and Wu, Shihao and Li, Jiyang and Jiang, Zhiguo and Zheng, Yushan},
  booktitle={International Conference on Pattern Recognition (ICPR)},
  year={2026}
}
```

**Note**: The page numbers will be updated after the conference proceedings are published.

### Authors

- **Yifei Wang** - School of Computer Science and Information Engineering, Hefei University of Technology
- **Jun Shi** (Corresponding Author) - School of Software, Hefei University of Technology (juns@hfut.edu.cn)
- **Shihao Wu** - School of Computer Science and Information Engineering, Hefei University of Technology
- **Jiyang Li** - School of Computer Science and Information Engineering, Hefei University of Technology
- **Zhiguo Jiang** - Tianmushan Laboratory, Beihang University
- **Yushan Zheng** (Corresponding Author) - Beijing Advanced Innovation Center for Biomedical Engineering, Beihang University (yszheng@buaa.edu.cn)