cat > README.md << 'EOF'

\# XG-Temp: Explainable Graph Neural Network for Network Intrusion Detection



\[!\[License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

\[!\[Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

\[!\[PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)



XG-Temp is a novel Graph Neural Network (GNN) architecture for Network Intrusion Detection Systems (NIDS) that unifies four key capabilities:

\- \*\*Intrinsic XAI\*\* (GNNExplainer + Integrated Gradients) embedded directly in training

\- \*\*Adaptive Temporal Processing\*\* (BiGRU + sliding window) for multi-stage APT detection

\- \*\*XU-Loss\*\*: Explainable Uncertainty-aware Dynamic Loss for extreme class imbalance

\- \*\*LLM-powered Reporting\*\* for SOC analysts



\## 🚀 Key Results



| Dataset        | Binary F1  | Multi-class W-F1 |

|----------------|------------|------------------|

| CIC-IDS2018-V3 | \*\*99.98%\*\* | 92.15%           |

| UNSW-NB15-V3   | \*\*99.84%\*\* | \*\*93.48%\*\*       |

| NF-BoT-IoT-V2  | \*\*99.99%\*\* | 99.97%           |

\## 📦 Installation



```bash

git clone https://github.com/dinoraptor999/XG-Temp.git

cd XG-Temp

pip install -r requirements.txt

