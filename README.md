# XG-Temp: Explainable Graph Neural Network for Network Intrusion Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

XG-Temp là một hệ thống phát hiện xâm nhập mạng (NIDS) dựa trên Graph Neural Network (GNN), tích hợp bốn tính năng chính:
- **Intrinsic XAI** (GNNExplainer + Integrated Gradients) nhúng trực tiếp vào quá trình huấn luyện
- **Adaptive Temporal Processing** (BiGRU + cửa sổ trượt động) phát hiện tấn công đa giai đoạn
- **XU-Loss**: Hàm mất mát động xử lý mất cân bằng lớp cực độ
- **LLM-powered Reporting** (Llama-3-8B-Instruct) tạo báo cáo bằng ngôn ngữ tự nhiên

---

## 📋 Yêu cầu hệ thống

### Phần cứu đề xuất

| Thành phần | Tối thiểu | Khuyến nghị |
|------------|-----------|-------------|
| **CPU** | 4 cores, 2.5 GHz | 8 cores, 3.5 GHz |
| **RAM** | 16 GB | 32 GB |
| **GPU** | 8 GB VRAM (NVIDIA T4) | 24 GB VRAM (NVIDIA A100) |
| **Storage** | 50 GB SSD | 100 GB NVMe SSD |

### Phần mềm yêu cầu

| Phần mềm | Phiên bản | Ghi chú |
|----------|-----------|---------|
| **Python** | 3.10 – 3.12 | Kiểm tra với `python --version` |
| **pip** | 23.0+ | Kiểm tra với `pip --version` |
| **CUDA** | 11.8+ (nếu dùng GPU) | Kiểm tra với `nvcc --version` |
| **Git** | 2.40+ | Để clone repository |

---

## 🚀 Cài đặt

### 1. Clone repository

```bash
git clone https://github.com/YOUR_USERNAME/XG-Temp.git
cd XG-Temp