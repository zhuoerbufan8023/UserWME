# MedMamba-Based Medical Prediction Framework
This project constructs the UserWME model, implementing a WeMap evaluation model that integrates VMamba feature mapping with KAN (Kolmogorov–Arnold Networks), and provides a complete pipeline for data preprocessing, model training, and inference.

---

## 🛠️ Environment Setup
1.  Clone the repository
2. Install required dependencies:
```bash
pip install -r requirements.txt
```
## ⚙️ Train model
```bash
python 01train_Map_S_VMamba.py
```
```bash
python 01predict_Map_S_VMamba.py
```
```bash
python 02nomalize.py
```
```bash
python 03train_Map_KAN_VMamba.py
```
```bash
python 03predict_Map_KAN_VMamba.py
```
## Acknowledgements

Our implementation builds upon the following projects:

- [MedMamba](https://github.com/YubiaoYue/MedMamba)
  by Yubiao Yue and Zhenzhang Li, for the hybrid
  convolutional and visual state space architecture.

- [Efficient-KAN](https://github.com/Blealtan/efficient-kan)
  by Huanqi Cao, for the efficient PyTorch implementation
  of Kolmogorov-Arnold Networks.

We sincerely thank the original authors for their valuable
contributions and publicly available implementations.
