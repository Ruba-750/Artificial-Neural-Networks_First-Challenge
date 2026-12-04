# Artificial Neural Networks and Deep Learning – First Challenge

## Overview
Academic project developed for the Artificial Neural Networks and Deep Learning (AN2DL) course at Politecnico di Milano, during the academic year 2025/2026.

The project addresses a multivariate time-series classification problem aimed at predicting a subject's pain level based on motion data, pain survey indicators and physical characteristics.
The classification task involves three possible classes:
- No pain
- Low pain
- High pain

The main objective is to develop a robust deep learning model capable of capturing temporal dependencies while addressing class imbalance and generalization to unseen subjects.

## Methodology
The implemented pipeline includes:
- Exploratory data analysis and visualization.
- Data preprocessing, normalization and categorical encoding.
- Removal of constant features.
- Sliding-window segmentation of time-series data.
- Recurrent neural network architectures: RNN, LSTM and GRU.
- Unidirectional and bidirectional architectures.
- Class-balanced Focal Loss and weighted sampling.
- Stratified Group K-Fold cross-validation to prevent subject-level data leakage between training and validation sets.
- Hyperparameter optimization through grid search.
- Weighted ensemble learning combining the best-performing models.
- Subject-level prediction through logit aggregation.

## Results
| Evaluation | F1-score |
|---|---:|
| Best individual model (cross-validation, Macro-F1) | 0.9100 |
| Final ensemble (official evaluation) | 0.9495 |

GRU and LSTM architectures demonstrated better performance than standard RNNs in capturing temporal dependencies.
The final submission combined the best-performing recurrent models through a weighted ensemble, with weights proportional to their cross-validation performance.

## Repository Contents
- `Notebook.ipynb` – Data analysis, preprocessing, model implementation, training, hyperparameter tuning and final predictions.
- `Report.pdf` – Detailed description of the methodology, experiments, results and conclusions.

## Execution
The notebook was developed using Google Colab and PyTorch.
The original challenge datasets are required to reproduce the training pipeline. Dataset paths and Google Drive configuration may need to be adapted to the local execution environment.

## Team – ANNxiety
- Andrea Rubagotti
- Francesco Raimondi
- Francesco Vinci
- Maria Concetta Santagata
