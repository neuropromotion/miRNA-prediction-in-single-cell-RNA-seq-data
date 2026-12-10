## Overview

1. **Training splits** → `data/splits/` (includes KNN ref `sc_k1/X_train.parquet`)
2. **Pretrained models** → `final_train_test_inference/models/`


`miRPredictor` — main inference class (`mirpredictor.py`):

```python
from mirpredictor import miRPredictor
import scanpy as sc

mp = miRPredictor(device="cpu")
mp.get_mirs()
mp.get_features()
mp.get_metrics(["hsa-let-7b-5p"])

adata = sc.read_h5ad("data.h5ad") 
adata = mp.predict(adata,                          
                  groupby = 'CellType',            
                  embedding_key = 'X_pca', 
                  sample_col = 'donor_id',
                  embedding_dims=30)         
```
 

## Repository Structure

| File | Description |
|------|-------------|
| `prediction_config.json` | Eligible miRNAs, feature panels, bulk/sc R² & MSE, optimal K |
| `robustness_config.json` | Feature dropout robustness config |
| `environment.yml` | Conda env `mir_inference` (scanpy, optuna, torch, xgboost, …) |
| `stack_predictor.py` | TabPack + TabM + XGB ridge stack |
| `mirpredictor.py` | `miRPredictor` (align, ENSG, KNN impute/pseudobulk, TPM, predict) |
| `fast_mirpredictor.py` | `FastMiRPredictor` optimized and faster version |
| `preprocessor.py` | Back-compat shim → `miRPredictor` |
| `mRNA_names.json` | Reference mRNA feature list |
| `ensembl_gene_mapping.csv` | Gene symbol → ENSG map |
| `df_gene_mapping.parquet` | Gene lengths for TPM |
| `constants.py` | constants |
| `Inference_example.ipynb` | Usage example |


KNN reference (`X_train.parquet` for K1) is also on Kaggle as `X_TRAIN_K1.parquet`:  
https://www.kaggle.com/datasets/ismailovaly/mirna-prediction-project

 