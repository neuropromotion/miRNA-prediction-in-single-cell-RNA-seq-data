# miRPredictor

End-to-end machine learning pipeline for predicting miRNA expression from single-cell RNA-seq data.

The training dataset combines bulk RNA-seq (TCGA, GTEx) with paired single-cell RNA-seq data. The repository includes the complete workflow from data preparation and benchmark experiments to final model training and large-scale inference. During development, multiple feature selection methods, scRNA-seq imputation strategies, model architectures, and ensemble approaches were evaluated. The final predictor is a stacking ensemble consisting of **CatBoost**, **ResNet-like**, and **TabM** models.

Out of 312 miRNAs, 159 achieved acceptable predictive performance on the test set (R² > 0.4), with a median R² of 0.82 in scRNA-seq data and 0.77 in bulk test data.

### Processed datasets and models
- **Train datasets:** *[kaggle](https://www.kaggle.com/datasets/ismailovaly/mirna-prediction-project)*
- **Pretrained models:** *[huggingface](https://huggingface.co/neuropromotion/miRPredictor)*

## Repository Structure

| Directory | Description |
|----------|-------------|
| `ml_pipeline` | **Main ML workspace:** feature selection \ data imputation \ architecture selection \ inference. |
| `prepare_train_data` | End-to-end preprocessing pipeline for building the final training datasets from bulk and single-cell RNA-seq data. |
| `prepare_train_data` | Python scripts for preprocessing scRNA-seq datasets|
| `usage_example.ipynb` | Example of downloading and prediction|

See [`ml_pipeline/README.md`](ml_pipeline/README.md) for environment setup, pipeline order.

## USAGE

```bash
pip3 install --upgrade mirpredictor
```
 
```python
from mirpredictor import miRPredictor
import scanpy as sc

mp = miRPredictor(device="cuda") # if available or cpu
mp.get_mirs()
mp.get_features()
mp.get_metrics(["hsa-let-7b-5p"])


adata = sc.read_h5ad("data.h5ad") 
adata = mp.predict(adata,                                   # AnnData with miRNA columns in .obs
                  groupby = 'CellType',                     # Cell type or cluster annotation used for pseudobulk aggregation and kNN
                  sample_col = 'sample_id',                 # Sample annotation column (required for integrated data; default: None)
                  embedding_key = 'X_pca',                  # Recommended using PCA embeddings, others not recommended (UMAP etc)
                  embedding_dims=30)                        # Number of embedding dimensions to use

# Alternatively, load data from a CSV file:
pred_df = mp.predict_csv("counts.csv", 
                        sample_col = 'sample_id',           # Column containing sample annotations
                        groupby='CellType')                 # Column containing cell type annotations


# Differential expression analysis:
# Limma-based DE on pseudobulk profiles for integrated data;
# cell-level DE for individual (non-integrated) samples.
de = mp.differential_expression(adata, 
                                 groupby="CellType",       
                                 # method="wilcoxon",       # Wilcoxon test (default for cell-level DE)
                                 sample_col = 'sample_id',  # Sample annotation column for integrated data (default: None) 
                                 reference=None,            
                                 # reference="Malignant cells",   # Optionally specify a reference cell type or cluster
                                 mirnas=None,               # Use all available miRNAs (default: None)
                                 min_cells=10,              # Minimum number of cells per group (default: 10)
                                 adjust="fdr_bh",           # Multiple testing correction method (default: "fdr_bh")
                              )
# Specific markers 
mk = predictor.find_markers(adata,         
                           sample_col = 'sample_id',        # Sample annotation column for integrated data (default: None)
                           groupby="CellType")              # Cell type or cluster annotation

# also: adata.obsm['X_mirna'], adata.uns['mirna_prediction']
```


## Results
<img src="ml_pipeline/data/umap_miRNA.png" alt="Figure 1" width="1600">
