# miRNA-prediction-in-single-cell-RNA-seq-data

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
| `scRNA_inference_data_processing` | R scripts for preprocessing scRNA-seq datasets, integrating predictions, visualization, and differential expression analysis. |

See [`ml_pipeline/README.md`](ml_pipeline/README.md) for environment setup, pipeline order.

## USAGE

```bash
pip3 install --upgrade mirpredictor
```
 
```python
from mirpredictor import miRPredictor
import scanpy as sc

mp = miRPredictor(device="cpu")
mp.get_mirs()
mp.get_features()
mp.get_metrics(["hsa-let-7b-5p"])

pred_df = mp.predict_csv("counts.csv", groupby='CellType')   # DataFrame: cells × miRNAs and cluster annotation column
adata = sc.read_h5ad("data.h5ad") 
adata = mp.predict(adata,                          # AnnData with miRNA columns in .obs
                  groupby = 'CellType',            # Cluster annotation
                  embedding_key = 'X_pca_harmony', # Recommended using corrected PCA embeddings for integrated data. UMAP embedings also possible but not recommended
                  embedding_dims=30)         

de = mp.differential_expression(adata, # de analysis
                                 groupby="CellType",       
                                 method="wilcoxon",        
                                 reference=None,            
                                 # reference="Malignant cells",   # possible to use reference cluster 
                                 mirnas=None, # all 
                                 min_cells=3,
                                 adjust="fdr_bh",
                              )

mk = predictor.find_markers(adata,                 # Specific markers 
                           groupby="CellType") 

# also: adata.obsm['X_mirna'], adata.uns['mirna_prediction']
```


## Results
<img src="ml_pipeline/data/umap_miRNA.png" alt="Figure 1" width="1600">
