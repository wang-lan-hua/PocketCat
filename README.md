# PocketCat

PocketCat predicts enzyme turnover numbers (kcat) and Michaelis constants (Km). This repository contains the data, code, trained parameters and archived predictions for reproducing the paper's fixed test sets.

## Model

PocketCat reads cached layer-33 ESM-2 residue embeddings and builds ligand graphs from SMILES with RDKit. Both archived architectures use enzyme-conditioned GINE message passing and pocket-guided bidirectional attention between ligand atoms and enzyme residues, then masked pooling and an MLP. The kcat ensemble uses the archived architecture in model/legacy_pocketcat.py, with its corresponding graph implementation.

Both ensembles have ten members. The archived settings use a 512-dimensional hidden representation, four graph layers, three attention blocks, eight attention heads, dropout 0.1, a batch size of 32, AdamW with learning rate 1e-4 and weight decay 0.05, and a maximum of 60 epochs. The checkpoints were selected on validation MSE. The residual correctors use labeled training neighbors and descriptors, with ridge alpha 1000 fitted on validation residuals. Each ensemble has its own corrector.

See [archived kcat settings](configs/kcat_archived.yml), [Km and preprocessing settings](configs/pocketcat.yml), and the [checkpoint manifests](checkpoints/README.md).

## Data and comparison protocol

| Task | Valid training rows | Valid validation rows | Valid test rows | Target |
| --- | ---: | ---: | ---: | --- |
| kcat | 18,748 | 2,085 | 2,317 | log10 of turnover in s⁻¹ |
| Km | 33,346 | 3,706 | 4,117 | log10 of the Michaelis constant in mM |

The [six split CSVs and manifest](data/splits/) preserve the original CatPred-DB split files byte for byte. The manifest identifies excluded source rows and holds the SHA-256 for each file. The dataset discards invalid SMILES and non-finite targets in source order. In the prediction tables, sample_index is the zero-based index after filtering. The benchmark CSVs also include csv_row_index, the zero-based row in the original test file.

The baselines share the verified test rows for each task. Their [training protocols](evaluation/model_protocols.csv) document differences in ensemble size and use of validation data. The official CatPred Km predictions use a model trained on train plus validation. The available legacy CatPred kcat model was excluded because its train or validation data overlapped with 2,067 valid kcat test rows. See the [availability record](evaluation/baseline_availability.csv).

## Recalculate metrics and figures

Run from the repository root. For evaluation and plotting only, Python with NumPy, pandas, SciPy and Matplotlib is sufficient. The pinned versions are in requirements.txt.

~~~bash
python -m evaluation.reproduce_metrics --verify
python -m visualization.plot_evaluation
~~~

The first command checks split hashes, sample order, labels and prediction alignment. It recomputes R², RMSE, MAE, Pearson and Spearman statistics for the full test sets, sequence novelty groups and EC classes. Confidence intervals use 1,000 paired bootstrap draws over exact sequences with seed 20. The second command renders the OOD and EC summaries as PNG and SVG files.

| Task | Archived base R² | Archived corrected R² |
| --- | ---: | ---: |
| kcat | 0.617669 | 0.627436 |
| Km | 0.636419 | 0.651877 |

The baseline comparison uses corrected PocketCat predictions. The [per-member PocketCat CSVs](predictions/) contain both base and corrected log10 predictions. Raise 10 to a prediction to obtain the original unit.

## Rerun the fixed test sets

The reference environment used Python 3.10.12, PyTorch 2.1.0+cu121, Lightning 1.9.0, torch-scatter 2.1.2+pt21cu121, fair-esm 2.0.0 and RDKit 2023.09.2. The environment file targets Linux with CUDA 12.1. Use a torch-scatter build compatible with your PyTorch and CUDA installation. The inference script supports CPU and CUDA.

~~~bash
conda env create -f environment.yml
conda activate pocketcat
~~~

Download and verify both task archives as described in [checkpoints](checkpoints/README.md). Then prepare the features. The original CSVs contain source structure paths whose basenames serve as feature IDs. Place matching PDB inputs in data/structures/. The AlphaFold download and ESMFold scripts can populate structures where available. The archived study also used locally aligned pocket inputs. For exact agreement, supply the same structures and pocket alignment or point the config at the original extracted features. PDB files, cached features and logs are excluded from the distribution.

~~~bash
python -m data.preprocessing.prepare_structures --tasks kcat km
python -m data.preprocessing.prepare_pockets --tasks kcat km --p2rank /path/to/prank
python -m data.preprocessing.precompute_esm --task all
python -m inference.predict_test --task kcat --output outputs/kcat_test_predictions.csv
python -m inference.predict_test --task km --output outputs/km_test_predictions.csv
~~~

P2Rank is installed separately. Pocket preparation extracts residue probabilities and ESM-2 stores one residue embedding tensor per structure identifier. The dataset aligns pocket probabilities to the same residue window as the embeddings and pads atom graphs and residue sequences for batching. Long sequences follow the crop rule in data/preprocessing/precompute_esm.py. The inference command checks split and checkpoint hashes, runs every model, and applies the saved correction. The JSON report includes the prediction differences from the archive.

## Training

~~~bash
python -m train.train_kcat_ensemble --config configs/kcat_archived.yml
python -m train.train_ensemble --task km --config configs/pocketcat.yml
python -m train.fit_residual --task km --ensemble-dir /path/to/km_ensemble --output-dir outputs/km_calibration
~~~

The residual fitting command uses train and validation only. The fixed test-set reproduction uses the published estimators.

## Layout

| Directory | Contents |
| --- | --- |
| data/preprocessing and data/splits | Feature preparation and fixed splits with provenance |
| model and configs | Architectures and training parameters |
| train and inference | Ensemble training, calibration and fixed test evaluation |
| checkpoints | Release downloads and checksums |
| predictions | PocketCat and baseline predictions |
| evaluation and visualization | Metrics, protocols, confidence intervals and plotting |
