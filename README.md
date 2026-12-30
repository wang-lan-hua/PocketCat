# PocketCat

PocketCat predicts enzyme kinetic parameters from protein and molecular inputs. It conditions graph messages on the enzyme representation and uses pocket weights to guide atom-to-residue attention. Each task has a separate ensemble. A ridge model fitted on validation residuals uses descriptors and neighbors from the training set to correct the ensemble prediction.

## Held-out predictions

The three CSVs contain the full-model runs selected in the original evaluation configuration (`config_ood_ec.yml`). Each file contains the measured log target, ten individual predictions and the ensemble predictions before and after correction. The table reports R² recomputed from these files.

| Task | Records | Base R² | Corrected R² | File |
| --- | ---: | ---: | ---: | --- |
| kcat (s⁻¹) | 2,317 | 0.617669 | 0.627436 | [kcat](predictions/kcat_test_predictions.csv) |
| Km (mM) | 4,117 | 0.636419 | 0.651877 | [Km](predictions/km_test_predictions.csv) |
| Ki (mM) | 1,193 | 0.633308 | 0.642970 | [Ki](predictions/ki_test_predictions.csv) |

`sample_index` starts at zero in the **filtered** test set. Each target and prediction is on the log10 scale. Use `10 ** value` for the original units. Compare `target_log10` with `ensemble_base_log10` or `ensemble_corrected_log10`. The corrected ensemble has its own fitted corrector.

The archived run identifiers are

- kcat — `0122_2007_Ens_DICAN_Layer3_xiaorong1_pk_VIP`
- Km — `0909_195741_Ensemble_km_DICAN_Layer3_kcatkmki_v1_n10_seed20_pk`
- Ki — `0909_195715_Ensemble_ki_DICAN_Layer3_kcatkmki_v1_n10_seed20_pk`

## Code and inputs

- `srckcatkmkiv1/` contains the model, dataset, batch processing and ESM-2 and P2Rank preparation scripts. `trainv1.py` trains one model. `trainv1jicheng.py` trains and evaluates an ensemble.
- `src_v2_xiaorong1/` supplies the earlier architecture required by the archived kcat checkpoints. Its training entry point reads `config_v2_xiaorong1.yml` from the working directory. This configuration points to a separate datav4 experiment. The archived kcat evaluation used the standard random split.
- `test_neighbor_residual.py` loads both checkpoint formats and uses the training-neighbor features and fitting functions in `useless/kmtry/optimize.py`. The export retains this original import path. Ablation models are omitted.

The CSVs can be analyzed directly. To train or run inference, supply the task-specific CatPred-DB split files, residue embeddings and pocket weights under the paths in `configv1.yml`. For inference, also supply compatible checkpoints. Structure files, raw datasets, weights, caches and logs are excluded. The exported YAML files use relative paths. For existing checkpoints, the split paths must match their saved configuration.

The Python 3.10 environment used for the entry-point checks contained PyTorch 2.1.0, torch-scatter 2.1.2+pt21cu121, PyTorch Lightning 1.9.0, TorchMetrics 1.2.0, fair-esm 2.0.0, RDKit 2023.9.2, NumPy 1.26.0, pandas 2.1.1, SciPy 1.11.3, scikit-learn 1.3.1, PyYAML 6.0.1, tqdm 4.66.1 and joblib 1.3.2. Match the torch-scatter build to the PyTorch and CUDA installation.

## Example commands

Run from the repository root. Select one of `kcat`, `km` or `ki` explicitly. The first two commands prepare features if needed and require the input CSVs, P2Rank and structures referenced by `pdbpath`.

```bash
python srckcatkmkiv1/data/prepare_pockets.py --tasks km --p2rank /path/to/prank
python srckcatkmkiv1/data/precompute_esm.py --task km
python trainv1jicheng.py --task km --check-data
python trainv1jicheng.py --task km
```

For an existing ten-model ensemble, replace the example path with its directory.

```bash
python trainv1jicheng.py --task km --test-only /path/to/ensemble
python test_neighbor_residual.py --task km --ensemble-dir /path/to/ensemble --expected-checkpoints 10
```

The correction script requires labeled training and validation splits. It writes results under `diagnostics/neighbor_residual/`. The archived prediction files in `predictions/` remain separate.
