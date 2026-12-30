# Published model weights

Download the two task archives from the [PocketCat release](https://github.com/wang-lan-hua/PocketCat/releases/tag/v1.0.0). Each archive contains ten model parameter files, the training-neighbor reference and fitted ridge estimators. Each manifest records the split hashes, model hashes and training epoch indices. The seed field is the configured base seed stored in each source checkpoint.

| Task | Archive | SHA-256 |
| --- | --- | --- |
| kcat | pocketcat_kcat_models.tar | 8526c9dbc50d3255318707321b2e10b0cdd3a0ab62da0b44eaacb22fca3e7911 |
| Km | pocketcat_km_models.tar | e393525433dcc7d3a3b169aee8764ccdb2d8c7dba47724830d897cf4a17cd7a0 |

Verify the hashes before extraction. Run the commands from the repository root with the archives in the working directory.

~~~bash
tar -xf pocketcat_kcat_models.tar -C checkpoints
tar -xf pocketcat_km_models.tar -C checkpoints
~~~

The resulting directories are checkpoints/kcat and checkpoints/km. The checked-in manifests list the same components and hashes as the copies inside the archives. Use the joblib files from this release with the pinned scikit-learn version.
