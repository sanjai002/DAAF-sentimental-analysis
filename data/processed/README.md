# data/processed

The Stage 1 processed splits are written once to `outputs/stage_1/{train,validation,test}_processed.csv`.
They are not duplicated here, which avoids keeping two diverging copies. Load them with `daaf.data_loading.load_processed_split(split)`.
