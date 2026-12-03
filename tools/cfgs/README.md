# TWIN Configuration Index

Configurations are grouped by dataset, training split (`split_20`, `split_50`, or `split_100`), and fusion method (`gate` for TWIN-G or `static` for TWIN-S). Filenames identify the CNN initialization source (`once`, `random`, or `kitti`), DSVT width (`w96` or `w192`), and training split.

| Dataset | Split | Fusion | Initialization | Width |
| --- | --- | --- | --- | --- |
| CMD-M1 | 20%, 100% | Gate / Static | ONCE / Random | W96 / W192 |
| TJSens | 20%, 50%, 100% | Gate / Static | ONCE / Random / KITTI | W96 / W192 |

Older static configuration filenames use `twin_s`; newer ones use `twin_static`. Both denote TWIN-S.

Data and checkpoint paths are relative to the `tools/` working directory.
