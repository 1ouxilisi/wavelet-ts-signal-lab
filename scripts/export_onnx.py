"""Train the direction model and export it to ONNX, then verify the export.

The brief calls for a model the C#/.NET execution layer can load, with input/output
specified. This script produces:

* ``models/wavelet_direction.onnx`` - StandardScaler + logistic regression in one graph
* ``results/model_spec.md`` - feature order, tensor names, shapes, dtypes, tolerance

Verification compares ONNX Runtime output against scikit-learn on every training row
and on a held-out slice; the export is only accepted if the maximum absolute
difference in probability stays under ``TOL``.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", message="'C' was deprecated")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wavelab import (  # noqa: E402
    FEATURE_NAMES,
    build_matrix,
    default_model,
    load_fred_csv,
)

TOL = 1e-6
WINDOW = 256
WAVELET = "sym8"
LEVEL = 4
TRAIN_ROWS = 1400          # fit on the first 1400 decision rows
INPUT_NAME = "features"
OUTPUT_NAME = "prob_up"


def main() -> None:
    import onnx
    import onnxruntime as ort
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    series = load_fred_csv(ROOT / "data" / "SP500.csv")
    X, y, idx = build_matrix(series.log_ret, window=WINDOW, kind="wavelet",
                             wavelet=WAVELET, level=LEVEL)
    X_train, y_train = X[:TRAIN_ROWS], y[:TRAIN_ROWS]
    X_hold = X[TRAIN_ROWS:]

    model = default_model()
    model.fit(X_train, y_train)

    options = {id(model): {"zipmap": False}}
    onnx_model = convert_sklearn(
        model,
        initial_types=[(INPUT_NAME, FloatTensorType([None, X.shape[1]]))],
        target_opset=15,
        options=options,
    )
    onnx.checker.check_model(onnx_model)

    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    path = models_dir / "wavelet_direction.onnx"
    path.write_bytes(onnx_model.SerializeToString())

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]

    prob_key = "probabilities" if "probabilities" in out_names else out_names[-1]

    def ort_proba(a: np.ndarray) -> np.ndarray:
        out = sess.run([prob_key], {in_name: a.astype(np.float32)})[0]
        return np.asarray(out)

    def align(prob_tensor: np.ndarray) -> np.ndarray:
        """Return P(class 1) whether the export emits [n, 2] or [n, 1]."""
        arr = np.asarray(prob_tensor)
        if arr.ndim == 2 and arr.shape[1] == 2:
            return arr[:, 1]
        return arr.reshape(-1)

    diffs = {}
    for name, block in (("train", X_train), ("holdout", X_hold)):
        if len(block) == 0:
            continue
        skl = model.predict_proba(block)[:, 1]
        got = align(ort_proba(block))
        diffs[name] = {
            "rows": int(len(block)),
            "max_abs_diff": float(np.max(np.abs(skl - got))),
            "mean_abs_diff": float(np.mean(np.abs(skl - got))),
        }

    worst = max(v["max_abs_diff"] for v in diffs.values())
    ok = worst < TOL
    spec = {
        "file": str(path.relative_to(ROOT)),
        "bytes": path.stat().st_size,
        "opset": 15,
        "input": {"name": in_name, "shape": ["batch", int(X.shape[1])], "dtype": "float32",
                  "feature_order": FEATURE_NAMES},
        "output": {"names": out_names, "semantics": "P(next bar up)", "dtype": "float32"},
        "training": {"rows": int(len(X_train)), "window": WINDOW, "wavelet": WAVELET,
                     "level": LEVEL, "train_accuracy": float(model.score(X_train, y_train))},
        "verification": {"tolerance": TOL, "max_abs_diff": worst, "per_split": diffs,
                         "passed": bool(ok)},
    }
    (ROOT / "results" / "model_spec.md").write_text(_spec_md(spec), encoding="utf-8")
    (ROOT / "results" / "model_spec.json").write_text(json.dumps(spec, indent=2),
                                                      encoding="utf-8")

    print(f"exported {path} ({spec['bytes']} bytes), outputs={out_names}")
    for k, v in diffs.items():
        print(f"  {k}: rows={v['rows']} max_abs_diff={v['max_abs_diff']:.2e}")
    print("PASS" if ok else "FAIL - export does not match scikit-learn within tolerance")
    if not ok:
        raise SystemExit(1)


def _spec_md(spec: dict) -> str:
    feats = spec["input"]["feature_order"]
    feat_rows = "\n".join(f"| {i} | `{n}` |" for i, n in enumerate(feats))
    splits = "\n".join(
        f"| {k} | {v['rows']} | {v['max_abs_diff']:.2e} | {v['mean_abs_diff']:.2e} |"
        for k, v in spec["verification"]["per_split"].items()
    )
    return f"""# Model spec - ONNX export

| item | value |
| --- | --- |
| file | `{spec['file']}` ({spec['bytes']} bytes) |
| opset | {spec['opset']} |
| input name | `{spec['input']['name']}` |
| input shape | `[{spec['input']['shape'][0]}, {spec['input']['shape'][1]}]` |
| input dtype | `{spec['input']['dtype']}` |
| outputs | `{", ".join(spec['output']['names'])}` - use `probabilities[:, 1]` |
| preprocessing | embedded in the graph (StandardScaler), feed raw features |
| verification | max abs diff {spec['verification']['max_abs_diff']:.2e} (tolerance {spec['verification']['tolerance']:.0e}) -> {'PASS' if spec['verification']['passed'] else 'FAIL'} |

Feature order (must match the production feature builder exactly):

| # | feature |
| --- | --- |
{feat_rows}

## Verification

| split | rows | max abs diff | mean abs diff |
| --- | --- | --- | --- |
{splits}

## Calling it

Python:

```python
import numpy as np, onnxruntime as ort
sess = ort.InferenceSession("{spec['file']}", providers=["CPUExecutionProvider"])
prob_up = sess.run(None, {{"features": x.astype(np.float32)}})[0]
```

C# (ONNX Runtime):

```csharp
using var session = new InferenceSession("{spec['file']}");
var input = new DenseTensor<float>(features, new[] {{ 1, {spec['input']['shape'][1]} }});
var results = session.Run(new[] {{ NamedOnnxValue.CreateFromTensor("features", input) }});
float probUp = results.First().AsTensor<float>()[0];
```

The graph expects a float32 tensor of shape ``[batch, {spec['input']['shape'][1]}]`` and
returns ``P(next bar up)``. Training used the first {spec['training']['rows']} decision
rows only; nothing from the holdout slice entered the fit.
"""


if __name__ == "__main__":
    main()