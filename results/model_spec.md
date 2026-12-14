# Model spec - ONNX export

| item | value |
| --- | --- |
| file | `models/wavelet_direction.onnx` (698 bytes) |
| opset | 15 |
| input name | `features` |
| input shape | `[batch, 12]` |
| input dtype | `float32` |
| outputs | `label, probabilities` - use `probabilities[:, 1]` |
| preprocessing | embedded in the graph (StandardScaler), feed raw features |
| verification | max abs diff 8.53e-08 (tolerance 1e-06) -> PASS |

Feature order (must match the production feature builder exactly):

| # | feature |
| --- | --- |
| 0 | `mom1` |
| 1 | `mom5` |
| 2 | `mom20` |
| 3 | `log_vol` |
| 4 | `skew` |
| 5 | `kurt` |
| 6 | `d1_share` |
| 7 | `d2_share` |
| 8 | `d3_share` |
| 9 | `d4_share` |
| 10 | `approx_share` |
| 11 | `log_d4_d1` |

## Verification

| split | rows | max abs diff | mean abs diff |
| --- | --- | --- | --- |
| train | 1400 | 6.91e-08 | 1.57e-08 |
| holdout | 857 | 8.53e-08 | 1.88e-08 |

## Calling it

Python:

```python
import numpy as np, onnxruntime as ort
sess = ort.InferenceSession("models/wavelet_direction.onnx", providers=["CPUExecutionProvider"])
prob_up = sess.run(None, {"features": x.astype(np.float32)})[0]
```

C# (ONNX Runtime):

```csharp
using var session = new InferenceSession("models/wavelet_direction.onnx");
var input = new DenseTensor<float>(features, new[] { 1, 12 });
var results = session.Run(new[] { NamedOnnxValue.CreateFromTensor("features", input) });
float probUp = results.First().AsTensor<float>()[0];
```

The graph expects a float32 tensor of shape ``[batch, 12]`` and
returns ``P(next bar up)``. Training used the first 1400 decision
rows only; nothing from the holdout slice entered the fit.
