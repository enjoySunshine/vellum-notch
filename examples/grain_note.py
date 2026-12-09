import numpy as np
from tinygrad import Tensor
from tinygrad.nn.onnx import get_onnx_ops

Resize = get_onnx_ops()["Resize"]
line = Tensor([1, 2, 3, 4]).float()
sheet = Tensor(np.arange(1, 10, dtype=np.float32).reshape(3, 3))
packed = line.reshape(1, 1, 1, 4)
packed_sheet = sheet.reshape(1, 1, 3, 3)

def show(name, values):
    print(name, " ".join(f"{float(v):.7f}" for v in np.array(values).reshape(-1)))

def attempt(name, fn):
    try:
        show(name, fn())
    except Exception as e:
        line_err = str(e).splitlines()
        print(name, type(e).__name__, line_err[0] if line_err else "")

show("原线", line.interpolate((3,), mode="linear").numpy())
attempt("窗五", lambda: line.interpolate((5,), mode="linear", roi=(0.0, 1.0)).numpy())
attempt("窗移", lambda: line.interpolate((4,), mode="linear", roi=(0.25, 0.75)).numpy())
attempt("单格", lambda: line.interpolate((1,), mode="linear", roi=(0.0, 1.0)).numpy())
attempt("越界", lambda: line.interpolate((4,), mode="linear", roi=(-0.2, 1.0), extrapolation_value=0.5).numpy())
attempt("画面", lambda: sheet.interpolate((2, 3), mode="linear", roi=(0.0, 0.25, 1.0, 0.75)).numpy())
attempt("近邻", lambda: line.interpolate((3,), mode="nearest", roi=(0.0, 1.0)).numpy())

def resize(x, roi, sizes, mode):
    return Resize(x, roi, None, sizes, mode=mode, coordinate_transformation_mode="tf_crop_and_resize", extrapolation_value=0.5).numpy()

attempt("直移", lambda: resize(packed, [0, 0, 0, 0.25, 1, 1, 1, 0.75], [1, 1, 1, 4], "linear"))
attempt("直画面", lambda: resize(packed_sheet, [0, 0, 0.0, 0.25, 1, 1, 1.0, 0.75], [1, 1, 2, 3], "linear"))
attempt("直近", lambda: resize(packed, [0, 0, 0, 0.0, 1, 1, 1, 1.0], [1, 1, 1, 3], "nearest"))

def graded():
    src = Tensor([1, 2, 3, 4]).float()
    out = src.interpolate((4,), mode="linear", roi=(0.25, 0.75))
    out.sum().backward()
    return src.grad.numpy()

attempt("梯度", graded)
attempt("立方", lambda: Resize(packed, None, None, [1, 1, 1, 5], mode="cubic").numpy())
