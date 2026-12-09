import unittest
from tinygrad import Tensor
from tinygrad.nn.onnx import get_onnx_ops

Resize = get_onnx_ops()["Resize"]

# the same page as examples/grain_note.py, without the numpy dependency
class TestInterpolateRoi(unittest.TestCase):
  def _check(self, name:str, got, want:list[float]):
    flat = self._flatten(got)
    print(f"{name}: {[f'{v:.7f}' for v in flat]}")
    self.assertEqual(len(flat), len(want))
    for g, w in zip(flat, want): self.assertAlmostEqual(g, w, delta=1e-6, msg=f"{name}: {flat} != {want}")

  @staticmethod
  def _flatten(vals):
    if isinstance(vals, list): return [v for x in vals for v in TestInterpolateRoi._flatten(x)]
    return [float(vals)]

  def test_01_linear_no_window(self):  # 原线: existing linear must stay
    self._check("原线", Tensor([1., 2., 3., 4.]).interpolate((3,), mode="linear").tolist(), [1.1666666, 2.5000000, 3.8333335])

  def test_02_roi_full_to_five(self):  # 窗五: full window stretched to five cells
    self._check("窗五", Tensor([1., 2., 3., 4.]).interpolate((5,), mode="linear", roi=(0.0, 1.0)).tolist(),
                [1.0000000, 1.7500000, 2.5000000, 3.2500000, 4.0000000])

  def test_03_roi_quarter_shift(self):  # 窗移: window from a quarter to three quarters, still four cells
    self._check("窗移", Tensor([1., 2., 3., 4.]).interpolate((4,), mode="linear", roi=(0.25, 0.75)).tolist(),
                [1.7500000, 2.2500000, 2.7500000, 3.2500000])

  def test_04_roi_single_cell(self):  # 单格: full window collapsed to one cell lands on the center
    self._check("单格", Tensor([1., 2., 3., 4.]).interpolate((1,), mode="linear", roi=(0.0, 1.0)).tolist(), [2.5000000])

  def test_05_roi_out_of_bounds(self):  # 越界: window starts before the input, outside reads count as 0.5
    self._check("越界", Tensor([1., 2., 3., 4.]).interpolate((4,), mode="linear", roi=(-0.2, 1.0), extrapolation_value=0.5).tolist(),
                [0.7000000, 1.6000000, 2.8000002, 4.0000000])

  def test_06_roi_2d(self):  # 画面: vertical full window, horizontal quarter to three quarters
    sheet = Tensor([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]])
    self._check("画面", sheet.interpolate((2, 3), mode="linear", roi=(0.0, 0.25, 1.0, 0.75)).tolist(),
                [1.5000000, 2.0000000, 2.5000000, 7.5000000, 8.0000000, 8.5000000])

  def test_07_roi_nearest(self):  # 近邻: nearest cells inside the full window
    self._check("近邻", Tensor([1., 2., 3., 4.]).interpolate((3,), mode="nearest", roi=(0.0, 1.0)).tolist(),
                [1.0000000, 2.0000000, 4.0000000])

  def _resize(self, x, roi, sizes, mode):
    return Resize(x, roi, None, sizes, mode=mode, coordinate_transformation_mode="tf_crop_and_resize", extrapolation_value=0.5).tolist()

  def test_08_resize_roi_shift(self):  # 直移: same window through the Resize path, same-length output must not pass through
    packed = Tensor([1., 2., 3., 4.]).reshape(1, 1, 1, 4)
    self._check("直移", self._resize(packed, [0, 0, 0, 0.25, 1, 1, 1, 0.75], [1, 1, 1, 4], "linear"),
                [1.7500000, 2.2500000, 2.7500000, 3.2500000])

  def test_09_resize_roi_2d(self):  # 直画面: roi endpoints land on the two resized axes
    packed_sheet = Tensor([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]]).reshape(1, 1, 3, 3)
    self._check("直画面", self._resize(packed_sheet, [0, 0, 0.0, 0.25, 1, 1, 1.0, 0.75], [1, 1, 2, 3], "linear"),
                [1.5000000, 2.0000000, 2.5000000, 7.5000000, 8.0000000, 8.5000000])

  def test_10_resize_roi_nearest(self):  # 直近: nearest through the Resize path
    packed = Tensor([1., 2., 3., 4.]).reshape(1, 1, 1, 4)
    self._check("直近", self._resize(packed, [0, 0, 0, 0.0, 1, 1, 1, 1.0], [1, 1, 1, 3], "nearest"),
                [1.0000000, 2.0000000, 4.0000000])

  def test_11_roi_gradient(self):  # 梯度: the shifted four cells summed, backprop to the four readings
    src = Tensor([1., 2., 3., 4.])
    src.interpolate((4,), mode="linear", roi=(0.25, 0.75)).sum().backward()
    self.assertIsNotNone(src.grad)
    self._check("梯度", src.grad.tolist(), [0.2500000, 1.7500000, 1.7500000, 0.2500000])

  def test_12_cubic_no_window(self):  # 立方: cubic without a window must stay
    packed = Tensor([1., 2., 3., 4.]).reshape(1, 1, 1, 4)
    self._check("立方", Resize(packed, None, None, [1, 1, 1, 5], mode="cubic").tolist(),
                [0.9392502, 1.6107507, 2.5000000, 3.3892500, 4.0607481])

if __name__ == "__main__": unittest.main()
