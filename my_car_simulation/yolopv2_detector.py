#!/usr/bin/env python3
"""
YOLOPv2 TorchScript GPU Inference Engine (Panoptic Driving Perception).

Provides simultaneous multi-task perception:
  1. Lane line segmentation mask (Mask lan duong)
  2. Drivable area segmentation mask (Vung duong chay)
  3. Traffic object / obstacle detection (Vat can)

Designed for NVIDIA CUDA GPUs (e.g. RTX A1000) with FP16 half-precision
for ~25-40 ms inference, with automatic CPU FP32 fallback when CUDA is absent.
"""

from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    F = None
    TORCH_AVAILABLE = False

try:
    import torchvision
    TORCHVISION_AVAILABLE = True
except ImportError:
    torchvision = None
    TORCHVISION_AVAILABLE = False


# Subset of COCO/BDD100K labels relevant to autonomous road obstacles
TRAFFIC_CLASS_NAMES: Dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    6: "train",
    7: "truck",
    9: "traffic_light",
    11: "stop_sign",
}

OBSTACLE_CLASS_IDS = {0, 1, 2, 3, 5, 6, 7}


@dataclass
class Detection:
    """Single object detection projected into image coordinates."""

    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in original image pixels
    conf: float
    cls_id: int
    label: str


@dataclass
class YOLOPv2Result:
    """Outputs produced by a single YOLOPv2 forward pass."""

    lane_mask: np.ndarray            # (H, W) uint8 {0, 255}
    drivable_mask: np.ndarray        # (H, W) uint8 {0, 255}
    detections: List[Detection] = field(default_factory=list)
    inference_ms: float = 0.0
    device_str: str = "UNINITIALIZED"


def letterbox(
    img: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
    auto: bool = True,
    stride: int = 32,
) -> Tuple[np.ndarray, Tuple[float, float], Tuple[float, float], Tuple[int, int, int, int]]:
    """Resize and pad image while keeping aspect ratio and stride alignment."""
    shape = img.shape[:2]  # (height, width)
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))  # (w, h)
    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]

    if auto:
        dw = np.mod(dw, stride)
        dh = np.mod(dh, stride)

    dw /= 2.0
    dh /= 2.0

    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, (r, r), (dw, dh), (top, bottom, left, right)


def _make_grid(nx: int, ny: int, device: "torch.device") -> "torch.Tensor":
    yv, xv = torch.meshgrid([torch.arange(ny, device=device), torch.arange(nx, device=device)], indexing="ij")
    return torch.stack((xv, yv), 2).view((1, 1, ny, nx, 2)).float()


def split_for_trace_model(
    pred: List["torch.Tensor"],
    anchor_grid: List["torch.Tensor"],
    strides: Tuple[int, ...] = (8, 16, 32),
) -> "torch.Tensor":
    """Decode raw multi-scale TorchScript detection heads into [B, N, 5 + nc]."""
    decoded = []
    for idx, head in enumerate(pred):
        if head.ndim == 4:
            # Reshape flattened [B, na*no, ny, nx] if a custom trace exported 4D
            bs, ch, ny, nx = head.shape
            na = anchor_grid[idx].shape[1]
            head = head.view(bs, na, ch // na, ny, nx).permute(0, 1, 3, 4, 2).contiguous()

        bs, _, ny, nx, no = head.shape
        y = head.float().sigmoid()
        grid = _make_grid(nx, ny, head.device)
        ag = anchor_grid[idx].float().to(head.device)
        y[..., 0:2] = (y[..., 0:2] * 2.0 - 0.5 + grid) * strides[idx]
        y[..., 2:4] = (y[..., 2:4] * 2.0) ** 2 * ag
        decoded.append(y.view(bs, -1, no))
    return torch.cat(decoded, dim=1)


def _xywh2xyxy(boxes: "torch.Tensor") -> "torch.Tensor":
    out = boxes.clone()
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
    return out


def _box_iou_single(box: "torch.Tensor", boxes: "torch.Tensor") -> "torch.Tensor":
    x1 = torch.maximum(box[0], boxes[:, 0])
    y1 = torch.maximum(box[1], boxes[:, 1])
    x2 = torch.minimum(box[2], boxes[:, 2])
    y2 = torch.minimum(box[3], boxes[:, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area_a = (box[2] - box[0]).clamp(min=0) * (box[3] - box[1]).clamp(min=0)
    area_b = (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
    return inter / (area_a + area_b - inter + 1e-6)


def _pure_torch_nms(boxes: "torch.Tensor", scores: "torch.Tensor", iou_thres: float) -> "torch.Tensor":
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        idx = order[0]
        keep.append(idx)
        if order.numel() == 1:
            break
        ious = _box_iou_single(boxes[idx], boxes[order[1:]])
        order = order[1:][ious <= iou_thres]
    return torch.stack(keep) if keep else torch.empty((0,), dtype=torch.long, device=boxes.device)


def non_max_suppression(
    prediction: "torch.Tensor",
    conf_thres: float = 0.30,
    iou_thres: float = 0.45,
    classes: Optional[List[int]] = None,
    max_det: int = 100,
) -> List["torch.Tensor"]:
    """Apply confidence filtering and class-aware NMS on decoded [B, N, 5 + nc] predictions."""
    max_wh = 4096
    output = [torch.zeros((0, 6), device=prediction.device)] * prediction.shape[0]
    xc = prediction[..., 4] > conf_thres

    for xi, x in enumerate(prediction):
        x = x[xc[xi]]
        if not x.shape[0]:
            continue

        x[:, 5:] *= x[:, 4:5]
        box = _xywh2xyxy(x[:, :4])

        conf, j = x[:, 5:].max(1, keepdim=True)
        x = torch.cat((box, conf, j.float()), 1)[conf.view(-1) > conf_thres]
        if classes is not None:
            cls_tensor = torch.tensor(classes, device=x.device)
            x = x[(x[:, 5:6] == cls_tensor).any(1)]

        if not x.shape[0]:
            continue

        x = x[x[:, 4].argsort(descending=True)[:3000]]
        c = x[:, 5:6] * max_wh
        boxes, scores = x[:, :4] + c, x[:, 4]
        if TORCHVISION_AVAILABLE:
            keep = torchvision.ops.nms(boxes, scores, iou_thres)
        else:
            keep = _pure_torch_nms(boxes, scores, iou_thres)
        output[xi] = x[keep[:max_det]]

    return output


def scale_coords(
    img1_shape: Tuple[int, int],
    coords: np.ndarray,
    img0_shape: Tuple[int, int],
    pad_wh: Tuple[float, float],
    gain: float,
) -> np.ndarray:
    """Rescale bounding boxes from letterboxed tensor coordinates back to original image pixels."""
    coords[:, [0, 2]] -= pad_wh[0]
    coords[:, [1, 3]] -= pad_wh[1]
    coords[:, :4] /= gain
    coords[:, [0, 2]] = np.clip(coords[:, [0, 2]], 0, img0_shape[1])
    coords[:, [1, 3]] = np.clip(coords[:, [1, 3]], 0, img0_shape[0])
    return coords


def _extract_segmentation_mask(
    tensor: "torch.Tensor",
    orig_shape: Tuple[int, int],
    net_shape: Tuple[int, int],
    pad_tblr: Tuple[int, int, int, int],
    threshold: float = 0.5,
) -> np.ndarray:
    """Convert YOLOPv2 segmentation logits to a binary uint8 mask matching orig_shape (H, W)."""
    if tensor.ndim == 4 and tensor.shape[1] >= 2:
        mask_t = torch.argmax(tensor, dim=1)[0]
    elif tensor.ndim == 4 and tensor.shape[1] == 1:
        mask_t = tensor[0, 0] > threshold
    elif tensor.ndim == 3:
        mask_t = tensor[0] > threshold
    else:
        mask_t = tensor > threshold

    # Ensure tensor spatial size matches net_shape before unpadding
    if tuple(mask_t.shape) != tuple(net_shape):
        mask_t = F.interpolate(
            mask_t.unsqueeze(0).unsqueeze(0).float(),
            size=net_shape,
            mode="nearest",
        )[0, 0]

    top, bottom, left, right = pad_tblr
    h_net, w_net = mask_t.shape
    y1 = top
    y2 = max(y1 + 1, h_net - bottom)
    x1 = left
    x2 = max(x1 + 1, w_net - right)

    cropped = mask_t[y1:y2, x1:x2].detach().cpu().numpy().astype(np.uint8) * 255
    return cv2.resize(cropped, (orig_shape[1], orig_shape[0]), interpolation=cv2.INTER_NEAREST)


def draw_yolopv2_overlay(
    bgr_image: np.ndarray,
    drivable_mask: Optional[np.ndarray],
    lane_mask: Optional[np.ndarray],
    detections: Optional[List[dict]] = None,
) -> np.ndarray:
    """Draw drivable area (green), lane lines (red/yellow), and obstacle boxes on BGR frame."""
    vis = bgr_image.copy()
    h, w = vis.shape[:2]

    if drivable_mask is not None and drivable_mask.shape[:2] == (h, w):
        da_active = drivable_mask > 0
        if np.any(da_active):
            green_layer = vis.copy()
            green_layer[da_active] = (40, 200, 60)
            cv2.addWeighted(green_layer, 0.30, vis, 0.70, 0, vis)

    if lane_mask is not None and lane_mask.shape[:2] == (h, w):
        ll_active = lane_mask > 0
        if np.any(ll_active):
            vis[ll_active] = (0, 215, 255)  # High-contrast yellow-amber lane overlay

    if detections:
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            # Rescale if drawn on resized canvas
            label = det.get("label", "obs")
            conf = det.get("conf", 0.0)
            dist = det.get("dist", None)
            color = (0, 60, 255) if (dist is not None and dist < 5.0) else (0, 165, 255)
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            text = f"{label} {conf:.2f}"
            if dist is not None and dist < 50.0:
                text += f" | {dist:.1f}m"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            ty = max(int(y1) - 4, th + 4)
            cv2.rectangle(vis, (int(x1), ty - th - 4), (int(x1) + tw + 6, ty + 2), color, -1)
            cv2.putText(vis, text, (int(x1) + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    return vis


class YOLOPv2Detector:
    """Wrapper around TorchScript YOLOPv2 for GPU-accelerated panoptic perception."""

    def __init__(
        self,
        weights_path: str,
        img_size: int = 640,
        conf_thres: float = 0.30,
        iou_thres: float = 0.45,
        use_gpu: bool = True,
        use_fp16: bool = True,
    ):
        if not TORCH_AVAILABLE:
            raise RuntimeError(
                "PyTorch is not installed. Install CUDA PyTorch on the GPU machine "
                "(e.g. pip install torch torchvision) to run YOLOPv2."
            )

        self.weights_path = weights_path
        self.img_size = int(img_size)
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)

        self.use_cuda = bool(use_gpu and torch.cuda.is_available())
        self.device = torch.device("cuda:0" if self.use_cuda else "cpu")
        self.half = bool(self.use_cuda and use_fp16)

        if self.use_cuda:
            torch.backends.cudnn.benchmark = True
            gpu_name = torch.cuda.get_device_name(0)
            precision = "FP16" if self.half else "FP32"
            self.device_str = f"CUDA {precision} ({gpu_name})"
        else:
            self.device_str = "CPU FP32"

        self.model = torch.jit.load(self.weights_path, map_location=self.device)
        self.model.eval()
        if self.half:
            self.model.half()

        self._warmup()

    def _warmup(self) -> None:
        """Run a dummy forward pass to initialize CUDA kernels and cuDNN plans."""
        dummy = torch.zeros((1, 3, self.img_size, self.img_size), device=self.device)
        if self.half:
            dummy = dummy.half()
        with torch.no_grad():
            _ = self.model(dummy)
        if self.use_cuda:
            torch.cuda.synchronize()

    def infer(self, bgr_image: np.ndarray) -> YOLOPv2Result:
        """Run YOLOPv2 inference on a single BGR image and return masks + detections."""
        orig_h, orig_w = bgr_image.shape[:2]
        img_lb, ratio, pad_wh, pad_tblr = letterbox(
            bgr_image, new_shape=(self.img_size, self.img_size), auto=True, stride=32
        )
        net_h, net_w = img_lb.shape[:2]

        # BGR -> RGB, HWC -> CHW, normalize [0, 1]
        rgb = img_lb[:, :, ::-1].transpose(2, 0, 1)
        rgb = np.ascontiguousarray(rgb)

        tensor = torch.from_numpy(rgb).to(self.device)
        tensor = tensor.half() if self.half else tensor.float()
        tensor /= 255.0
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)

        if self.use_cuda:
            torch.cuda.synchronize()
        t_start = time.perf_counter()

        with torch.no_grad():
            [pred, anchor_grid], seg, ll = self.model(tensor)
            pred_decoded = split_for_trace_model(pred, anchor_grid)
            det_list = non_max_suppression(
                pred_decoded,
                conf_thres=self.conf_thres,
                iou_thres=self.iou_thres,
            )

        if self.use_cuda:
            torch.cuda.synchronize()
        inference_ms = (time.perf_counter() - t_start) * 1000.0

        drivable_mask = _extract_segmentation_mask(seg, (orig_h, orig_w), (net_h, net_w), pad_tblr)
        lane_mask = _extract_segmentation_mask(ll, (orig_h, orig_w), (net_h, net_w), pad_tblr)

        detections: List[Detection] = []
        det_tensor = det_list[0]
        if det_tensor is not None and len(det_tensor) > 0:
            det_np = det_tensor.detach().cpu().numpy()
            det_np[:, :4] = scale_coords((net_h, net_w), det_np[:, :4], (orig_h, orig_w), pad_wh, ratio[0])
            for row in det_np:
                x1, y1, x2, y2, conf, cls_val = row
                cls_id = int(cls_val)
                label = TRAFFIC_CLASS_NAMES.get(cls_id, f"cls_{cls_id}")
                detections.append(
                    Detection(
                        bbox=(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))),
                        conf=float(conf),
                        cls_id=cls_id,
                        label=label,
                    )
                )

        return YOLOPv2Result(
            lane_mask=lane_mask,
            drivable_mask=drivable_mask,
            detections=detections,
            inference_ms=float(inference_ms),
            device_str=self.device_str,
        )
