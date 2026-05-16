from __future__ import annotations

import os
import queue
import threading
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch
from PIL import Image, ImageOps, ImageTk

try:
    import cv2
except Exception:  # pragma: no cover - OpenCV is optional at import time.
    cv2 = None

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except Exception as exc:  # pragma: no cover - handled in main().
    DND_FILES = None
    TkinterDnD = None
    TKDND_IMPORT_ERROR = exc
else:
    TKDND_IMPORT_ERROR = None

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import open_clip


SUPPORTED_EXTENSIONS = {
    ".bmp",
    ".gif",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}

DEFAULT_MODEL = "ViT-B-32"
DEFAULT_PRETRAINED = "laion2b_s34b_b79k"
DEFAULT_FACE_WEIGHT = 0.70
THUMBNAIL_SIZE = (96, 96)
FaceBox = tuple[int, int, int, int]


@dataclass(frozen=True)
class EmbeddingPair:
    full: np.ndarray
    face: np.ndarray


@dataclass(frozen=True)
class ScoreResult:
    path: Path
    score: float
    cosine: float
    face_cosine: float
    full_cosine: float


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0:
        return 0.0
    return float(np.dot(a, b) / denominator)


def cosine_to_score(cosine: float) -> float:
    """Map cosine similarity from [-1, 1] to a user-facing 0-100 score."""
    return clamp((cosine + 1.0) * 50.0, 0.0, 100.0)


def normalize_box(box: FaceBox, image_w: int, image_h: int) -> Optional[FaceBox]:
    x1, y1, x2, y2 = box
    left = int(clamp(min(x1, x2), 0, image_w))
    top = int(clamp(min(y1, y2), 0, image_h))
    right = int(clamp(max(x1, x2), 0, image_w))
    bottom = int(clamp(max(y1, y2), 0, image_h))
    if right - left < 4 or bottom - top < 4:
        return None
    return left, top, right, bottom


def pad_to_square(image: Image.Image) -> Image.Image:
    width, height = image.size
    if width == height:
        return image

    side = max(width, height)
    canvas = Image.new("RGB", (side, side), "#f1f4f8")
    canvas.paste(image, ((side - width) // 2, (side - height) // 2))
    return canvas


def crop_manual_face(image: Image.Image, box: FaceBox) -> Image.Image:
    normalized = normalize_box(box, image.width, image.height)
    if normalized is None:
        return detect_face_priority_crop(image)
    return pad_to_square(image.crop(normalized))


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS


def build_openclip_options() -> dict[str, list[str]]:
    options: dict[str, list[str]] = {}
    try:
        pairs = open_clip.list_pretrained()
    except Exception:
        pairs = [(DEFAULT_MODEL, DEFAULT_PRETRAINED)]

    for model_name, pretrained_name in pairs:
        options.setdefault(str(model_name), []).append(str(pretrained_name))

    options.setdefault(DEFAULT_MODEL, [])
    if DEFAULT_PRETRAINED not in options[DEFAULT_MODEL]:
        options[DEFAULT_MODEL].append(DEFAULT_PRETRAINED)

    return {
        model_name: sorted(set(pretrained_names), key=str.casefold)
        for model_name, pretrained_names in sorted(options.items(), key=lambda item: item[0].casefold())
    }


def describe_model(model_name: str) -> str:
    lower = model_name.lower()
    if lower.startswith("vit-b-32"):
        return "ViT-B/32: 빠르고 가벼운 기본형. 대량 비교와 CPU 실행에 무난합니다."
    if lower.startswith("vit-b-16"):
        return "ViT-B/16: B/32보다 세밀한 패치로 비교해 정확도와 속도의 균형이 좋습니다."
    if lower.startswith("vit-l-14"):
        return "ViT-L/14: 더 큰 모델. 유사도 품질은 좋지만 CPU에서는 느리고 VRAM을 더 씁니다."
    if any(token in lower for token in ("vit-h", "vit-g", "vit-big", "vit-so", "vit-e")):
        return "대형 ViT: 의미 이해력은 강하지만 매우 느리고 VRAM 요구량이 큽니다."
    if lower.startswith("rn"):
        return "ResNet 계열: 오래된 CNN 기반 CLIP. 비교적 가볍지만 ViT 계열보다 표현력이 낮을 수 있습니다."
    if "convnext" in lower:
        return "ConvNeXt 계열: CNN 기반 최신 계열. 품질은 좋지만 모델에 따라 무겁습니다."
    if "eva" in lower:
        return "EVA 계열: 큰 ViT 기반 고성능 모델. 정확도 우선일 때 좋지만 무겁습니다."
    if "siglip" in lower:
        return "SigLIP 계열: CLIP과 유사한 이미지-텍스트 임베딩 모델. 일반 의미 비교에 강합니다."
    if "coca" in lower:
        return "CoCa 계열: CLIP식 비교와 캡션 학습을 함께 사용한 모델입니다."
    return "OpenCLIP 모델: 이미지 특징을 벡터로 바꿔 cosine similarity 비교에 사용합니다."


def describe_pretrained(pretrained_name: str) -> str:
    lower = pretrained_name.lower()
    if "laion2b" in lower:
        return "LAION-2B: 매우 큰 웹 이미지 데이터 기반. 범용 이미지 비교 기본값으로 좋습니다."
    if "laion400m" in lower:
        return "LAION-400M: LAION 기반의 비교적 오래된 범용 가중치입니다."
    if lower == "openai":
        return "OpenAI: 원본 CLIP 가중치. 안정적인 기준점으로 쓸 수 있습니다."
    if "datacomp" in lower:
        return "DataComp: 정제된 데이터셋 기반. 최신 범용 성능이 좋은 편입니다."
    if "commonpool" in lower:
        return "CommonPool: 대규모 공개 데이터 기반 가중치입니다."
    if "metaclip" in lower:
        return "MetaCLIP: 데이터 정제 방식에 초점을 둔 범용 CLIP 가중치입니다."
    if "yfcc" in lower:
        return "YFCC: Flickr 기반 구형 데이터셋 가중치입니다."
    return "선택한 모델 구조에 맞는 pretrained 가중치입니다."


def iter_image_files(paths: Iterable[Path]) -> list[Path]:
    found: list[Path] = []
    for path in paths:
        if is_image_file(path):
            found.append(path)
        elif path.is_dir():
            for child in sorted(path.rglob("*")):
                if is_image_file(child):
                    found.append(child)
    return found


def load_rgb_image(path: Path) -> Image.Image:
    image = Image.open(path)
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def expanded_box(
    x: int,
    y: int,
    w: int,
    h: int,
    image_w: int,
    image_h: int,
    scale: float = 1.75,
) -> tuple[int, int, int, int]:
    cx = x + w / 2
    cy = y + h / 2
    side = max(w, h) * scale
    left = int(round(cx - side / 2))
    top = int(round(cy - side / 2))
    right = int(round(cx + side / 2))
    bottom = int(round(cy + side / 2))

    if left < 0:
        right -= left
        left = 0
    if top < 0:
        bottom -= top
        top = 0
    if right > image_w:
        left -= right - image_w
        right = image_w
    if bottom > image_h:
        top -= bottom - image_h
        bottom = image_h

    return (
        max(0, left),
        max(0, top),
        min(image_w, right),
        min(image_h, bottom),
    )


def upper_face_fallback_crop(image: Image.Image) -> Image.Image:
    """Anime-friendly fallback: prioritize the upper-center region where faces usually sit."""
    w, h = image.size
    if w <= 0 or h <= 0:
        return image

    side = int(min(w, h * 0.72))
    side = max(1, side)
    center_x = w // 2
    center_y = int(h * 0.38)

    left = center_x - side // 2
    top = center_y - side // 2
    right = left + side
    bottom = top + side

    if left < 0:
        right -= left
        left = 0
    if top < 0:
        bottom -= top
        top = 0
    if right > w:
        left -= right - w
        right = w
    if bottom > h:
        top -= bottom - h
        bottom = h

    return image.crop((max(0, left), max(0, top), min(w, right), min(h, bottom)))


def detect_face_priority_crop(image: Image.Image) -> Image.Image:
    if cv2 is None:
        return upper_face_fallback_crop(image)

    np_image = np.array(image)
    gray = cv2.cvtColor(np_image, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)

    candidates: list[tuple[int, int, int, int]] = []
    cascade_names = [
        "haarcascade_frontalface_default.xml",
        "haarcascade_frontalface_alt2.xml",
        "haarcascade_profileface.xml",
    ]
    for cascade_name in cascade_names:
        cascade_path = Path(cv2.data.haarcascades) / cascade_name
        if not cascade_path.exists():
            continue
        cascade = cv2.CascadeClassifier(str(cascade_path))
        if cascade.empty():
            continue
        faces = cascade.detectMultiScale(
            gray,
            scaleFactor=1.08,
            minNeighbors=4,
            minSize=(max(24, image.width // 18), max(24, image.height // 18)),
        )
        candidates.extend(tuple(map(int, face)) for face in faces)

    if not candidates:
        return upper_face_fallback_crop(image)

    x, y, w, h = max(candidates, key=lambda box: box[2] * box[3])
    return image.crop(expanded_box(x, y, w, h, image.width, image.height))


class ClipEngine:
    def __init__(self, model_name: str, pretrained: str, device_mode: str) -> None:
        self.device = self._resolve_device(device_mode)
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
            device=self.device,
        )
        self.model.eval()

    @staticmethod
    def _resolve_device(device_mode: str) -> torch.device:
        if device_mode == "cuda":
            if not torch.cuda.is_available():
                cuda_build = torch.version.cuda or "없음"
                raise RuntimeError(
                    "CUDA가 선택되었지만 현재 PyTorch에서 CUDA를 사용할 수 없습니다.\n\n"
                    f"torch: {torch.__version__}\n"
                    f"torch CUDA build: {cuda_build}\n"
                    f"CUDA device count: {torch.cuda.device_count()}\n\n"
                    "Device를 auto/cpu로 바꾸거나, NVIDIA GPU가 있다면 CUDA 지원 PyTorch를 설치하세요."
                )
            return torch.device("cuda")
        if device_mode == "cpu":
            return torch.device("cpu")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def encode_image(self, image: Image.Image) -> np.ndarray:
        tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            features = self.model.encode_image(tensor)
            features = features / features.norm(dim=-1, keepdim=True)
        return features.squeeze(0).detach().cpu().float().numpy()

    def encode_pair(self, path: Path, manual_face_box: Optional[FaceBox] = None) -> EmbeddingPair:
        image = load_rgb_image(path)
        face_crop = (
            crop_manual_face(image, manual_face_box)
            if manual_face_box is not None
            else detect_face_priority_crop(image)
        )
        return EmbeddingPair(
            full=self.encode_image(image),
            face=self.encode_image(face_crop),
        )


class SimilarityWorker(threading.Thread):
    def __init__(
        self,
        output_queue: "queue.Queue[tuple[str, object]]",
        reference_path: Path,
        candidate_paths: list[Path],
        model_name: str,
        pretrained: str,
        device_mode: str,
        face_weight: float,
        manual_face_boxes: dict[str, FaceBox],
    ) -> None:
        super().__init__(daemon=True)
        self.output_queue = output_queue
        self.reference_path = reference_path
        self.candidate_paths = candidate_paths
        self.model_name = model_name
        self.pretrained = pretrained
        self.device_mode = device_mode
        self.face_weight = face_weight
        self.manual_face_boxes = manual_face_boxes

    def _manual_box_for(self, path: Path) -> Optional[FaceBox]:
        return self.manual_face_boxes.get(str(path.resolve()))

    def run(self) -> None:
        try:
            self.output_queue.put(("status", "OpenCLIP 모델을 불러오는 중..."))
            engine = ClipEngine(self.model_name, self.pretrained, self.device_mode)

            self.output_queue.put(("status", "기준 이미지 임베딩 계산 중..."))
            reference = engine.encode_pair(
                self.reference_path,
                self._manual_box_for(self.reference_path),
            )

            results: list[ScoreResult] = []
            total = len(self.candidate_paths)
            for index, candidate_path in enumerate(self.candidate_paths, start=1):
                self.output_queue.put(
                    ("status", f"{index}/{total} 비교 중: {candidate_path.name}")
                )
                candidate = engine.encode_pair(
                    candidate_path,
                    self._manual_box_for(candidate_path),
                )
                face_cosine = cosine_similarity(reference.face, candidate.face)
                full_cosine = cosine_similarity(reference.full, candidate.full)
                combined_cosine = (
                    self.face_weight * face_cosine
                    + (1.0 - self.face_weight) * full_cosine
                )
                result = ScoreResult(
                    path=candidate_path,
                    score=cosine_to_score(combined_cosine),
                    cosine=combined_cosine,
                    face_cosine=face_cosine,
                    full_cosine=full_cosine,
                )
                results.append(result)
                self.output_queue.put(("result", result))
                self.output_queue.put(("progress", index / total if total else 1.0))

            results.sort(key=lambda item: item.score, reverse=True)
            self.output_queue.put(("done", results))
        except Exception:
            self.output_queue.put(("error", traceback.format_exc()))


class DropPanel(ttk.Frame):
    def __init__(self, master: tk.Misc, title: str, detail: str) -> None:
        super().__init__(master, padding=10)
        self.configure(style="Drop.TFrame")
        self.title_label = ttk.Label(self, text=title, style="DropTitle.TLabel")
        self.detail_label = ttk.Label(self, text=detail, style="DropDetail.TLabel")
        self.title_label.pack(anchor="center", pady=(8, 2))
        self.detail_label.pack(anchor="center", pady=(0, 8))

    def bind_drop(self, callback) -> None:
        if DND_FILES is None:
            return
        self.drop_target_register(DND_FILES)
        self.dnd_bind("<<Drop>>", callback)
        self.title_label.drop_target_register(DND_FILES)
        self.title_label.dnd_bind("<<Drop>>", callback)
        self.detail_label.drop_target_register(DND_FILES)
        self.detail_label.dnd_bind("<<Drop>>", callback)


class FaceBoxDialog:
    def __init__(
        self,
        master: tk.Misc,
        path: Path,
        existing_box: Optional[FaceBox],
        allow_next: bool = False,
        position_text: str = "",
    ) -> None:
        self.window = tk.Toplevel(master)
        title_prefix = f"얼굴 영역 지정 {position_text}" if position_text else "얼굴 영역 지정"
        self.window.title(f"{title_prefix} - {path.name}")
        self.window.geometry("+120+80")
        self.window.transient(master)
        self.window.grab_set()

        self.path = path
        self.result: Optional[FaceBox] = None
        self.action = "cancel"
        self.clear_requested = False
        self.start: Optional[tuple[int, int]] = None
        self.current_display_box: Optional[FaceBox] = None
        self.rect_id: Optional[int] = None

        self.image = load_rgb_image(path)
        self.display_image = self.image.copy()
        self.display_image.thumbnail((900, 620), Image.Resampling.LANCZOS)
        self.scale_x = self.image.width / self.display_image.width
        self.scale_y = self.image.height / self.display_image.height
        self.photo = ImageTk.PhotoImage(self.display_image)

        outer = ttk.Frame(self.window, padding=12)
        outer.pack(fill="both", expand=True)

        if position_text:
            ttk.Label(
                outer,
                text=f"{position_text}  {path.name}",
                font=("Segoe UI Semibold", 10),
            ).pack(anchor="w", pady=(0, 4))

        ttk.Label(
            outer,
            text="마우스로 얼굴 영역을 드래그해서 지정하세요. 다음 이미지는 현재 영역을 저장한 뒤 넘어갑니다.",
            style="Subtle.TLabel",
        ).pack(anchor="w", pady=(0, 8))

        self.canvas = tk.Canvas(
            outer,
            width=self.display_image.width,
            height=self.display_image.height,
            cursor="crosshair",
            highlightthickness=1,
            highlightbackground="#9aa4b2",
        )
        self.canvas.pack(fill="both", expand=True)
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        if existing_box is not None:
            self._draw_existing_box(existing_box)

        buttons = ttk.Frame(outer)
        buttons.pack(fill="x", pady=(10, 0))
        ttk.Button(buttons, text="자동 검출 사용", command=self._clear).pack(side="left")
        ttk.Button(buttons, text="취소", command=self.window.destroy).pack(side="right")
        if allow_next:
            ttk.Button(buttons, text="다음 이미지", command=lambda: self._save("next")).pack(
                side="right",
                padx=(0, 8),
            )
        ttk.Button(buttons, text="저장", command=lambda: self._save("save")).pack(
            side="right",
            padx=(0, 8),
        )

        self.window.bind("<Escape>", lambda _event: self.window.destroy())
        self.window.bind("<Return>", lambda _event: self._save("save"))
        self.window.bind("<Delete>", lambda _event: self._clear())
        self.window.focus_set()

    def _clamp_point(self, x: int, y: int) -> tuple[int, int]:
        return (
            int(clamp(x, 0, self.display_image.width)),
            int(clamp(y, 0, self.display_image.height)),
        )

    def _set_display_box(self, box: FaceBox) -> None:
        normalized = normalize_box(box, self.display_image.width, self.display_image.height)
        if normalized is None:
            return
        self.current_display_box = normalized
        if self.rect_id is not None:
            self.canvas.delete(self.rect_id)
        self.rect_id = self.canvas.create_rectangle(
            *normalized,
            outline="#ff3158",
            width=3,
        )

    def _draw_existing_box(self, box: FaceBox) -> None:
        normalized = normalize_box(box, self.image.width, self.image.height)
        if normalized is None:
            return
        left, top, right, bottom = normalized
        self._set_display_box(
            (
                int(round(left / self.scale_x)),
                int(round(top / self.scale_y)),
                int(round(right / self.scale_x)),
                int(round(bottom / self.scale_y)),
            )
        )

    def _on_press(self, event) -> None:
        self.start = self._clamp_point(event.x, event.y)
        x, y = self.start
        self._set_display_box((x, y, x + 1, y + 1))

    def _on_drag(self, event) -> None:
        if self.start is None:
            return
        x1, y1 = self.start
        x2, y2 = self._clamp_point(event.x, event.y)
        self._set_display_box((x1, y1, x2, y2))

    def _on_release(self, event) -> None:
        self._on_drag(event)
        self.start = None

    def _save(self, action: str) -> None:
        if self.current_display_box is None:
            messagebox.showwarning("영역 필요", "얼굴 영역을 먼저 드래그해서 지정하세요.", parent=self.window)
            return

        left, top, right, bottom = self.current_display_box
        original_box = (
            int(round(left * self.scale_x)),
            int(round(top * self.scale_y)),
            int(round(right * self.scale_x)),
            int(round(bottom * self.scale_y)),
        )
        normalized = normalize_box(original_box, self.image.width, self.image.height)
        if normalized is None:
            messagebox.showwarning("영역이 너무 작음", "조금 더 큰 얼굴 영역을 지정하세요.", parent=self.window)
            return

        self.result = normalized
        self.action = action
        self.window.destroy()

    def _clear(self) -> None:
        self.clear_requested = True
        self.action = "clear"
        self.window.destroy()


class SimilarityApp:
    def __init__(self) -> None:
        if TkinterDnD is None:
            raise RuntimeError(
                "tkinterdnd2를 불러오지 못했습니다. `pip install -r requirements.txt` 후 다시 실행하세요.\n"
                f"원인: {TKDND_IMPORT_ERROR}"
            )

        self.root = TkinterDnD.Tk()
        self.root.title("Anime Character Similarity - OpenCLIP")
        self.root.geometry("1120x760")
        self.root.minsize(960, 620)

        self.reference_path: Optional[Path] = None
        self.candidate_paths: list[Path] = []
        self.manual_face_boxes: dict[str, FaceBox] = {}
        self.thumbnail_cache: dict[str, ImageTk.PhotoImage] = {}
        self.output_queue: "queue.Queue[tuple[str, object]]" = queue.Queue()
        self.worker: Optional[SimilarityWorker] = None
        self.sort_column: Optional[str] = None
        self.sort_reverse = False
        self.tree_headings = {
            "#0": "Thumbnail / File",
            "score": "Score",
            "cosine": "Cosine",
            "face": "Face",
            "full": "Full",
            "roi": "Face ROI",
            "path": "Path",
        }
        self.numeric_tree_columns = {"score", "cosine", "face", "full"}

        self.openclip_options = build_openclip_options()
        self.model_names = tuple(self.openclip_options.keys())
        initial_model = DEFAULT_MODEL if DEFAULT_MODEL in self.openclip_options else self.model_names[0]
        initial_pretrained_options = self.openclip_options[initial_model]
        initial_pretrained = (
            DEFAULT_PRETRAINED
            if DEFAULT_PRETRAINED in initial_pretrained_options
            else initial_pretrained_options[0]
        )

        self.model_var = tk.StringVar(value=initial_model)
        self.pretrained_var = tk.StringVar(value=initial_pretrained)
        self.model_hint_var = tk.StringVar(
            value=self._model_hint(initial_model, initial_pretrained)
        )
        self.device_options = ("auto", "cpu", "cuda") if torch.cuda.is_available() else ("auto", "cpu")
        self.device_var = tk.StringVar(value="auto")
        self.device_note_var = tk.StringVar(value=self._device_note())
        self.face_weight_var = tk.DoubleVar(value=DEFAULT_FACE_WEIGHT)
        self.face_weight_label_var = tk.StringVar(value="70%")
        self.status_var = tk.StringVar(value="기준 이미지와 생성 이미지를 드래그 앤 드롭하세요.")
        self.reference_var = tk.StringVar(value="선택 안 됨")
        self.candidate_count_var = tk.StringVar(value="0개")

        self._configure_styles()
        self._build_layout()
        self.face_weight_var.trace_add("write", self._update_face_weight_label)
        self.root.after(100, self._poll_queue)

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI Semibold", 16))
        style.configure("Subtle.TLabel", foreground="#5b6575")
        style.configure("Drop.TFrame", background="#f5f7fb", borderwidth=1, relief="solid")
        style.configure("DropTitle.TLabel", background="#f5f7fb", font=("Segoe UI Semibold", 12))
        style.configure("DropDetail.TLabel", background="#f5f7fb", foreground="#667085")
        style.configure("Accent.TButton", font=("Segoe UI Semibold", 10))
        style.configure("Treeview", rowheight=108, font=("Segoe UI", 10))
        style.configure("Treeview.Heading", font=("Segoe UI Semibold", 10))

    def _device_note(self) -> str:
        if torch.cuda.is_available():
            return f"CUDA 사용 가능: {torch.cuda.get_device_name(0)}"
        if "+cpu" in torch.__version__ or torch.version.cuda is None:
            return "CUDA 없음: CPU 전용 PyTorch"
        return "CUDA 없음: GPU/드라이버 확인 필요"

    def _model_hint(self, model_name: str, pretrained_name: str) -> str:
        return f"{describe_model(model_name)} / {describe_pretrained(pretrained_name)}"

    def _on_model_selected(self, _event=None) -> None:
        model_name = self.model_var.get()
        pretrained_options = self.openclip_options.get(model_name, [DEFAULT_PRETRAINED])
        self.pretrained_combo.configure(values=pretrained_options)
        if self.pretrained_var.get() not in pretrained_options:
            preferred = (
                DEFAULT_PRETRAINED
                if model_name == DEFAULT_MODEL and DEFAULT_PRETRAINED in pretrained_options
                else pretrained_options[0]
            )
            self.pretrained_var.set(preferred)
        self._on_pretrained_selected()

    def _on_pretrained_selected(self, _event=None) -> None:
        self.model_hint_var.set(self._model_hint(self.model_var.get(), self.pretrained_var.get()))

    def _configure_tree_headings(self) -> None:
        for column, label in self.tree_headings.items():
            self.tree.heading(
                column,
                text=self._heading_text(column),
                command=lambda selected_column=column: self._sort_tree_by(selected_column),
            )

    def _heading_text(self, column: str) -> str:
        label = self.tree_headings[column]
        if column != self.sort_column:
            return label
        direction = "desc" if self.sort_reverse else "asc"
        return f"{label} {direction}"

    def _tree_sort_value(self, item_id: str, column: str):
        if column == "#0":
            return self.tree.item(item_id, "text").casefold()

        value_indexes = {
            "score": 0,
            "cosine": 1,
            "face": 2,
            "full": 3,
            "roi": 4,
            "path": 5,
        }
        values = self.tree.item(item_id, "values")
        raw_value = str(values[value_indexes[column]]) if len(values) > value_indexes[column] else ""

        if column in self.numeric_tree_columns:
            try:
                return float(raw_value)
            except ValueError:
                return float("-inf")
        return raw_value.casefold()

    def _sort_tree_by(self, column: str) -> None:
        if self.sort_column == column:
            self.sort_reverse = not self.sort_reverse
        else:
            self.sort_column = column
            self.sort_reverse = column in self.numeric_tree_columns

        sorted_items = sorted(
            self.tree.get_children(""),
            key=lambda item_id: self._tree_sort_value(item_id, column),
            reverse=self.sort_reverse,
        )
        for index, item_id in enumerate(sorted_items):
            self.tree.move(item_id, "", index)

        self._configure_tree_headings()

    def _build_layout(self) -> None:
        outer = ttk.Frame(self.root, padding=16)
        outer.pack(fill="both", expand=True)

        header = ttk.Frame(outer)
        header.pack(fill="x", pady=(0, 12))
        ttk.Label(header, text="Anime Character Similarity", style="Title.TLabel").pack(
            side="left"
        )
        ttk.Label(
            header,
            text="OpenCLIP cosine similarity, face-priority scoring",
            style="Subtle.TLabel",
        ).pack(side="left", padx=(12, 0))

        settings = ttk.Frame(outer)
        settings.pack(fill="x", pady=(0, 12))
        ttk.Label(settings, text="Model").pack(side="left")
        self.model_combo = ttk.Combobox(
            settings,
            textvariable=self.model_var,
            values=self.model_names,
            width=24,
            state="readonly",
        )
        self.model_combo.pack(side="left", padx=(6, 12))
        self.model_combo.bind("<<ComboboxSelected>>", self._on_model_selected)
        ttk.Label(settings, text="Pretrained").pack(side="left")
        self.pretrained_combo = ttk.Combobox(
            settings,
            textvariable=self.pretrained_var,
            values=self.openclip_options[self.model_var.get()],
            width=28,
            state="readonly",
        )
        self.pretrained_combo.pack(side="left", padx=(6, 12))
        self.pretrained_combo.bind("<<ComboboxSelected>>", self._on_pretrained_selected)
        ttk.Label(settings, text="Device").pack(side="left")
        ttk.Combobox(
            settings,
            textvariable=self.device_var,
            values=self.device_options,
            width=8,
            state="readonly",
        ).pack(side="left", padx=(6, 6))
        ttk.Label(settings, textvariable=self.device_note_var, style="Subtle.TLabel").pack(
            side="left", padx=(0, 12)
        )
        ttk.Label(settings, text="Face weight").pack(side="left")
        ttk.Scale(
            settings,
            from_=0.0,
            to=1.0,
            variable=self.face_weight_var,
            orient="horizontal",
            length=130,
        ).pack(side="left", padx=(6, 4))
        ttk.Label(settings, textvariable=self.face_weight_label_var, width=4).pack(side="left")

        ttk.Label(
            outer,
            textvariable=self.model_hint_var,
            style="Subtle.TLabel",
            wraplength=980,
        ).pack(anchor="w", pady=(0, 12))

        input_grid = ttk.Frame(outer)
        input_grid.pack(fill="x", pady=(0, 12))
        input_grid.columnconfigure(0, weight=1)
        input_grid.columnconfigure(1, weight=1)

        self.reference_panel = DropPanel(
            input_grid,
            "기준 캐릭터 이미지",
            "여기에 1장을 드롭하거나 버튼으로 선택",
        )
        self.reference_panel.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.reference_panel.bind_drop(self._on_reference_drop)

        self.candidate_panel = DropPanel(
            input_grid,
            "생성 이미지들",
            "여러 파일 또는 폴더를 드롭",
        )
        self.candidate_panel.grid(row=0, column=1, sticky="ew", padx=(8, 0))
        self.candidate_panel.bind_drop(self._on_candidates_drop)

        info = ttk.Frame(outer)
        info.pack(fill="x", pady=(0, 12))
        ttk.Label(info, text="Reference:", style="Subtle.TLabel").pack(side="left")
        ttk.Label(info, textvariable=self.reference_var).pack(side="left", padx=(4, 18))
        ttk.Label(info, text="Candidates:", style="Subtle.TLabel").pack(side="left")
        ttk.Label(info, textvariable=self.candidate_count_var).pack(side="left", padx=(4, 0))

        actions = ttk.Frame(outer)
        actions.pack(fill="x", pady=(0, 12))
        ttk.Button(actions, text="기준 이미지 선택", command=self._select_reference).pack(
            side="left"
        )
        ttk.Button(actions, text="기준 얼굴 지정", command=self._select_reference_face).pack(
            side="left", padx=(8, 0)
        )
        ttk.Button(actions, text="생성 이미지 추가", command=self._add_candidates).pack(
            side="left", padx=(8, 0)
        )
        ttk.Button(actions, text="비교 얼굴 지정", command=self._select_candidate_face).pack(
            side="left", padx=(8, 0)
        )
        ttk.Button(actions, text="목록 비우기", command=self._clear_candidates).pack(
            side="left", padx=(8, 0)
        )
        self.run_button = ttk.Button(
            actions,
            text="유사도 계산",
            style="Accent.TButton",
            command=self._run_similarity,
        )
        self.run_button.pack(side="right")

        self.progress = ttk.Progressbar(outer, mode="determinate", maximum=100)
        self.progress.pack(fill="x", pady=(0, 8))
        ttk.Label(outer, textvariable=self.status_var, style="Subtle.TLabel").pack(
            anchor="w", pady=(0, 8)
        )

        columns = ("score", "cosine", "face", "full", "roi", "path")
        self.tree = ttk.Treeview(outer, columns=columns, show="tree headings", selectmode="browse")
        self._configure_tree_headings()
        self.tree.column("#0", width=270, anchor="w")
        self.tree.column("score", width=90, anchor="center")
        self.tree.column("cosine", width=90, anchor="center")
        self.tree.column("face", width=90, anchor="center")
        self.tree.column("full", width=90, anchor="center")
        self.tree.column("roi", width=90, anchor="center")
        self.tree.column("path", width=350, anchor="w")
        self.tree.pack(fill="both", expand=True, side="left")
        self.tree.bind("<Double-1>", self._open_selected_file)

        scrollbar = ttk.Scrollbar(outer, orient="vertical", command=self.tree.yview)
        scrollbar.pack(fill="y", side="right")
        self.tree.configure(yscrollcommand=scrollbar.set)

    def _select_reference(self) -> None:
        filename = filedialog.askopenfilename(
            title="기준 캐릭터 이미지 선택",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.webp *.bmp *.gif *.tif *.tiff")],
        )
        if filename:
            self._set_reference(Path(filename))

    def _add_candidates(self) -> None:
        filenames = filedialog.askopenfilenames(
            title="생성 이미지 선택",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.webp *.bmp *.gif *.tif *.tiff")],
        )
        self._add_candidate_paths([Path(filename) for filename in filenames])

    def _on_reference_drop(self, event) -> None:
        paths = [Path(part) for part in self.root.tk.splitlist(event.data)]
        files = iter_image_files(paths)
        if files:
            self._set_reference(files[0])

    def _on_candidates_drop(self, event) -> None:
        paths = [Path(part) for part in self.root.tk.splitlist(event.data)]
        self._add_candidate_paths(iter_image_files(paths))

    def _path_key(self, path: Path) -> str:
        return str(path.resolve())

    def _face_source(self, path: Path) -> str:
        return "수동" if self._path_key(path) in self.manual_face_boxes else "자동"

    def _refresh_reference_label(self) -> None:
        if self.reference_path is None:
            self.reference_var.set("선택 안 됨")
            return
        marker = " (수동 얼굴)" if self._face_source(self.reference_path) == "수동" else ""
        self.reference_var.set(f"{self.reference_path.name}{marker}")

    def _refresh_candidate_count(self) -> None:
        manual_count = sum(
            1 for path in self.candidate_paths if self._path_key(path) in self.manual_face_boxes
        )
        suffix = f" / 수동 얼굴 {manual_count}개" if manual_count else ""
        self.candidate_count_var.set(f"{len(self.candidate_paths)}개{suffix}")

    def _set_reference(self, path: Path) -> None:
        if not is_image_file(path):
            messagebox.showwarning("이미지 파일 아님", "지원되는 이미지 파일을 선택하세요.")
            return
        self.reference_path = path
        self._refresh_reference_label()
        self.status_var.set(f"기준 이미지 설정: {path}")

    def _update_face_weight_label(self, *_args) -> None:
        self.face_weight_label_var.set(f"{int(round(self.face_weight_var.get() * 100))}%")

    def _select_reference_face(self) -> None:
        if self.reference_path is None:
            messagebox.showwarning("기준 이미지 필요", "기준 이미지를 먼저 선택하세요.")
            return
        self._edit_face_box(self.reference_path)

    def _select_candidate_face(self) -> None:
        if not self.candidate_paths:
            messagebox.showwarning("생성 이미지 필요", "비교할 생성 이미지를 먼저 추가하세요.")
            return

        candidate_path = self._selected_candidate_path() or self.candidate_paths[0]
        if len(self.candidate_paths) == 1:
            self._edit_face_box(candidate_path)
        else:
            self._edit_candidate_face_sequence(candidate_path)

    def _selected_candidate_path(self) -> Optional[Path]:
        selected = self.tree.selection()
        if not selected:
            return None
        try:
            selected_path = Path(selected[0]).resolve()
        except OSError:
            return None

        for path in self.candidate_paths:
            if path.resolve() == selected_path:
                return path
        return None

    def _ask_candidate_path(self) -> Optional[Path]:
        if not self.candidate_paths:
            messagebox.showwarning("생성 이미지 필요", "비교할 생성 이미지를 먼저 추가하세요.")
            return None
        if len(self.candidate_paths) == 1:
            return self.candidate_paths[0]

        dialog = tk.Toplevel(self.root)
        dialog.title("얼굴 영역을 지정할 비교 이미지 선택")
        dialog.geometry("760x420")
        dialog.transient(self.root)
        dialog.grab_set()

        selected_path: list[Path] = []
        outer = ttk.Frame(dialog, padding=12)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="얼굴 영역을 지정할 이미지를 선택하세요.", style="Subtle.TLabel").pack(
            anchor="w", pady=(0, 8)
        )

        listbox = tk.Listbox(outer, height=14)
        listbox.pack(fill="both", expand=True, side="left")
        scrollbar = ttk.Scrollbar(outer, orient="vertical", command=listbox.yview)
        scrollbar.pack(fill="y", side="right")
        listbox.configure(yscrollcommand=scrollbar.set)
        for index, path in enumerate(self.candidate_paths, start=1):
            listbox.insert("end", f"{index}. {path.name}    {path}")
        listbox.selection_set(0)

        def choose() -> None:
            selection = listbox.curselection()
            if not selection:
                messagebox.showwarning("선택 필요", "이미지를 하나 선택하세요.", parent=dialog)
                return
            selected_path.append(self.candidate_paths[selection[0]])
            dialog.destroy()

        buttons = ttk.Frame(dialog, padding=(12, 0, 12, 12))
        buttons.pack(fill="x")
        ttk.Button(buttons, text="취소", command=dialog.destroy).pack(side="right")
        ttk.Button(buttons, text="선택", command=choose).pack(side="right", padx=(0, 8))
        listbox.bind("<Double-Button-1>", lambda _event: choose())
        dialog.bind("<Return>", lambda _event: choose())
        dialog.bind("<Escape>", lambda _event: dialog.destroy())
        listbox.focus_set()
        self.root.wait_window(dialog)

        return selected_path[0] if selected_path else None

    def _apply_face_dialog_result(self, path: Path, dialog: FaceBoxDialog) -> bool:
        key = self._path_key(path)
        if dialog.clear_requested:
            self.manual_face_boxes.pop(key, None)
            self.status_var.set(f"자동 얼굴 검출 사용: {path.name} / 유사도 계산을 다시 누르세요.")
        elif dialog.result is not None:
            self.manual_face_boxes[key] = dialog.result
            left, top, right, bottom = dialog.result
            self.status_var.set(
                f"수동 얼굴 영역 저장: {path.name} ({left}, {top})-({right}, {bottom}) / 유사도 계산을 다시 누르세요."
            )
        else:
            return False

        self._refresh_reference_label()
        self._refresh_candidate_count()
        self._update_tree_face_source(path)
        return True

    def _edit_face_box(self, path: Path) -> bool:
        key = self._path_key(path)
        dialog = FaceBoxDialog(self.root, path, self.manual_face_boxes.get(key))
        self.root.wait_window(dialog.window)
        return self._apply_face_dialog_result(path, dialog)

    def _edit_candidate_face_sequence(self, start_path: Path) -> None:
        try:
            start_index = next(
                index
                for index, path in enumerate(self.candidate_paths)
                if path.resolve() == start_path.resolve()
            )
        except StopIteration:
            start_index = 0

        edited_count = 0
        total = len(self.candidate_paths)
        index = start_index
        while index < total:
            path = self.candidate_paths[index]
            key = self._path_key(path)
            allow_next = index < total - 1
            dialog = FaceBoxDialog(
                self.root,
                path,
                self.manual_face_boxes.get(key),
                allow_next=allow_next,
                position_text=f"{index + 1}/{total}",
            )
            self.root.wait_window(dialog.window)

            changed = self._apply_face_dialog_result(path, dialog)
            if changed:
                edited_count += 1

            if dialog.action == "next" and allow_next:
                index += 1
                continue
            break

        if edited_count:
            self.status_var.set(
                f"수동 얼굴 영역 {edited_count}개 반영됨 / 유사도 계산을 다시 누르세요."
            )

    def _update_tree_face_source(self, path: Path) -> None:
        item_id = str(path)
        if not self.tree.exists(item_id):
            return
        values = list(self.tree.item(item_id, "values"))
        if len(values) >= 6:
            values[4] = self._face_source(path)
            self.tree.item(item_id, values=values)

    def _add_candidate_paths(self, paths: Iterable[Path]) -> None:
        existing = {path.resolve() for path in self.candidate_paths}
        added = 0
        for path in paths:
            if not is_image_file(path):
                continue
            resolved = path.resolve()
            if resolved in existing:
                continue
            self.candidate_paths.append(path)
            existing.add(resolved)
            added += 1
        self._refresh_candidate_count()
        if added:
            self.status_var.set(f"생성 이미지 {added}개 추가됨")
            self._render_candidate_rows()

    def _clear_candidates(self) -> None:
        for path in self.candidate_paths:
            self.manual_face_boxes.pop(self._path_key(path), None)
        self.candidate_paths.clear()
        self._refresh_candidate_count()
        self._clear_results()
        self.progress["value"] = 0
        self.status_var.set("생성 이미지 목록을 비웠습니다.")

    def _clear_results(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.thumbnail_cache.clear()

    def _render_candidate_rows(self) -> None:
        self.sort_column = None
        self.sort_reverse = False
        self._clear_results()
        self._configure_tree_headings()
        for index, path in enumerate(self.candidate_paths, start=1):
            image = self._make_thumbnail(path)
            key = str(path)
            self.thumbnail_cache[key] = image
            self.tree.insert(
                "",
                "end",
                iid=key,
                text=f"{index}. {path.name}",
                image=image,
                values=(
                    "대기",
                    "-",
                    "-",
                    "-",
                    self._face_source(path),
                    str(path),
                ),
            )

    def _run_similarity(self) -> None:
        if self.worker and self.worker.is_alive():
            messagebox.showinfo("진행 중", "이미 계산이 진행 중입니다.")
            return
        if self.device_var.get() == "cuda" and not torch.cuda.is_available():
            messagebox.showwarning(
                "CUDA 사용 불가",
                "현재 환경에서는 CUDA를 사용할 수 없습니다.\n"
                f"torch: {torch.__version__}\n"
                f"torch CUDA build: {torch.version.cuda or '없음'}\n\n"
                "Device를 auto 또는 cpu로 두고 실행하세요.",
            )
            self.device_var.set("auto")
            return
        if self.reference_path is None:
            messagebox.showwarning("기준 이미지 필요", "기준 캐릭터 이미지를 먼저 선택하세요.")
            return
        if not self.candidate_paths:
            messagebox.showwarning("생성 이미지 필요", "비교할 생성 이미지를 추가하세요.")
            return

        self._clear_results()
        self.progress["value"] = 0
        self.run_button.configure(state="disabled")
        self.status_var.set("작업 시작...")
        self.worker = SimilarityWorker(
            self.output_queue,
            self.reference_path,
            list(self.candidate_paths),
            self.model_var.get().strip() or DEFAULT_MODEL,
            self.pretrained_var.get().strip() or DEFAULT_PRETRAINED,
            self.device_var.get(),
            clamp(float(self.face_weight_var.get()), 0.0, 1.0),
            dict(self.manual_face_boxes),
        )
        self.worker.start()

    def _poll_queue(self) -> None:
        try:
            while True:
                event, payload = self.output_queue.get_nowait()
                if event == "status":
                    self.status_var.set(str(payload))
                elif event == "progress":
                    self.progress["value"] = float(payload) * 100.0
                elif event == "result":
                    self._insert_result(payload)  # type: ignore[arg-type]
                elif event == "done":
                    self._render_sorted_results(payload)  # type: ignore[arg-type]
                    self.run_button.configure(state="normal")
                    self.progress["value"] = 100
                    self.status_var.set("완료: 유사도 높은 순으로 정렬했습니다.")
                elif event == "error":
                    self.run_button.configure(state="normal")
                    self.status_var.set("오류 발생")
                    messagebox.showerror("오류", str(payload))
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _make_thumbnail(self, path: Path) -> ImageTk.PhotoImage:
        image = load_rgb_image(path)
        image.thumbnail(THUMBNAIL_SIZE, Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", THUMBNAIL_SIZE, "#f1f4f8")
        x = (THUMBNAIL_SIZE[0] - image.width) // 2
        y = (THUMBNAIL_SIZE[1] - image.height) // 2
        canvas.paste(image, (x, y))
        return ImageTk.PhotoImage(canvas)

    def _insert_result(self, result: ScoreResult) -> None:
        image = self._make_thumbnail(result.path)
        key = str(result.path)
        self.thumbnail_cache[key] = image
        self.tree.insert(
            "",
            "end",
            iid=key,
            text=result.path.name,
            image=image,
            values=(
                f"{result.score:.2f}",
                f"{result.cosine:.4f}",
                f"{result.face_cosine:.4f}",
                f"{result.full_cosine:.4f}",
                self._face_source(result.path),
                str(result.path),
            ),
        )

    def _render_sorted_results(self, results: list[ScoreResult]) -> None:
        self.sort_column = "score"
        self.sort_reverse = True
        self._clear_results()
        self._configure_tree_headings()
        for rank, result in enumerate(results, start=1):
            image = self._make_thumbnail(result.path)
            key = str(result.path)
            self.thumbnail_cache[key] = image
            self.tree.insert(
                "",
                "end",
                iid=key,
                text=f"{rank}. {result.path.name}",
                image=image,
                values=(
                    f"{result.score:.2f}",
                    f"{result.cosine:.4f}",
                    f"{result.face_cosine:.4f}",
                    f"{result.full_cosine:.4f}",
                    self._face_source(result.path),
                    str(result.path),
                ),
            )

    def _open_selected_file(self, _event) -> None:
        selected = self.tree.selection()
        if not selected:
            return
        path = Path(selected[0])
        if path.exists():
            os.startfile(path)  # type: ignore[attr-defined]

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    app = SimilarityApp()
    app.run()


if __name__ == "__main__":
    main()
