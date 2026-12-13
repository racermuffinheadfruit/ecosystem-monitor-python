"""Предобученная MobileNet V2 из ONNX Model Zoo, инференс на CPU."""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
MODEL_REVISION = "c5cae0f1942c8d7727372c7b1f6b485aa39e4421"
MODEL_URL = f"https://media.githubusercontent.com/media/onnx/models/{MODEL_REVISION}/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx"
MODEL_SHA256 = "c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5"
MODEL_INFO = {
    "name": "MobileNet V2",
    "format": "ONNX",
    "opset": 12,
    "dataset": "ImageNet-1K",
    "revision": MODEL_REVISION,
    "sha256": MODEL_SHA256,
}
Image.MAX_IMAGE_PIXELS = 40_000_000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(cache_dir: Path | None = None) -> Path:
    """Проверяю SHA-256; незавершённое скачивание не становится файлом весов."""
    cache_dir = cache_dir or Path(
        os.environ.get("ECOSYSTEM_MODEL_CACHE", ROOT / ".cache")
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / "mobilenetv2-12.onnx"
    if target.exists() and sha256_file(target) == MODEL_SHA256:
        return target
    partial = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=cache_dir, suffix=".part", delete=False
        ) as output:
            partial = Path(output.name)
            with urlopen(MODEL_URL, timeout=60) as response:
                total = 0
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    total += len(chunk)
                    if total > 20 * 1024 * 1024:
                        raise ValueError("Файл модели превышает ожидаемый размер.")
                    output.write(chunk)
        if sha256_file(partial) != MODEL_SHA256:
            raise ValueError("Контрольная сумма весов не совпала. Повторите загрузку.")
        partial.replace(target)
    except OSError as error:
        raise RuntimeError(
            "Не удалось загрузить модель. Проверьте интернет и доступ к папке .cache."
        ) from error
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)
    return target


@lru_cache(maxsize=1)
def load_classifier() -> tuple[ort.InferenceSession, list[str]]:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(ensure_model()), sess_options=options, providers=["CPUExecutionProvider"]
    )
    lines = (
        (ROOT / "data" / "imagenet-synset.txt").read_text(encoding="utf-8").splitlines()
    )
    labels = [line.split(" ", 1)[1] for line in lines if line.strip()]
    if len(labels) != 1000:
        raise ValueError("Словарь ImageNet должен содержать 1000 классов.")
    return session, labels


def open_image(content: bytes) -> Image.Image:
    if len(content) > 10 * 1024 * 1024:
        raise ValueError("Фотография должна быть не больше 10 МБ.")
    try:
        with Image.open(io.BytesIO(content)) as original:
            if original.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Поддерживаются только JPG, PNG и WebP.")
            if original.width * original.height > 40_000_000:
                raise ValueError("Фотография должна быть не больше 40 мегапикселей.")
            return ImageOps.exif_transpose(original).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError(
            "Не удалось прочитать изображение. Проверьте формат и размер."
        ) from error


def preprocess(image: Image.Image) -> np.ndarray:
    """RGB, короткая сторона 256, центральный квадрат 224, нормализация ImageNet."""
    # fit совмещает масштабирование и центральный кроп, не создавая огромный
    # промежуточный кадр для очень вытянутых изображений.
    image = ImageOps.fit(
        image.convert("RGB"), (256, 256), method=Image.Resampling.BILINEAR
    )
    image = image.crop((16, 16, 240, 240))
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    return np.ascontiguousarray(array.transpose(2, 0, 1)[None, ...])


def classify_image(image: Image.Image) -> dict:
    session, labels = load_classifier()
    logits = session.run(None, {session.get_inputs()[0].name: preprocess(image)})[
        0
    ].reshape(-1)
    if logits.size != 1000 or not np.isfinite(logits).all():
        raise ValueError("Модель вернула некорректный результат.")
    # Вычитаю максимум перед exp, чтобы softmax не переполнялся.
    exponents = np.exp(logits - np.max(logits))
    probabilities = exponents / exponents.sum()
    predictions = [
        {"label": labels[int(index)], "probability": float(probabilities[index])}
        for index in np.argsort(probabilities)[-3:][::-1]
    ]
    return {
        "predictions": predictions,
        "needs_review": predictions[0]["probability"] < 0.6,
        "model": MODEL_INFO,
    }
