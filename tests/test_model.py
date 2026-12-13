import io

import numpy as np
import pytest
from PIL import Image

from ecosystem import model


def test_preprocess_shape_dtype_and_channel_normalization():
    result = model.preprocess(Image.new("RGB", (640, 480), (255, 0, 0)))
    assert result.shape == (1, 3, 224, 224)
    assert result.dtype == np.float32
    assert np.isclose(result[0, 0, 0, 0], (1 - 0.485) / 0.229)
    assert np.isclose(result[0, 1, 0, 0], (0 - 0.456) / 0.224)


def test_corrupt_image_rejected():
    with pytest.raises(ValueError, match="изображение"):
        model.open_image(b"broken-image")


def test_wrong_checksum_does_not_replace_weights(tmp_path, monkeypatch):
    target = tmp_path / "mobilenetv2-12.onnx"
    target.write_bytes(b"old-incomplete-model")
    monkeypatch.setattr(
        model, "urlopen", lambda *args, **kwargs: io.BytesIO(b"invalid-download")
    )
    with pytest.raises(ValueError, match="Контрольная сумма"):
        model.ensure_model(tmp_path)
    assert target.read_bytes() == b"old-incomplete-model"
    assert not list(tmp_path.glob("*.part"))
