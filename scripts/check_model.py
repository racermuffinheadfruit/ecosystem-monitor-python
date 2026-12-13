"""Проверка настоящего инференса. Запуск: python scripts/check_model.py."""

import argparse
import json
import sys
from pathlib import Path
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ecosystem.model import classify_image, open_image

parser = argparse.ArgumentParser(
    description="Проверить предобученную модель на контрольном изображении"
)
parser.add_argument(
    "--image", type=Path, help="Собственное контрольное изображение вместо скачивания"
)
args = parser.parse_args()
if args.image:
    content = args.image.read_bytes()
else:
    with urlopen(
        "https://raw.githubusercontent.com/tensorflow/tfjs-examples/master/mobilenet/cat.jpg",
        timeout=60,
    ) as response:
        content = response.read(10 * 1024 * 1024 + 1)
result = classify_image(open_image(content))
assert len(result["predictions"]) == 3
assert all(0 <= item["probability"] <= 1 for item in result["predictions"])
if args.image is None:
    assert any(
        "cat" in item["label"].lower() or "tabby" in item["label"].lower()
        for item in result["predictions"]
    ), "На контрольном фото не найден класс кошки"
print(json.dumps(result, ensure_ascii=False, indent=2))
