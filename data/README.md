# Данные

`demo-sensors.csv` — синтетический набор из 90 измерений для трёх участков за 30 дней сентября 2026 года. Он создан для проверки интерфейса и алгоритмов, не является результатом экологического исследования. Генератор находится в `scripts/generate_demo.py`.

`imagenet-synset.txt` — словарь 1000 классов ImageNet из [ONNX Model Zoo](https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/classification/synset.txt). Первая часть каждой строки — идентификатор WordNet, оставшаяся — название класса. Источник зафиксирован той же версией репозитория, что и веса MobileNet V2.

Модель и материалы ONNX Model Zoo распространяются по [Apache License 2.0](https://github.com/onnx/models/blob/main/LICENSE). Веса не включены в Git: они скачиваются с проверкой SHA-256 при первом анализе фотографии.
