"""The shapes every part of the system agrees on. Do not change them."""
import base64
import io

from PIL import Image

MODEL_NAME = "cervix-type"
MODEL_ALIAS = "champion"
CLASSES = ["type_1", "type_2", "type_3"]


def encode_image(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def decode_image(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
