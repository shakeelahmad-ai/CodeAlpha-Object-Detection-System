import os
import io
from PIL import Image


def create_directories():

    folders = [

        "outputs",

        "outputs/images",

        "outputs/videos",

        "temp"

    ]

    for folder in folders:

        os.makedirs(folder, exist_ok=True)


def image_to_bytes(image):

    if not isinstance(image, Image.Image):

        image = Image.fromarray(image)

    buffer = io.BytesIO()

    image.save(buffer, format="PNG")

    return buffer.getvalue()


def save_image(image, filename):

    if not isinstance(image, Image.Image):

        image = Image.fromarray(image)

    path = os.path.join(
        "outputs/images",
        filename
    )

    image.save(path)

    return path


def save_uploaded_video(uploaded_file):

    path = os.path.join(
        "temp",
        uploaded_file.name
    )

    with open(path, "wb") as f:

        f.write(uploaded_file.read())

    return path