# test_dalle.py
from openai import OpenAI
from dotenv import load_dotenv
import os
import base64
from PIL import Image
from io import BytesIO

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

prompt = "A small white dog playing in a field with a couple"

response = client.images.generate(
    model="gpt-image-1",
    prompt=prompt,
    size="1024x1024",
    n=1
)

image_data = base64.b64decode(response.data[0].b64_json)
image = Image.open(BytesIO(image_data))
image.save("output.png")

print("저장 완료: output.png")