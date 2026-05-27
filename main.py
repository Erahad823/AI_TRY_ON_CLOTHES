from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

import os
import uuid
import base64
import tempfile

from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image

# -----------------------------
# Load ENV
# -----------------------------
load_dotenv()

# -----------------------------
# FastAPI
# -----------------------------
app = FastAPI(title="Virtual Try-On API")

# -----------------------------
# CORS
# -----------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Static Folder
# -----------------------------
GENERATED_FOLDER = "generated"

os.makedirs(GENERATED_FOLDER, exist_ok=True)

app.mount(
    "/generated",
    StaticFiles(directory=GENERATED_FOLDER),
    name="generated"
)

# -----------------------------
# OpenAI
# -----------------------------
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

# -----------------------------
# Helper Function
# -----------------------------
def resize_portrait(image_path):
    """
    Resize image to portrait format
    to avoid body cropping
    """

    img = Image.open(image_path)

    # Convert to RGB if PNG has alpha
    if img.mode != "RGB":
        img = img.convert("RGB")

    # Resize to portrait
    img = img.resize((1024, 1536))

    img.save(image_path)

# -----------------------------
# API
# -----------------------------
@app.post("/tryon")
async def virtual_tryon(
    model_image: UploadFile = File(...),
    cloth_image: UploadFile = File(...)
):
    try:

        print("✅ Received images")

        # -----------------------------
        # Save Temp Files
        # -----------------------------
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as model_tmp:
            model_tmp.write(await model_image.read())
            model_path = model_tmp.name

        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as cloth_tmp:
            cloth_tmp.write(await cloth_image.read())
            cloth_path = cloth_tmp.name

        # -----------------------------
        # Resize Images
        # -----------------------------
        print("🖼 Resizing images...")

        resize_portrait(model_path)
        resize_portrait(cloth_path)

        # -----------------------------
        # Prompt
        # -----------------------------
        prompt = """
        Replace ONLY the clothing worn by the person in the first image
        with the clothing item from the second image.

        IMPORTANT:
        - Keep the SAME person
        - Keep the SAME pose
        - Keep the SAME body proportions
        - Keep the SAME camera angle
        - Keep the SAME image framing
        - Do NOT crop the person
        - Preserve full body visibility
        - Preserve face exactly
        - Preserve hands and legs
        - Preserve background exactly

        The output should look like a realistic fashion photoshoot.

        The clothing must:
        - fit naturally
        - preserve fabric texture
        - preserve exact colors and design
        - include realistic folds and shadows

        Generate a full-size photorealistic image.
        """

        print("🔄 Calling OpenAI GPT-Image Edit...")

        # -----------------------------
        # OpenAI Image Edit
        # -----------------------------
        response = client.images.edit(
            model="gpt-image-1",
            image=[
                open(model_path, "rb"),
                open(cloth_path, "rb")
            ],
            prompt=prompt,
            size="1024x1536"
        )

        print("✅ OpenAI Response Received")

        # -----------------------------
        # Decode Base64 Image
        # -----------------------------
        image_base64 = response.data[0].b64_json

        image_bytes = base64.b64decode(image_base64)

        # -----------------------------
        # Save Generated Image
        # -----------------------------
        filename = f"{uuid.uuid4()}.png"

        output_path = os.path.join(
            GENERATED_FOLDER,
            filename
        )

        with open(output_path, "wb") as f:
            f.write(image_bytes)

        # -----------------------------
        # Public Image URL
        # -----------------------------
        image_url = f"http://127.0.0.1:8000/generated/{filename}"

        print("✅ Try-on generated successfully!")
        print("📁 Saved:", output_path)

        # -----------------------------
        # Cleanup Temp Files
        # -----------------------------
        try:
            os.remove(model_path)
            os.remove(cloth_path)
        except:
            pass

        # -----------------------------
        # Response
        # -----------------------------
        return JSONResponse({
            "status": "success",
            "image_url": image_url
        })

    except Exception as e:

        print("❌ ERROR:", str(e))

        return JSONResponse({
            "status": "error",
            "message": str(e)
        }, status_code=500)

# -----------------------------
# Run Server
# -----------------------------
if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )