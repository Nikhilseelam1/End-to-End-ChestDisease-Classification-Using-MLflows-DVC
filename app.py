
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from io import BytesIO

from cnnClassifier.pipeline.prediction import PredictionPipeline


classifier = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global classifier

    # Load the model once when the API starts
    classifier = PredictionPipeline()
    yield

    classifier = None


app = FastAPI(
    title="Chest Disease Classification API",
    description="Chest CT image classification using a CNN model",
    version="1.0.0",
    lifespan=lifespan
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "Chest Disease Classification API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": classifier is not None
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if classifier is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )

    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG and PNG images are supported"
        )

    try:
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty"
            )

        pil_image = Image.open(BytesIO(image_bytes)).convert("RGB")

        result = classifier.predict(pil_image)

        return {
            "filename": file.filename,
            "prediction": result[0]["image"]
        }

    except UnidentifiedImageError:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file"
        )

    finally:
        await file.close()
