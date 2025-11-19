from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from config import FINE_TUNED_MODEL_SAVE_PATH

# --- Configuration ---
# Adjust these paths to where your fine-tuned sentiment analysis model and tokenizer are saved
#MODEL_PATH = "./onnx_models_quantized" # e.g., where your trainer saved the model
MODEL_PATH = FINE_TUNED_MODEL_SAVE_PATH

# --- Load Model and Tokenizer at Startup ---
# This ensures the model is loaded only once when the API starts, not for every request.
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval() # Set model to evaluation mode
    # Move model to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Model and tokenizer loaded successfully on {device}!")
except Exception as e:
    print(f"Error loading model or tokenizer: {e}")
    print("Please ensure MODEL_PATH and TOKENIZER_PATH are correct and contain saved models/tokenizers.")
    # Exit or raise error if model cannot be loaded, as the API won't function
    exit(1)

# --- FastAPI App Initialization ---
app = FastAPI(
    title="Sentiment Analysis API",
    description="A simple API to predict sentiment (positive/negative) of text using a fine-tuned DistilBERT model.",
    version="1.0.0",
)

# --- Define Request Body Schema ---
# This uses Pydantic for data validation and automatic documentation.
class TextInput(BaseModel):
    text: str

# --- API Endpoint for Sentiment Prediction ---
@app.post("/predict_sentiment")
async def predict_sentiment(text_input: TextInput):
    """
    Predicts the sentiment (positive/negative) of the input text.
    """
    try:
        # 1. Tokenize the input text
        # The tokenizer expects a list of strings for batching, even if it's a single input.
        inputs = tokenizer(text_input.text, return_tensors="pt", truncation=True, padding=True)
        
        # Move inputs to the same device as the model
        inputs = {key: value.to(device) for key, value in inputs.items()}

        # 2. Perform inference
        with torch.no_grad(): # Disable gradient calculation for inference
            outputs = model(**inputs)

        # 3. Get predicted class (logits to probabilities)
        # For sequence classification, outputs.logits will be (batch_size, num_labels)
        # Apply softmax to get probabilities
        probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
        # Get the predicted class ID (0 or 1 for binary classification)
        predicted_class_id = torch.argmax(probabilities, dim=-1).item()
        
        # Map class ID to label (assuming 0=negative, 1=positive for SST-2)
        # Adjust these labels based on your model's actual output mapping
        labels = ["NEGATIVE", "POSITIVE"]
        predicted_label = labels[predicted_class_id]
        
        # Get the confidence score for the predicted label
        confidence = probabilities[0][predicted_class_id].item()

        return {
            "input_text": text_input.text,
            "predicted_sentiment": predicted_label,
            "confidence": confidence
        }
    except Exception as e:
        # Basic error handling for API requests
        return {"error": str(e), "message": "An error occurred during prediction."}

# --- Root Endpoint (Optional) ---
@app.get("/")
async def root():
    return {"message": "Welcome to the Sentiment Analysis API! Use /predict_sentiment for predictions."}