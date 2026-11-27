#!/usr/bin/env python
"""
Download and cache the skin disease classification model locally.
Run this ONCE before starting the server.
"""

import os
from transformers import AutoImageProcessor, AutoModelForImageClassification

# Create models directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "final_model_optimized")

print(f"Creating models directory: {MODELS_DIR}")
os.makedirs(MODELS_DIR, exist_ok=True)

# The model identifier (you can replace with your actual fine-tuned model if you have one)
# Using a pre-trained dermatology classifier from Hugging Face
MODEL_ID = "kksingh17/skin-disease-classifier"  # This is a popular skin disease classifier

print(f"\nDownloading model from: {MODEL_ID}")
print(f"Saving to: {MODEL_PATH}")

try:
    # Download processor and model
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
    
    # Save locally
    processor.save_pretrained(MODEL_PATH)
    model.save_pretrained(MODEL_PATH)
    
    print("\n✅ Model downloaded and saved successfully!")
    print(f"Model location: {MODEL_PATH}")
    print("\nYou can now run: python app.py")
    
except Exception as e:
    print(f"\n❌ Error downloading model: {e}")
    print("\nAlternative: If the model download fails, the app will automatically")
    print("fall back to DEMO MODE (random predictions for testing)")
    print("\nTo use your own fine-tuned model:")
    print(f"  1. Save it to: {MODEL_PATH}")
    print("  2. Make sure it has 'config.json' and model files inside")
