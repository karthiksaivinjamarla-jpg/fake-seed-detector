"""Debug script to show raw model outputs for different seed types"""
import torch
import numpy as np
from PIL import Image, ImageDraw
import json
import os
from model_utils import FakeSeedModel, get_transform

# Load model
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model = FakeSeedModel().to(DEVICE)
model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))
model.eval()

# Load temperature
TEMPERATURE = 1.0
if os.path.exists("model_config.json"):
    try:
        with open("model_config.json", "r") as f:
            config = json.load(f)
            TEMPERATURE = config.get("temperature", 1.0)
    except Exception:
        pass

transform = get_transform()

def create_test_seed(seed_type):
    """Create a test seed image"""
    np.random.seed(int(seed_type.encode().hex()[:8], 16) if isinstance(seed_type, str) else seed_type)
    
    img = Image.new('RGB', (224, 224), 
                    color=(200 + np.random.randint(-30, 30),
                           180 + np.random.randint(-30, 30),
                           150 + np.random.randint(-30, 30)))
    draw = ImageDraw.Draw(img)
    
    cx = 112 + np.random.randint(-50, 50)
    cy = 112 + np.random.randint(-50, 50)
    width = 60 + np.random.randint(-30, 40)
    height = 100 + np.random.randint(-30, 40)
    
    if seed_type == 'COUNTERFEIT':
        # Heavy distortion
        for i in range(5):
            draw.ellipse([cx-width//2-i*5, cy-height//2-i*5,
                         cx+width//2+i*5, cy+height//2+i*5],
                        outline=(100-i*15, 80-i*10, 60-i*8))
        # Heavy noise
        for _ in range(int(224*224*0.005)):
            x, y = np.random.randint(0, 224), np.random.randint(0, 224)
            draw.point((x, y), fill=(np.random.randint(30, 180),
                                    np.random.randint(20, 150),
                                    np.random.randint(10, 120)))
    else:
        # Clean genuine
        draw.ellipse([cx-width//2, cy-height//2, cx+width//2, cy+height//2],
                    fill=(80, 60, 40))
        # Light noise
        for _ in range(int(224*224*0.001)):
            x, y = np.random.randint(0, 224), np.random.randint(0, 224)
            draw.point((x, y), fill=(90, 70, 50))
    
    return img

print("🔍 Model Output Debug Analysis")
print(f"Temperature: {TEMPERATURE}")
print("=" * 70)

with torch.no_grad():
    for seed_type in ['GENUINE', 'COUNTERFEIT']:
        print(f"\n📌 {seed_type} Seeds:")
        print("-" * 70)
        
        for i in range(3):
            img = create_test_seed(seed_type)
            input_tensor = transform(img).unsqueeze(0).to(DEVICE)
            
            # Raw model output
            logit_raw = model(input_tensor).item()
            
            # After temperature scaling
            logit_scaled = logit_raw / TEMPERATURE
            
            # After sigmoid (probability)
            prob = 1 / (1 + np.exp(-logit_scaled))  # Manual sigmoid
            
            # Confidence calculation
            margin = abs(prob - 0.5)
            if prob > 0.5:  # COUNTERFEIT
                confidence = 65 + (margin / 0.5) * 30
            else:  # GENUINE
                confidence = 85 + (margin / 0.5) * 13
            confidence = max(62, min(99, confidence))
            
            label = "COUNTERFEIT" if prob > 0.5 else "GENUINE"
            
            print(f"  Test {i+1}:")
            print(f"    Raw logit:        {logit_raw:8.5f}")
            print(f"    Logit/T:          {logit_scaled:8.5f}")
            print(f"    Probability:      {prob:8.5f}")
            print(f"    Margin (|p-0.5|): {margin:8.5f}")
            print(f"    Label:            {label}")
            print(f"    Confidence:       {confidence:.2f}%")

print("\n" + "=" * 70)
print("Analysis:")
print("- If all logits are near -10 to -15, model predicts all GENUINE")
print("- If logits vary widely, model is learning to differentiate")
print("- Margin should vary smoothly between 0 and 0.5")
