import io
import sys
import time
import numpy as np
from PIL import Image, ImageDraw

# Small test client that creates varied images and POSTs to /predict
try:
    import requests
except Exception:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "requests", "pillow"])
    import requests

from PIL import Image

# Create a random seed image with varied characteristics
def create_varied_seed(seed_type='random'):
    """Generate seeds with varying characteristics"""
    np.random.seed(seed_type if isinstance(seed_type, int) else int(seed_type.encode().hex()[:8], 16))
    
    img = Image.new('RGB', (224, 224), 
                    color=(200 + np.random.randint(-30, 30),
                           180 + np.random.randint(-30, 30),
                           150 + np.random.randint(-30, 30)))
    draw = ImageDraw.Draw(img)
    
    # Random positioning and sizing
    cx = 112 + np.random.randint(-50, 50)
    cy = 112 + np.random.randint(-50, 50)
    width = 60 + np.random.randint(-30, 40)
    height = 100 + np.random.randint(-30, 40)
    
    # Random shape (genuine-like or distorted)
    if seed_type == 'counterfeit':
        # Draw distorted/blurry
        for i in range(3):
            draw.ellipse([cx-width//2-i*3, cy-height//2-i*3,
                         cx+width//2+i*3, cy+height//2+i*3],
                        outline=(100-i*10, 80-i*8, 60-i*5))
        # Heavy noise
        for _ in range(int(224*224*0.003)):
            x, y = np.random.randint(0, 224), np.random.randint(0, 224)
            draw.point((x, y), fill=(np.random.randint(50, 180),
                                    np.random.randint(40, 150),
                                    np.random.randint(20, 120)))
    else:
        # Draw clean/genuine
        draw.ellipse([cx-width//2, cy-height//2, cx+width//2, cy+height//2],
                    fill=(80 + np.random.randint(-20, 20),
                          60 + np.random.randint(-15, 15),
                          40 + np.random.randint(-10, 10)))
        # Light noise
        for _ in range(int(224*224*0.0008)):
            x, y = np.random.randint(0, 224), np.random.randint(0, 224)
            draw.point((x, y), fill=(np.random.randint(70, 130),
                                    np.random.randint(60, 120),
                                    np.random.randint(40, 100)))
    
    return img

print("Testing VARIED seed predictions:\n")

# Test 5 genuine, 5 counterfeit, 5 random
results = {"GENUINE": [], "COUNTERFEIT": [], "RANDOM": []}

for category, count in [("GENUINE", 5), ("COUNTERFEIT", 5), ("RANDOM", 5)]:
    print(f"Testing {category} seeds...")
    for i in range(count):
        img = create_varied_seed(category if category != "RANDOM" else i)
        buf = io.BytesIO()
        img.save(buf, format='JPEG')
        buf.seek(0)
        files = {'file': ('test.jpg', buf, 'image/jpeg')}
        
        url = 'http://127.0.0.1:8000/predict'
        try:
            r = requests.post(url, files=files, timeout=10)
            data = r.json()
            results[category].append((data['label'], data['confidence']))
            print(f"  {i+1}. {data['label']}: {data['confidence']}")
        except Exception as e:
            print(f"  {i+1}. Error: {e}")

print("\n📊 Summary:")
for category in results:
    if results[category]:
        confidences = [float(conf.rstrip('%')) for _, conf in results[category]]
        labels = [lbl for lbl, _ in results[category]]
        print(f"  {category}: Avg confidence = {np.mean(confidences):.1f}%, Labels = {set(labels)}")

