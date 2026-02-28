import torch
from model_utils import FakeSeedModel

# Use pretrained backbone for better feature extraction
model = FakeSeedModel(pretrained=True)
torch.save(model.state_dict(), 'best_model.pth')
print('✅ Saved best_model.pth with pre-trained MobileNetV3 backbone')
print('   → Run calibrate_accurate.py to fine-tune with accurate confidence calibration')
print('   → This will create model_config.json with temperature scaling parameters')
