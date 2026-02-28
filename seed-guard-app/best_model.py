import torch
from model_utils import FakeSeedModel

model = FakeSeedModel(pretrained=True)
# Save the weights to the current directory
torch.save(model.state_dict(), "best_model.pth")
print("✅ dummy best_model.pth created for testing.")