import torch
import torch.nn as nn
import numpy as np
import cv2
import timm
from torchvision import transforms

# Constants matching our Training Config
MODEL_NAME = "mobilenetv3_small_100"
IMG_SIZE = 224

class FakeSeedModel(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.backbone = timm.create_model(MODEL_NAME, pretrained=pretrained)
        n_features = self.backbone.get_classifier().in_features
        self.backbone.classifier = nn.Sequential(
            nn.Linear(n_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1)
        )

    def forward(self, x):
        return self.backbone(x)

def get_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

def generate_gradcam(input_tensor, model):
    """
    Generates a heatmap showing where the model looked.
    Targeting the last convolutional layer of MobileNetV3.
    """
    # Robust Grad-CAM implementation using autograd.grad (avoids backward hooks)
    activations = []

    def forward_hook(module, inp, out):
        activations.append(out)

    # Try to find the final convolutional block in timm MobileNetV3
    target_layer = None
    if hasattr(model.backbone, 'conv_head'):
        target_layer = model.backbone.conv_head
    elif hasattr(model.backbone, 'features') and len(model.backbone.features) > 0:
        # fallback: last feature block
        target_layer = model.backbone.features[-1]

    if target_layer is None:
        # last-resort: return a simple placeholder map
        img_np = input_tensor.detach().cpu().numpy()[0]
        img_np = np.transpose(img_np, (1, 2, 0))
        img_norm = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)
        gray = np.mean(img_norm, axis=2)
        heat = cv2.GaussianBlur(gray, (21, 21), 0)
        cam = cv2.resize(heat, (IMG_SIZE, IMG_SIZE))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

    hook = target_layer.register_forward_hook(forward_hook)

    # Ensure model is in eval mode and tensor is on same device
    model.eval()
    device = next(model.parameters()).device
    input_tensor = input_tensor.to(device)

    # Forward pass
    output = model(input_tensor)
    # For binary logit output take the scalar logit for the positive class
    score = output.squeeze()

    if len(activations) == 0:
        hook.remove()
        # fallback placeholder
        img_np = input_tensor.detach().cpu().numpy()[0]
        img_np = np.transpose(img_np, (1, 2, 0))
        img_norm = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)
        gray = np.mean(img_norm, axis=2)
        heat = cv2.GaussianBlur(gray, (21, 21), 0)
        cam = cv2.resize(heat, (IMG_SIZE, IMG_SIZE))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

    target_activations = activations[0]

    # Compute gradients of the score w.r.t. the activations using autograd.grad
    try:
        grads = torch.autograd.grad(score, target_activations, retain_graph=False, create_graph=False)[0]
    except RuntimeError:
        # If grad computation fails, remove hook and fallback to placeholder
        hook.remove()
        img_np = input_tensor.detach().cpu().numpy()[0]
        img_np = np.transpose(img_np, (1, 2, 0))
        img_norm = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)
        gray = np.mean(img_norm, axis=2)
        heat = cv2.GaussianBlur(gray, (21, 21), 0)
        cam = cv2.resize(heat, (IMG_SIZE, IMG_SIZE))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

    # Global-average-pool the gradients to get neuron importance weights
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = torch.sum(weights * target_activations, dim=1).squeeze()
    cam = cam.detach().cpu().numpy()

    # Ensure cam is a 2D numeric array before resizing
    if not isinstance(cam, np.ndarray):
        cam = np.array(cam)
    if cam.ndim == 0:
        cam = np.full((IMG_SIZE, IMG_SIZE), float(cam), dtype=np.float32)
    elif cam.ndim == 1:
        # expand 1D to 2D by repeating
        cam = np.tile(cam[:, None], (1, IMG_SIZE)).astype(np.float32)
    else:
        cam = cam.astype(np.float32)

    # Post-process
    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    hook.remove()
    return cam