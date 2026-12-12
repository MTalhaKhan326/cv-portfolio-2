import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import resnet18

# Folder where this file lives (assignment2_compression/)
BASE_DIR = Path(__file__).parent

CHECKPOINT_PATH = BASE_DIR / "eurosat_resnet18_dense_student_checkpoint.pt"
DATA_ROOT = BASE_DIR / "data"                  # EuroSAT images are in data/eurosat/2750/
MODELS_DIR = BASE_DIR / "compressed_models"    # Ismail's (and later pruned) models

DEVICE = torch.device("cpu")                   # always CPU, so speed tests are fair


# ---- Student architecture (copied from Ismail's notebook quantization_and_distilation.ipynb) ----
class Block(nn.Module):
    """One residual block: two 3x3 convs + skip connection."""
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.down = None
        if stride != 1 or cin != cout:
            self.down = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        identity = x if self.down is None else self.down(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        return self.relu(out)


class SmallResNet(nn.Module):
    """A thinner ResNet: same structure as ResNet-18, but fewer channels (width)."""
    def __init__(self, width=64, blocks=(2, 2, 2, 2), num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, width, 7, 2, 3, bias=False), nn.BatchNorm2d(width),
                                  nn.ReLU(inplace=True), nn.MaxPool2d(3, 2, 1))
        layers, cin = [], width
        for i, n in enumerate(blocks):
            cout = width * 2 ** i
            for j in range(n):
                layers.append(Block(cin, cout, 2 if (j == 0 and i > 0) else 1))
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cin, num_classes)

    def forward(self, x):
        return self.fc(torch.flatten(self.pool(self.layers(self.stem(x))), 1))


def load_baseline():
    """Load the original ResNet-18 (98.44 %) and return (model, checkpoint)."""
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    model_info = checkpoint["model"]

    # Rebuild the same architecture: standard ResNet-18 with 10 output classes
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, model_info["num_classes"])

    # Put the trained weights into it
    model.load_state_dict(model_info["state_dict"], strict=True)
    model.to(DEVICE).eval()
    return model, checkpoint

def build_resnet18_from_weights(weights):
    """Build a ResNet-18 whose layer sizes match the saved weights.
    Works for the normal ResNet-18 and for Krish's structured-pruned versions (fewer channels)."""
    model = resnet18(weights=None)
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Conv2d):
            w = weights[name + ".weight"]                      # shape: (out_channels, in_channels, k, k)
            new = nn.Conv2d(w.shape[1], w.shape[0], module.kernel_size, module.stride,
                            module.padding, bias=module.bias is not None)
        elif isinstance(module, nn.BatchNorm2d):
            new = nn.BatchNorm2d(weights[name + ".weight"].shape[0])
        elif isinstance(module, nn.Linear):
            w = weights[name + ".weight"]                      # shape: (out_features, in_features)
            new = nn.Linear(w.shape[1], w.shape[0])
        else:
            continue
        # replace the layer inside its parent module
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, new)
    model.load_state_dict(weights, strict=True)
    return model

def get_test_loader(checkpoint, image_size, batch_size=64):
    """Return a DataLoader with the official EuroSAT test images."""
    norm = checkpoint["dataset"]["normalization"]
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=norm["mean"], std=norm["std"]),
    ])

    dataset = datasets.EuroSAT(root=DATA_ROOT, download=False, transform=transform)

    # Safety check: class order must match, otherwise the test indices point to wrong images
    if list(dataset.classes) != list(checkpoint["dataset"]["classes"]):
        raise RuntimeError("Class order does not match the checkpoint!")

    test_set = Subset(dataset, checkpoint["split"]["test_indices"])
    return DataLoader(test_set, batch_size=batch_size, shuffle=False)


def load_compressed_model(folder):
    """Load one model from compressed_models/<folder>.
    Returns (model, input_size, config), or None if the model can't be loaded yet."""
    folder = Path(folder)
    config_file = folder / "config.json"
    if config_file.exists():
        config = json.loads(config_file.read_text())
    else:
        config = {"input_size": 224}        # Krish's pruned models: ResNet-18 at 224x224, no config.json
    input_size = config["input_size"]

    # Simulated INT8 models need the fake-quant setup -> skip for now
    if "fake-quant" in config.get("model_pt_contents", ""):
        print(f"Skipping {folder.name}: simulated INT8 (fake-quant), not supported yet")
        return None

    weights = torch.load(folder / "model.pt", map_location="cpu", weights_only=False)

    if "student_architecture" in config:    # Ismail's distilled models
        arch = config["student_architecture"]
        model = SmallResNet(width=arch["width"], blocks=tuple(arch["blocks"]))
        model.load_state_dict(weights, strict=True)
    else:                                    # ResNet-18: original size or pruned
        model = build_resnet18_from_weights(weights)

    if config.get("dtype") == "float16":
        model = model.half()
    model.to(DEVICE).eval()
    return model, input_size, config


@torch.no_grad()
def quick_accuracy(model, loader):
    """Temporary check: % of test images classified correctly."""
    correct, total = 0, 0
    for images, labels in loader:
        dtype = next(model.parameters()).dtype          # float32 or float16
        outputs = model(images.to(DEVICE, dtype=dtype))
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels.to(DEVICE)).sum().item()
        total += labels.size(0)
    return 100 * correct / total

if __name__ == "__main__":
    _, checkpoint = load_baseline()
    for name in ["Pruned_structured_70", "Pruned_structured_50"]:
        model, input_size, config = load_compressed_model(MODELS_DIR / name)
        params = sum(p.numel() for p in model.parameters())
        loader = get_test_loader(checkpoint, image_size=input_size)
        print(f"{name}: {quick_accuracy(model, loader):.2f}%  params={params:,}")