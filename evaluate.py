import torch
from dataset import prepare_data
from model import Neuron3DCNN
from sklearn.metrics import f1_score, balanced_accuracy_score
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_, _, test_loader, _, num_classes = prepare_data(batch_size=16)

model = Neuron3DCNN(num_classes=num_classes).to(device)
checkpoint = torch.load('/oak/stanford/groups/trc/data/Janina/MedullaClassifier/best_neuron_3d_cnn.pth', map_location=device)
model.load_state_dict(checkpoint['model_state'])
model.eval()

preds, targets = [], []
with torch.no_grad():
    for data, target in tqdm(test_loader):
        data = data.to(device)
        out = model(data)
        _, p = torch.max(out, 1)
        preds.extend(p.cpu().numpy())
        targets.extend(target.numpy())

print(f"Test F1: {f1_score(targets, preds, average='macro', zero_division=0):.4f}")
print(f"Test Bal Acc: {balanced_accuracy_score(targets, preds):.4f}")

