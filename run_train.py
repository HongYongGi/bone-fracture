"""
Bone Fracture Detection - 모델 학습 스크립트
ResNet50 전이학습 + Grad-CAM 시각화
"""
import os
import copy
import time
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')  # GUI 없이 그래프 저장
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models

from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import seaborn as sns
import cv2
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True  # 손상된 이미지도 로드 허용

# ============================================================
# 설정
# ============================================================
DATA_ROOT = Path('../bone-fracture-data')
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_EPOCHS = 20
LEARNING_RATE = 1e-4
NUM_WORKERS = 0  # macOS spawn 이슈 방지
CLASS_NAMES = ['fractured', 'not_fractured']

os.makedirs('figures', exist_ok=True)
os.makedirs('figures/gradcam_paper', exist_ok=True)
os.makedirs('checkpoints', exist_ok=True)

# 장치 설정
if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')
print(f'Device: {device}')

# ============================================================
# 데이터 로드
# ============================================================
data_transforms = {
    'train': transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ]),
    'test': transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
}

image_datasets = {
    split: datasets.ImageFolder(root=DATA_ROOT / split, transform=data_transforms[split])
    for split in ['train', 'val', 'test']
}

dataloaders = {
    'train': DataLoader(image_datasets['train'], batch_size=BATCH_SIZE,
                        shuffle=True, num_workers=NUM_WORKERS, pin_memory=False),
    'val': DataLoader(image_datasets['val'], batch_size=BATCH_SIZE,
                      shuffle=False, num_workers=NUM_WORKERS, pin_memory=False),
    'test': DataLoader(image_datasets['test'], batch_size=BATCH_SIZE,
                       shuffle=False, num_workers=NUM_WORKERS, pin_memory=False)
}

print('Class mapping:', image_datasets['train'].class_to_idx)
for split in ['train', 'val', 'test']:
    print(f'{split}: {len(image_datasets[split])} images')

# ============================================================
# 모델 정의
# ============================================================
model = models.resnet50(weights='IMAGENET1K_V2')
num_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(num_features, 2)
)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.1, patience=3
)

# ============================================================
# 학습
# ============================================================
print('\n' + '='*60)
print('학습 시작')
print('='*60)

history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
best_model_wts = copy.deepcopy(model.state_dict())
best_val_loss = float('inf')
best_epoch = 0
start_time = time.time()

for epoch in range(NUM_EPOCHS):
    epoch_start = time.time()
    print(f'\nEpoch {epoch+1}/{NUM_EPOCHS}')
    print('-' * 40)

    for phase in ['train', 'val']:
        if phase == 'train':
            model.train()
        else:
            model.eval()

        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in tqdm(dataloaders[phase], desc=phase, leave=False):
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()

            with torch.set_grad_enabled(phase == 'train'):
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                if phase == 'train':
                    loss.backward()
                    optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        epoch_loss = running_loss / len(image_datasets[phase])
        epoch_acc = running_corrects.float().item() / len(image_datasets[phase])

        print(f'{phase:>5} Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f}')

        history[f'{phase}_loss'].append(epoch_loss)
        history[f'{phase}_acc'].append(epoch_acc)

        if phase == 'val':
            scheduler.step(epoch_loss)
            if epoch_loss < best_val_loss:
                best_val_loss = epoch_loss
                best_epoch = epoch + 1
                best_model_wts = copy.deepcopy(model.state_dict())
                torch.save(model.state_dict(), 'checkpoints/best_model.pth')
                print(f'  ★ Best model saved! (val_loss: {best_val_loss:.4f})')

    epoch_time = time.time() - epoch_start
    print(f'  Epoch time: {epoch_time:.1f}s')

total_time = time.time() - start_time
print(f'\n학습 완료! 총 시간: {total_time/60:.1f}분')
print(f'Best Epoch: {best_epoch}, Best Val Loss: {best_val_loss:.4f}')

# 최적 모델 복원
model.load_state_dict(best_model_wts)

# ============================================================
# 학습 곡선 저장
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(history['train_loss'], label='Train Loss', color='#e74c3c')
ax1.plot(history['val_loss'], label='Val Loss', color='#3498db')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Training & Validation Loss')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(history['train_acc'], label='Train Acc', color='#e74c3c')
ax2.plot(history['val_acc'], label='Val Acc', color='#3498db')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy')
ax2.set_title('Training & Validation Accuracy')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figures/training_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print('학습 곡선 저장: figures/training_curves.png')

# ============================================================
# Test 평가
# ============================================================
print('\n' + '='*60)
print('Test 평가')
print('='*60)

model.eval()
all_preds = []
all_labels = []
all_probs = []

with torch.no_grad():
    for inputs, labels in tqdm(dataloaders['test'], desc='Testing'):
        inputs = inputs.to(device)
        labels = labels.to(device)
        outputs = model(inputs)
        probs = torch.softmax(outputs, dim=1)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs = np.array(all_probs)

# Classification Report
report = classification_report(all_labels, all_preds, target_names=CLASS_NAMES)
print('\n=== Classification Report ===')
print(report)

# 결과 JSON 저장
test_acc = np.mean(all_preds == all_labels)
report_dict = classification_report(all_labels, all_preds, target_names=CLASS_NAMES, output_dict=True)

# Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
ax.set_xlabel('Predicted Label')
ax.set_ylabel('True Label')
ax.set_title('Confusion Matrix (Test Set)')
plt.savefig('figures/confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print('혼동행렬 저장: figures/confusion_matrix.png')

# ROC Curve
fpr, tpr, _ = roc_curve(all_labels, all_probs[:, 0], pos_label=0)
roc_auc = auc(fpr, tpr)

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(fpr, tpr, color='#e74c3c', lw=2, label=f'ROC Curve (AUC = {roc_auc:.4f})')
ax.plot([0, 1], [0, 1], color='gray', linestyle='--', label='Random (AUC = 0.5)')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate (Sensitivity)')
ax.set_title('ROC Curve - Fracture Detection')
ax.legend(loc='lower right')
ax.grid(True, alpha=0.3)
plt.savefig('figures/roc_curve.png', dpi=150, bbox_inches='tight')
plt.close()
print(f'ROC 커브 저장: figures/roc_curve.png (AUC: {roc_auc:.4f})')

# ============================================================
# Grad-CAM
# ============================================================
print('\n' + '='*60)
print('Grad-CAM 시각화')
print('='*60)

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, input, output):
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, target_class=None):
        self.model.eval()
        output = self.model(input_tensor)
        pred_class = output.argmax(dim=1).item()
        if target_class is None:
            target_class = pred_class
        self.model.zero_grad()
        output[0, target_class].backward()
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = torch.nn.functional.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, pred_class

def denormalize(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img = tensor.cpu() * std + mean
    img = img.clamp(0, 1)
    return img.permute(1, 2, 0).numpy()

target_layer = model.layer4[-1]
grad_cam = GradCAM(model, target_layer)

# 종합 Grad-CAM 시각화 (8장)
inputs, labels = next(iter(dataloaders['test']))
num_samples = 8
fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))

for i in range(num_samples):
    input_tensor = inputs[i:i+1].to(device)
    input_tensor.requires_grad_(True)
    cam, pred_class = grad_cam.generate(input_tensor)
    true_label = CLASS_NAMES[labels[i].item()]
    pred_label = CLASS_NAMES[pred_class]
    original = denormalize(inputs[i])
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0
    overlay = np.clip(0.4 * heatmap + 0.6 * original, 0, 1)
    correct = true_label == pred_label
    color = 'green' if correct else 'red'

    axes[i, 0].imshow(original)
    axes[i, 0].set_title(f'Original\nTrue: {true_label}', color=color)
    axes[i, 0].axis('off')
    axes[i, 1].imshow(cam, cmap='jet')
    axes[i, 1].set_title(f'Grad-CAM\nPred: {pred_label}', color=color)
    axes[i, 1].axis('off')
    axes[i, 2].imshow(overlay)
    axes[i, 2].set_title(f'Overlay\n{"Correct" if correct else "Wrong"}', color=color)
    axes[i, 2].axis('off')

plt.suptitle('Grad-CAM Visualization', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/gradcam_results.png', dpi=150, bbox_inches='tight')
plt.close()
print('Grad-CAM 종합 결과 저장: figures/gradcam_results.png')

# 논문용 개별 저장 (True Positive 골절 이미지만)
saved_count = 0
max_save = 20

for inputs, labels in dataloaders['test']:
    for i in range(inputs.size(0)):
        if saved_count >= max_save:
            break
        if labels[i].item() != 0:
            continue

        input_tensor = inputs[i:i+1].to(device)
        input_tensor.requires_grad_(True)
        cam, pred_class = grad_cam.generate(input_tensor)

        if pred_class != 0:
            continue

        original = denormalize(inputs[i])
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0
        overlay = np.clip(0.4 * heatmap + 0.6 * original, 0, 1)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(original)
        axes[0].set_title('(a) Original X-ray', fontsize=12)
        axes[0].axis('off')
        axes[1].imshow(cam, cmap='jet')
        axes[1].set_title('(b) Grad-CAM Heatmap', fontsize=12)
        axes[1].axis('off')
        axes[2].imshow(overlay)
        axes[2].set_title('(c) Overlay', fontsize=12)
        axes[2].axis('off')
        plt.tight_layout()
        plt.savefig(f'figures/gradcam_paper/gradcam_{saved_count:03d}.png',
                    dpi=300, bbox_inches='tight')
        plt.close()
        saved_count += 1

    if saved_count >= max_save:
        break

print(f'논문용 Grad-CAM {saved_count}장 저장: figures/gradcam_paper/')

# ============================================================
# 최종 결과 요약 저장
# ============================================================
results = {
    'test_accuracy': float(test_acc),
    'auc': float(roc_auc),
    'best_epoch': best_epoch,
    'best_val_loss': float(best_val_loss),
    'total_training_time_min': round(total_time / 60, 1),
    'classification_report': report_dict,
    'confusion_matrix': cm.tolist(),
    'hyperparameters': {
        'img_size': IMG_SIZE,
        'batch_size': BATCH_SIZE,
        'num_epochs': NUM_EPOCHS,
        'learning_rate': LEARNING_RATE,
        'architecture': 'resnet50',
        'optimizer': 'Adam',
        'scheduler': 'ReduceLROnPlateau(patience=3, factor=0.1)',
        'dropout': 0.5
    },
    'history': history
}

with open('checkpoints/results.json', 'w') as f:
    json.dump(results, f, indent=2)

# 최종 모델 저장
torch.save({
    'model_state_dict': model.state_dict(),
    'class_names': CLASS_NAMES,
    'img_size': IMG_SIZE,
    'architecture': 'resnet50',
    'num_epochs': NUM_EPOCHS,
    'history': history
}, 'checkpoints/final_model.pth')

print('\n' + '='*60)
print('전체 완료!')
print(f'  Test Accuracy: {test_acc:.4f}')
print(f'  AUC: {roc_auc:.4f}')
print(f'  학습 시간: {total_time/60:.1f}분')
print('='*60)
