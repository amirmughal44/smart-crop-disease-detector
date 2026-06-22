import os
import sys
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image
import random

# Ensure UTF-8 output
sys.stdout.reconfigure(encoding='utf-8')

# Resolve paths relative to the script directory for full portability
base_dir = os.path.dirname(os.path.abspath(__file__))
dataset_dir = os.path.join(base_dir, "newplantvillage")
model_save_path = os.path.join(base_dir, "crop_disease_model.pth")
classes_save_path = os.path.join(base_dir, "classes.json")

TRAIN_IMAGES_PER_CLASS = 150
VAL_IMAGES_PER_CLASS = 40
BATCH_SIZE = 32
EPOCHS = 8
LEARNING_RATE = 0.001
RANDOM_SEED = 42

class PlantDataset(Dataset):
    def __init__(self, file_list, class_to_idx, transform=None):
        self.file_list = file_list
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_path, class_name = self.file_list[idx]
        image = Image.open(file_path).convert('RGB')
        label = self.class_to_idx[class_name]
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

def train():
    print("Starting Model Training Pipeline...")
    random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    
    # 1. Fetch directories and classes
    classes = sorted(os.listdir(dataset_dir))
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
    
    # Save class list for GUI lookup
    with open(classes_save_path, "w", encoding="utf-8") as f:
        json.dump(classes, f, indent=4)
    print(f"Saved class index mapping containing {len(classes)} classes.")
    
    # 2. Select balanced subsets for fast CPU training
    train_files = []
    val_files = []
    
    for cls in classes:
        cls_dir = os.path.join(dataset_dir, cls)
        files = [os.path.join(cls_dir, f) for f in os.listdir(cls_dir) if os.path.isfile(os.path.join(cls_dir, f))]
        
        # Shuffle deterministically
        random.shuffle(files)
        
        # Take target counts
        train_sel = files[:TRAIN_IMAGES_PER_CLASS]
        val_sel = files[TRAIN_IMAGES_PER_CLASS : TRAIN_IMAGES_PER_CLASS + VAL_IMAGES_PER_CLASS]
        
        train_files.extend([(f, cls) for f in train_sel])
        val_files.extend([(f, cls) for f in val_sel])
        
    print(f"Selected {len(train_files)} images for training, {len(val_files)} for validation.")
    
    # 3. Define transformations
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 4. Create datasets and loaders
    train_dataset = PlantDataset(train_files, class_to_idx, train_transform)
    val_dataset = PlantDataset(val_files, class_to_idx, val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    # 5. Build ResNet18 model
    print("Building ResNet18 Transfer Learning model...")
    model = models.resnet18(pretrained=True)
    
    # Fine-tune fully connected layer only to prevent model destruction on CPU
    for param in model.parameters():
        param.requires_grad = False
        
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(classes))
    
    # Set requires_grad to True for the final layer
    for param in model.fc.parameters():
        param.requires_grad = True
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Using device: {device}")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=2, factor=0.5)
    
    # 6. Training loop
    print("Training started...")
    best_acc = 0.0
    
    for epoch in range(EPOCHS):
        start_t = time.time()
        
        # Train phase
        model.train()
        train_loss = 0.0
        train_corrects = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            train_corrects += torch.sum(preds == labels.data)
            
        epoch_train_loss = train_loss / len(train_dataset)
        epoch_train_acc = train_corrects.double().item() / len(train_dataset)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_corrects = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                val_corrects += torch.sum(preds == labels.data)
                
        epoch_val_loss = val_loss / len(val_dataset)
        epoch_val_acc = val_corrects.double().item() / len(val_dataset)
        
        elapsed = time.time() - start_t
        print(f"Epoch {epoch+1}/{EPOCHS} [{elapsed:.0f}s] -> "
              f"Train Loss: {epoch_train_loss:.4f}, Acc: {epoch_train_acc:.4f} | "
              f"Val Loss: {epoch_val_loss:.4f}, Acc: {epoch_val_acc:.4f}")
              
        scheduler.step(epoch_val_acc)
              
        # Save best weights
        if epoch_val_acc > best_acc:
            best_acc = epoch_val_acc
            torch.save(model.state_dict(), model_save_path)
            print("  --> Saved best model weights.")
            
    print(f"\nTraining completed! Best Validation Accuracy: {best_acc * 100:.2f}%")

if __name__ == "__main__":
    train()
