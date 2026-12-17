import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os

device = torch.device("mps" if torch.mps.is_available() else "cpu")

# Transformlar: Boyutlandırma ve normalizasyon
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # RGB için normalizasyon
])

# Veri setleri
train_dataset = datasets.ImageFolder(root=os.path.join(os.path.expanduser("~"), "Desktop", "DATASET V2", "train"), transform=transform)
val_dataset = datasets.ImageFolder(root=os.path.join(os.path.expanduser("~"), "Desktop", "DATASET V2", "val"), transform=transform)
test_dataset = datasets.ImageFolder(root=os.path.join(os.path.expanduser("~"), "Desktop", "DATASET V2", "test"), transform=transform)

# Veri yükleyiciler
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Sınıf sayısı
num_classes = len(train_dataset.classes)
print("Sınıflar:", train_dataset.classes)

class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(32 * 56 * 56, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = SimpleCNN(num_classes=num_classes).to(device=torch.device(device)) 

criterion = nn.CrossEntropyLoss()  # Çok sınıflı sınıflandırma için
optimizer = optim.Adam(model.parameters(), lr=0.001)  # Adam optimizasyon algoritması

""
num_epochs = 10  # Eğitim için epoch sayısı
best_val_loss = float("inf")

for epoch in range(num_epochs):
    model.train()  # Eğitim modu
    running_loss = 0.0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        # İleri yayılım
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Geri yayılım ve optimizasyon
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    # Doğrulama
    model.eval()  # Doğrulama modu
    val_loss = 0.0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

    print(f"Epoch {epoch + 1}/{num_epochs}, Train Loss: {running_loss / len(train_loader):.4f}, Val Loss: {val_loss / len(val_loader):.4f}")

    # En iyi modeli kaydet
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "best_model_TR2.pth")

print("Eğitim tamamlandı!")
""

model.load_state_dict(torch.load("best_model_TR2.pth", weights_only=True))
model.eval()

correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"Test Accuracy: {100 * correct / total:.2f}%")



#Deneme ------------------------------------------------------------

from PIL import Image

# Tahmin edilecek resim yolu
image_path = os.path.join(os.path.expanduser("~"), "Desktop", "OutpKaynak", "DENEME1.png")

# Resmi yükle ve ön işlem uygula
image = Image.open(image_path).convert("RGB")  # Resmi RGB formatına çevir
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])
image_tensor = transform(image).unsqueeze(0)  # Batch boyutunu ekle

# Modeli yükle ve tahmin yap
model.load_state_dict(torch.load("best_model_TR2.pth" , weights_only=True))
model.eval()

with torch.no_grad():
    image_tensor = image_tensor.to(device) 
    outputs = model(image_tensor)
    _, predicted_class = torch.max(outputs, 1)

# Sınıf ismini al
predicted_label = train_dataset.classes[predicted_class.item()]
print(f"Tahmin Edilen Sınıf: {predicted_label}")


