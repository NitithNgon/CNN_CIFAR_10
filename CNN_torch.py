import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np


transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),      # Data augmentation for overfitting
    transforms.RandomCrop(32, padding=4),   # Data augmentation for overfitting
    transforms.ToTensor(),            
    transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))  # Normalize to [-1, 1]
])

train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']
num_classes = len(class_names)


class CNN(nn.Module):
    def __init__(self, num_classes=num_classes):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding='same')    # input channels, output channels, kernel size
        self.conv2 = nn.Conv2d(32, 64, 3, padding='same')
        self.pool = nn.MaxPool2d(2,2)
        self.dropout = nn.Dropout(0.3)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64*8*8, 128)   # in_features, out_features
        self.fc2 = nn.Linear(128, 64)       
        self.fc3 = nn.Linear(64, num_classes)   
    
    def forward(self, x):
        x = F.relu(self.conv1(x))   # output pixels size: 32x32
        x = self.pool(x)            # output pixels size: 16x16
        x = self.dropout(x)
        x = F.relu(self.conv2(x))   # output pixels size: 16x16
        x = self.pool(x)            # output pixels size: 8x8
        x = self.dropout(x)
        x = self.flatten(x)         # flatten to vector
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)  # no softmax here; CrossEntropyLoss applies it
        return x


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CNN().to(device)
print(model)


criterion = nn.CrossEntropyLoss()  # applies log+softmax, expects integer labels
optimizer = optim.SGD(model.parameters(), lr=0.03, momentum=0.9)

def train_and_evaluate(save_path):
    num_epochs = 100        # increase epochs 100 to 500
    train_losses, test_losses, train_accs, test_accs = [], [], [], []

    for epoch in range(num_epochs):
        # Training
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0) # update loss every batch
            # loss.item() is average loss per sample in the batch
            # images.size(0) is batch size

            _, preds = torch.max(outputs, 1)
            correct_train += (preds == labels).sum().item()
            total_train += labels.size(0)
            # labels.size(0) is batch size
        
        train_losses.append(running_loss/len(train_loader.dataset))
        train_accs.append(correct_train / total_train)

        # Validation / Test
        model.eval()
        running_loss_test = 0.0
        correct_test = 0
        total_test = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss_test = criterion(outputs, labels)
                running_loss_test += loss_test.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                correct_test += (preds == labels).sum().item()
                total_test += labels.size(0)
        test_losses.append(running_loss_test/len(test_loader.dataset))
        test_accs.append(correct_test/total_test)

        print(f"Epoch {epoch+1}/{num_epochs}, "
            f"Train Loss: {train_losses[-1]:.4f}, Train Acc: {train_accs[-1]:.4f}, "
            f"Test Loss: {test_losses[-1]:.4f}, Test Acc: {test_accs[-1]:.4f}")

    # Plot Loss & Accuracy
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(range(1,num_epochs+1), train_accs, label='Train Accuracy')
    plt.plot(range(1,num_epochs+1), test_accs, label='Test Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot(range(1,num_epochs+1), train_losses, label='Train Loss')
    plt.plot(range(1,num_epochs+1), test_losses, label='Test Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig('training_curves.png')
    plt.show()
    torch.save(model.state_dict(), save_path)


def visualize_predictions(save_path):
    load_model = CNN().to(device)
    load_model.load_state_dict(torch.load(save_path))
    dataiter = iter(test_loader)
    images, labels = next(dataiter)
    images, labels = images.to(device), labels.to(device)
    outputs = load_model(images)
    probs = F.softmax(outputs, dim=1)
    _, preds = torch.max(outputs, 1)
    plt.figure(figsize=(15,3))

    for i in range(10):
        plt.subplot(2,5,i+1)
        img = images[i].cpu().numpy().transpose((1,2,0))
        img = img*0.5 + 0.5  # unnormalize
        plt.imshow(img)
        plt.title(f"True: {class_names[labels[i]]}\nPred: {class_names[preds[i]]} probs: {probs[i][preds[i]]:.2f}   ")
        plt.axis('off')
    plt.tight_layout()
    plt.savefig('predictions.png')
    plt.show()


if __name__ == "__main__":
    # model_save_path = 'cnn_cifar10.pth'
    # train_and_evaluate(model_save_path)
    model_load_path = 'cnn_cifar10_1.pth'
    visualize_predictions(model_load_path)
    # pass