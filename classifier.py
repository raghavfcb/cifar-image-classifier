import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"


transform = transforms.Compose([transforms.Resize(224), transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

train_data = datasets.CIFAR10(root = "./data", train = True, download = True, transform = transform)

test_data = datasets.CIFAR10(root = "./data", train = False, download = True, transform = transform)

train_loader = DataLoader(train_data, batch_size = 64, shuffle = True)

test_loader = DataLoader(test_data, batch_size = 64, shuffle = False)

model = torchvision.models.mobilenet_v2(pretrained = True)

for i in model.parameters():
    i.requires_grad = False

print(model.classifier[1].in_features)

model.classifier[1] = nn.Linear(in_features = model.classifier[1].in_features, out_features =  10)

model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr = 0.001)

num_epochs = 5

val_accuracies = []


for i in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        correct += (outputs.argmax(dim=1) == labels).sum().item()

        total += labels.size(0)

    model.eval()

    val_correct, val_total = 0, 0

    with torch.no_grad():
        for inputs, labels in test_loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)

            val_correct += (outputs.argmax(dim=1) == labels).sum().item()

            val_total += labels.size(0)

    val_acc = 100 * val_correct / val_total

    val_accuracies.append(val_acc)


    print(i + 1)

    print(running_loss / len(train_loader))

    print(val_acc)


plt.plot(val_accuracies, label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Validation Accuracy over Epochs")
plt.legend()
plt.show()

torch.save(model.state_dict(), "model.pth")
