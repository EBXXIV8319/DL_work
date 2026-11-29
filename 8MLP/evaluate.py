import torch

def evaluate(model, loader, device, *, report=print):
    classes = tuple(range(10))

    correct = 0
    total = 0

    correct_pred = {classname: 0 for classname in classes}
    total_pred = {classname: 0 for classname in classes}

    with torch.no_grad():
        for data in loader:
            images, labels = data
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            _, predictions = torch.max(outputs, 1)
            
            for label, prediction in zip(labels, predictions):
                if label == prediction:
                    correct_pred[classes[label]] += 1
                total_pred[classes[label]] += 1

        total = sum(total_pred.values())
        correct = sum(correct_pred.values())

    for classname, correct_count in correct_pred.items():
        accuracy = 100 * float(correct_count) / total_pred[classname]
        report(f'Accuracy for class: {classname} is {accuracy:.2f} %')

    report(f'Accuracy of the network on the {total} images: {100 * correct / total:.2f} %')