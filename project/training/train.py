import torch

# training for a single epoch
def train(train_dataloader, model, optimizer, logging_frequency, device):
    num_samples = len(train_dataloader.dataset)
    num_batches = len(train_dataloader)
    model.train() 
    scaler = torch.amp.GradScaler('cuda')
    training_loss = 0

    # iterate through the whole dataset, batch stores the index of the batch
    for batch, (X, y) in enumerate(train_dataloader):
        optimizer.zero_grad()
        images = [img.to(device) for img in X]
        targets = [{k: v.to(device) for k, v in t.items()} for t in y]

        with torch.amp.autocast('cuda'):
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

        training_loss += losses.item()

        scaler.scale(losses).backward()
        scaler.step(optimizer)
        scaler.update()

        # prints information every at every logging_frequency
        if batch % logging_frequency == 0:
            current_loss = losses.item()
            current = (batch + 1) * len(X)  # len(X) is the batch size
            print({k: float(v) for k, v in loss_dict.items()})
            print('\n')
            print(f'{current}/{num_samples} : {current_loss = }')

    training_loss /= num_batches
    return training_loss