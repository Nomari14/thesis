import torch  # pytorch basic package
from  comet_ml import Experiment

experiment = Experiment(
    api_key="9KIYJfT2UkG4oxOeqq7FpkbId",
    project_name="training",
)

# training procedure for a single epoch
def train(train_dataloader, model, optimizer, logging_frequency, device):
    num_samples = len(train_dataloader.dataset)
    num_batches = len(train_dataloader)
    model.train()  # if we are in training mode, some functions will behave differently (e.g. dropout, batchnorm)
    scaler = torch.amp.GradScaler('cuda')
    training_loss = 0

    # iterate through the whole dataset, batch just stores the index of the batch.
    # if we have a total of 128 images, with a batch size of 32 we will have 4 batches before the for loop stops
    for batch, (X, y) in enumerate(train_dataloader):
        optimizer.zero_grad()
        #X, y = X.to(device), y.to(device)
        # 1. Ensure X and y are moved to the correct device (GPU/CPU)
        # X should be a list of tensors, y should be a list of dicts
        images = [img.to(device) for img in X]
        targets = [{k: v.to(device) for k, v in t.items()} for t in y]

        # Inside your training loop:
        with torch.amp.autocast('cuda'):
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

        training_loss += losses.item()

        scaler.scale(losses).backward()
        scaler.step(optimizer)
        scaler.update()

        # # 4. Backward pass
        # training_loss += losses.item()
        #
        # # backpropagation: calculate the partial derivatives for each neural net parameter
        # losses.backward()
        # # update neural network parameters according to the partial derivatives
        # optimizer.step()
        # # zero out the variables that are used for storing the gradients
        # optimizer.zero_grad()

        # we ususally don't want to print information at every batch, so make it a bit more scarce:
        if batch % logging_frequency == 0:
            current_loss = losses.item()
            current = (batch + 1) * len(X)  # len(X) is the batch size
            print({k: float(v) for k, v in loss_dict.items()})
            print('\n')
            print(f'{current}/{num_samples} : {current_loss = }')

    training_loss /= num_batches
    return training_loss