import os
import matplotlib.pyplot as plt
import wandb
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR



# ------------------------
# Epoch training
# ------------------------
def prepare_batch(batch, device):
    """
    Unpacks and prepares a batch for training/evaluation.
    """
    # For forward problem the batch is already [ input_grid, solution_field, original_index ]
    # We unpack and ignore the index using `*_` during training/evaluation.
    xb, yb, *_ = batch
    return xb.to(device), yb.to(device)



def train_epoch(model, dataloader, cfg, device, epoch, optimizer, criterion):   
    model.train()
     
    train_loss = 0
    for batch in tqdm(dataloader, desc = f"Epoch {epoch}/{cfg.epochs}", leave = "False"):     
        xb, yb = prepare_batch(batch, device)

        pred = model(xb)[ 0 ]
        loss = criterion(pred, yb)
        optimizer.zero_grad(set_to_none = True)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        
    return train_loss / len(dataloader)



# ------------------------
# Epoch evaluation
# ------------------------
def evaluate_epoch(model, dataloader, device, criterion):
    model.eval()

    val_loss = 0
    with torch.no_grad():
         for batch in dataloader:     
            xb, yb = prepare_batch(batch, device)
            pred = model(xb)[ 0 ]
            loss = criterion(pred, yb)
            val_loss += loss.item()

    return val_loss / len(dataloader)



# ------------------------
# Final loss plot
# ------------------------
def plot_loss(train, val , loss_plot_out = "loss_plot.png"):
    """
    Expects two lists: train (list of scalars), val (list of scalars)
    """
    plt.plot(train, label = 'Train Loss')
    plt.plot(val, label = 'Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Losses.')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(loss_plot_out)
    wandb.save(loss_plot_out)
    plt.close()



# ------------------------
# Model training loop
# ------------------------
def train_model(model, train_loader, val_loader, cfg, device, loss_plot_out):
    """
    Trains with early stopping and LR scheduler.
    """
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr = cfg.lr, weight_decay = cfg.weight_decay)

    scheduler = CosineAnnealingLR(optimizer, T_max = cfg.epochs)

    model.to(device)

    best_val_loss = float('inf')
    patience_counter = 0
    patience = cfg.patience 
    best_model_state = None

    train_losses, val_losses = [ ], [ ]
    for epoch in range(cfg.epochs):
        train_loss = train_epoch(model, train_loader, cfg, device, epoch, optimizer, criterion)
        val_loss = evaluate_epoch(model, val_loader, device, criterion)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        scheduler.step()

        wandb.log({
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": optimizer.param_groups[ 0 ][ 'lr' ],
            "best_val_loss": min(val_losses)
        })
        print(f"Epoch {epoch}/{cfg.epochs} | Train: {train_loss:.7f} | Val: {val_loss:.7f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict()
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    if best_model_state:
        model.load_state_dict(best_model_state)

    plot_loss(train_losses, val_losses, loss_plot_out)

    return model, train_losses, val_losses



# ------------------------
# Model saving 
# ------------------------
def save_model(model, save_dir):
    """
    Function for saving the trained model
    """
    os.makedirs(save_dir, exist_ok = True)
    model_path = os.path.join(save_dir, "trained_model.pt")
    torch.save(model.state_dict(), model_path)