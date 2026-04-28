import os
import matplotlib.pyplot as plt
import numpy as np
import argparse
import wandb
import torch
from torch.utils.data import random_split, DataLoader
from torchinfo import summary
from src import train_model, save_model, autodetect_spec, DataSpec, get_dataset, get_model



# ------------------------
# Argument Parser
# ------------------------
def Parse_arguments():
    """
    Function to parse command-line arguments, for forward problem training.
    """
    parser = argparse.ArgumentParser(description = "Training of a 3D FNO for the forward problem. Default parameters have been obtained via hyperparameter finetuning, minimising the validation loss.")
    # Data args
    parser.add_argument("--data_folder", type = str, default = "DATA_GEN/dataset", help = "Path to the dataset samples.")
    parser.add_argument("--BC_data_dir", type = str, default = "DATA_GEN/BC_psi_dataset", help = "Path to the initial streamfunction dataset.")
    parser.add_argument("--initial_vort_path", type = str, default = "DATA_GEN/initial_vorticity.npy", help = "Path to the initial vorticity .npy file.")
    # Model args
    parser.add_argument("--modes_x", type = int, default = 12, help = "Number of Fourier modes in the x-dimension.")
    parser.add_argument("--modes_y", type = int, default = 12, help = "Number of Fourier modes in the y-dimension.")
    parser.add_argument("--modes_t", type = int, default = 8, help = "Number of Fourier modes in the time dimension.")
    parser.add_argument("--width", type = int, default = 16, help = "Width of the FNO hidden layers.")
    # Training args
    parser.add_argument('--batch_size', type = int, default = 32)
    parser.add_argument('--epochs', type = int, default = 150)
    parser.add_argument('--lr', type = float, default = 0.0007885583379160318)
    parser.add_argument('--weight_decay', type = float, default = 0.0001490340672142744)
    parser.add_argument("--patience", type = int, default = 20, help = "Early stopping patience.")
    # Normalisation arg
    parser.add_argument("--normalization", type = str, default = "per_sample_norm_stream", choices = [ "global", "per_sample" ], help = "Normalization strategy to use.")
    
    args = parser.parse_args()

    # --- Setup Directories ---
    args.model_name = "3d_fno"
    args.dataset = "FNO_dataset"

    args.experiment_dir = os.path.join("experiments", args.model_name, args.normalization)
    args.diagnostics_dir = os.path.join("diagnostics", args.model_name, args. normalization)
    os.makedirs(args.experiment_dir, exist_ok = True)
    os.makedirs(args.diagnostics_dir, exist_ok = True)

    args.stats_out = os.path.join(args.experiment_dir, "normalization_stats.npz")
    args.loss_plot_out = os.path.join(args.diagnostics_dir, "loss_plot.png")

    # --- W&B init ---
    wandb.init(project = f"{args.model_name}-forward", config = vars(args))
    cfg = wandb.config

    return args, cfg



# ------------------------
# Training statistics
# ------------------------
def calculate_norm_stats(args, cfg, data_spec: DataSpec):
    """
    Calculates mean and std for normalization from the training split.
    """
    # Load raw dataset to calculate statistics
    dataset = get_dataset(name = cfg.dataset, samples_dir = args.data_folder, BC_data_dir = args.BC_data_dir, initial_vort_path = args.initial_vort_path, data_spec = data_spec, normalization = cfg.normalization)
    train_ds, _, _ = random_split(dataset, [ 0.7, 0.2, 0.1 ], generator = torch.Generator().manual_seed(42))
    dataloader = DataLoader(train_ds, batch_size = cfg.batch_size)

    # Input (x) is a 2D grid
    input_sum = torch.zeros(data_spec.in_channels)
    input_sq_sum = torch.zeros(data_spec.in_channels)
    input_count = 0

    # Output (y) is a 4D tensor [ T, C_out, nx, nx ]
    output_sum = torch.zeros(data_spec.out_channels)
    output_sq_sum = torch.zeros(data_spec.out_channels)
    output_count = 0

    print("Calculating normalization statistics from training set...")

    # For per_sample_norm, the dataloader will yield extra values, which we ignore with *_.
    for x, y, *_ in dataloader:
        # x: [ B, C_in, nx, nx ]
        # y: [ B, T, C_out, nx, nx ]

        input_sum += x.sum(dim = (0, 2, 3))
        input_sq_sum += (x**2).sum(dim = (0, 2, 3))
        input_count += x.shape[ 0 ] * x.shape[ 2 ] * x.shape[ 3 ]
        output_sum += y.sum(dim = (0, 1, 3, 4))
        output_sq_sum += (y**2).sum(dim = (0, 1, 3, 4))
        output_count += y.shape[ 0 ] * y.shape[ 1 ] * y.shape[ 3 ] * y.shape[ 4 ]

    input_mean = input_sum / input_count
    input_std = torch.sqrt(torch.clamp(input_sq_sum / input_count - input_mean**2, min = 1e-12))
    output_mean = output_sum / output_count
    output_std = torch.sqrt(torch.clamp(output_sq_sum / output_count - output_mean**2, min = 1e-12))

    stats = {'input_mean': input_mean, 'input_std': input_std, 'output_mean': output_mean, 'output_std': output_std}
    np.savez(args.stats_out, **{k: v.numpy() for k, v in stats.items()})
    print(f"Normalization stats saved to {args.stats_out}")
    return stats



# ------------------------
# Device
# ------------------------
def set_device():
    """
    Function to set device on which to run training.
    """
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    return device



# ------------------------
# Dataset loader
# ------------------------
def load_data(args, cfg, stats, data_spec: DataSpec):

    dataset = get_dataset(
        name = cfg.dataset,
        samples_dir = args.data_folder,
        BC_data_dir = args.BC_data_dir,
        initial_vort_path = args.initial_vort_path,
        data_spec = data_spec,
        normalization = cfg.normalization,
        **{k: (v.cpu().float() if isinstance(v, torch.Tensor) else torch.from_numpy(v).float()) for k, v in stats.items()}
    )
    
    train_ds, val_ds, _ = random_split(dataset, [ 0.7, 0.2, 0.1 ], generator = torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_ds, batch_size = cfg.batch_size, shuffle = True)
    val_loader = DataLoader(val_ds, batch_size = cfg.batch_size, shuffle = False)
    print(f"Data loaded: {len(train_ds)} train, {len(val_ds)} validation samples.")
    return train_loader, val_loader



# ------------------------
# Model loader
# ------------------------
def load_model(args, cfg, data_spec: DataSpec):
    """
    Function to load model and print summary.
    """
    model = get_model(cfg.model_name, data_spec = data_spec, modes_x = cfg.modes_x, modes_y = cfg.modes_y, modes_t = cfg.modes_t, width = cfg.width)
    print(f"Model: {cfg.model_name} initialized with {sum(p.numel() for p in model.parameters())} parameters.")
    input_size = (1, data_spec.in_channels, data_spec.nx, data_spec.nx)
    summary_path = os.path.join(args.experiment_dir, "model_summary.txt")
    model_summary = summary(model, input_size=input_size, col_names=[ "input_size", "output_size", "num_params" ], verbose = 0)
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(str(model) + "\n\n" + str(model_summary))
    print(f"Model summary saved to {summary_path}")
    wandb.watch(model)
    return model



# ------------------------
# Main execution block
# ------------------------
def main():
    """
    Main execution function.
    """
    args, cfg = Parse_arguments()
    device = set_device()

    # --- Data specification and splitting ---
    data_spec = autodetect_spec(cfg.data_folder)
    print(f"Auto-detected data spec: nx = {data_spec.nx}, T = {data_spec.T}")
    
    # The model's job is to predict data_spec.T - 1 steps
    model_data_spec = DataSpec(
        nx = data_spec.nx, 
        T = data_spec.T - 1, 
        in_channels = data_spec.in_channels, 
        out_channels = data_spec.out_channels,
        dx = 1 / data_spec.nx
    )
    print(f"Model will be configured for T_out = {model_data_spec.T}")

    stats = calculate_norm_stats(args, cfg, data_spec)
    train_loader, val_loader = load_data(args, cfg, stats, data_spec)
    
    model = load_model(args, cfg, model_data_spec).to(device)

    # --- Training ---
    trained_model, _, _ = train_model(model, train_loader, val_loader, cfg, device, args.loss_plot_out)
    
    save_model(trained_model, args.experiment_dir)
    
    wandb.finish()
    print("Run complete.")



if __name__ == '__main__':
    main()
