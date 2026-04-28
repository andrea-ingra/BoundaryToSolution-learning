import os
import argparse
import json
from pathlib import Path
import yaml
import types
import numpy as np
import matplotlib.pyplot as plt
import wandb
import torch
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import r2_score
from tqdm import tqdm
from src import autodetect_spec, DataSpec, get_dataset, get_model



# ------------------------
# Argument Parser
# ------------------------
def Parse_arguments():
    parser = argparse.ArgumentParser(description = "Evaluate trained FNO model.")
    # --- Data args ---
    parser.add_argument("--data_folder", type = str, default = "DATA_GEN/dataset")
    parser.add_argument("--BC_data_dir", type = str, default = "DATA_GEN/BC_psi_dataset", help = "Path to the initial streamfunction dataset.")
    parser.add_argument("--initial_vort_path", type = str, default = "DATA_GEN/initial_vorticity.npy", help = "Path to the initial vorticity .npy file.")
    # --- Experiment args ---
    parser.add_argument("--experiments_dir", type = str, default = "experiments", help = "Path to the experiment folder with model and stats.")
    # --- Dataloader args ---
    parser.add_argument('--batch_size', type = int, default = 4)
    # --- Normalisation arg ---
    parser.add_argument("--normalization", type = str, default = "per_sample_norm_stream", choices = [ "global", "per_sample" ], help = "Normalization strategy used during training.")

    
    args = parser.parse_args()
    
    args.model_name = "3d_fno"
    args.dataset = "FNO_dataset"

    args.experiment_path = os.path.join(args.experiments_dir, args.model_name, args.normalization)    
    os.makedirs(args.experiment_path, exist_ok = True)
    args.diagnostics_dir = os.path.join("diagnostics", args.model_name, args.normalization)    
    os.makedirs(args.diagnostics_dir, exist_ok = True)

    # --- Find W&B config.yaml ---
    def find_wandb_config(experiment_path: str) -> Path:
        # 1) Try inside the experiment (works if training used dir = experiment_path)
        p1 = Path(experiment_path) / "wandb" / "latest-run" / "files" / "config.yaml"
        if p1.exists():
            return p1

        # 2) Try project-root latest-run (if symlink exists)
        p2 = Path("wandb") / "latest-run" / "files" / "config.yaml"
        if p2.exists():
            return p2

        # 3) Fallback: pick the newest run-* directory in root wandb/
        root = Path("wandb")
        if root.exists():
            run_dirs = sorted(
                [ d for d in root.glob("run-*") if d.is_dir() ],
                key = lambda d: d.stat().st_mtime,
                reverse = True,
            )
            for d in run_dirs:
                p = d / "files" / "config.yaml"
                if p.exists():
                    return p

        raise FileNotFoundError("Could not find W&B config.yaml (looked in experiment and root wandb/).")

    cfg_path = find_wandb_config(args.experiment_path)
    with open(cfg_path, "r") as f:
        raw_cfg = yaml.safe_load(f)

    # W&B’s config.yaml often stores values as {value: ...}
    def _flatten_wandb_config(d):
        out = {}
        for k, v in d.items():
            if isinstance(v, dict) and "value" in v and len(v) <= 3:
                out[ k ] = v[ "value" ]
            else:
                out[ k ] = v
        return out

    # Some files have a top-level "config" node
    train_cfg_dict = raw_cfg.get("config", raw_cfg)
    train_cfg_dict = _flatten_wandb_config(train_cfg_dict)

    # Expose as a namespace for dot-access (cfg.modes, cfg.width, etc.)
    cfg = types.SimpleNamespace(**train_cfg_dict)
    
    # W&B Init
    wandb.init(project = f"{args.model_name}-forward-eval", config = train_cfg_dict)

    return args, cfg



# ------------------------
# Denormalise
# ------------------------
def denormalize(data, mean, std, normalization_mode,
                per_sample_stream_mean = None, per_sample_stream_std = None):
    """
    Denormalizes tensor data based on the specified normalization strategy.

    Args:
        data (torch.Tensor): The data to denormalize, shape [ B, T, C, H, W ].
        mean (torch.Tensor): The global mean statistics tensor.
        std (torch.Tensor): The global standard deviation statistics tensor.
        normalization_mode (str): The name of the normalization strategy.
        per_sample_stream_mean (torch.Tensor, optional): Per-sample means for streamfunction.
        per_sample_stream_std (torch.Tensor, optional): Per-sample stds for streamfunction.

    Returns:
        torch.Tensor: The denormalized data.
    """
    # --- Mode 1: Global Normalization on all channels ---
    if normalization_mode == "global":
        # Reshape for broadcasting: (C,) -> (1, 1, C, 1, 1)
        mean_bc = mean.view(1, 1, -1, 1, 1)
        std_bc = std.view(1, 1, -1, 1, 1)
        return data * (std_bc + 1e-8) + mean_bc

    # Build the denormalized tensor channel by channel
    data_denorm = data.clone()

    if normalization_mode == "per_sample":
        # Denormalize vorticity (channel 0) with global stats
        mean_vort = mean[ 0 ].view(1, 1, 1, 1, 1)
        std_vort = std[ 0 ].view(1, 1, 1, 1, 1)
        data_denorm[ :, :, 0:1, :, : ] = data[ :, :, 0:1, :, : ] * (std_vort + 1e-8) + mean_vort

        # Denormalize streamfunction (channel 1) with per-sample stats
        if per_sample_stream_mean is not None:
            s_mean = per_sample_stream_mean.view(-1, 1, 1, 1, 1).to(data.device)
            s_std = per_sample_stream_std.view(-1, 1, 1, 1, 1).to(data.device)
            data_denorm[ :, :, 1:2, :, : ] = data[ :, :, 1:2, :, : ] * s_std + s_mean

    else:
        raise ValueError(f"Unknown normalization_mode: '{normalization_mode}'")

    return data_denorm



def denormalize_input(data, mean, std, normalization_mode,
                per_sample_stream_mean = None, per_sample_stream_std = None):
    """
    Denormalizes input tensor data based on the specified normalization strategy.

    Args:
        data (torch.Tensor): The data to denormalize, shape [ B, C, H, W ].
        mean (torch.Tensor): The global mean statistics tensor.
        std (torch.Tensor): The global standard deviation statistics tensor.
        normalization_mode (str): The name of the normalization strategy.
        per_sample_stream_mean (torch.Tensor, optional): Per-sample means for streamfunction.
        per_sample_stream_std (torch.Tensor, optional): Per-sample stds for streamfunction.

    Returns:
        torch.Tensor: The denormalized data.
    """
    # --- Mode 1: Global Normalization on all channels ---
    if normalization_mode == "global":
        # Reshape for broadcasting: (C,) -> (1, C, 1, 1)
        mean_bc = mean.view(1, -1, 1, 1)
        std_bc = std.view(1, -1, 1, 1)
        return data * (std_bc + 1e-8) + mean_bc

    # Build the denormalized tensor channel by channel
    data_denorm = data.clone()

    if normalization_mode == "per_sample":
        # Denormalize vorticity (channel 0) with global stats
        mean_vort = mean[ 0 ].view(1, 1, 1, 1)
        std_vort = std[ 0 ].view(1, 1, 1, 1)
        data_denorm[ :, 0:1, :, : ] = data[ :, 0:1, :, : ] * (std_vort + 1e-8) + mean_vort

        # Denormalize streamfunction (channel 1) with per-sample stats
        if per_sample_stream_mean is not None:
            s_mean = per_sample_stream_mean.view(-1, 1, 1, 1).to(data.device)
            s_std = per_sample_stream_std.view(-1, 1, 1, 1).to(data.device)
            data_denorm[ :, 1:2, :, : ] = data[ :, 1:2, :, : ] * s_std + s_mean

    else:
        raise ValueError(f"Unknown normalization_mode: '{normalization_mode}'")

    return data_denorm



# ------------------------
# Device
# ------------------------
def set_device():
    """
    Select device for computation and set seeds.
    """
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    return device



# ------------------------
# Load stats and data
# ------------------------
def load_test_data(args, cfg, stats, data_spec: DataSpec):
    """
    Load test dataset and return DataLoader.
    """
    dataset_kwargs = {
        'samples_dir': args.data_folder,
        'BC_data_dir': args.BC_data_dir,
        'initial_vort_path': args.initial_vort_path, 
        'data_spec': data_spec,
        'normalization': cfg.normalization,
        'input_mean': torch.tensor(stats[ 'input_mean' ]),
        'input_std': torch.tensor(stats[ 'input_std' ]),
        'output_mean': torch.tensor(stats[ 'output_mean' ]),
        'output_std': torch.tensor(stats[ 'output_std' ]),
    }

    full_dataset = get_dataset(cfg.dataset, **dataset_kwargs)

    _, _, test_ds = random_split(full_dataset, [ 0.7, 0.2, 0.1 ], generator = torch.Generator().manual_seed(42))

    loader = DataLoader(test_ds, batch_size = args.batch_size)
    print(f"Loaded {len(test_ds)} samples for testing.")
    return loader



# ------------------------
# Load model
# ------------------------
def load_trained_model(args, cfg, data_spec: DataSpec, device):
    """
    Load a trained model from disk.
    """
    model_path = os.path.join(args.experiment_path, "trained_model.pt")
    model = get_model(
        name = "3d_fno",
        data_spec = data_spec,
        modes_x = cfg.modes_x,
        modes_y = cfg.modes_y,
        modes_t = cfg.modes_t,
        width = cfg.width
    )
    model.load_state_dict(torch.load(model_path, map_location = device))
    model.to(device) 
    model.eval()
    print(f"Model loaded from {model_path}")
    return model



# ------------------------
# Evaluation
# ------------------------
def relative_Lp_error(preds, targets):
    """
    Calculates the relative L^1 and L^2 norm errors over the entire dataset. 
    """
    # Flatten all dimensions to treat the dataset as a single vector
    preds_flat = preds.flatten()
    targets_flat = targets.flatten()

    #L1 norm (RMAE)
    l1_err_norm = torch.sum(torch.abs(preds_flat - targets_flat))
    l1_target_norm = torch.sum(torch.abs(targets_flat))

    # L2 norm (RRSE)
    l2_err_norm = torch.linalg.norm(preds_flat - targets_flat)
    l2_target_norm = torch.linalg.norm(targets_flat)

    # Calculate final relative errors
    rel_L1 = l1_err_norm / l1_target_norm
    rel_L2 = l2_err_norm / l2_target_norm

    return rel_L1, rel_L2



def evaluate_model(model, test_loader, input_mean, input_std, output_mean, output_std, device, normalization_mode):
    """
    Evaluate the model on test data and return metrics + predictions.
    """
    all_preds, all_targets, all_indices = [ ], [ ], [ ]
    with torch.no_grad():
        for x, y_true_t1, indices, _, _, s_mean, s_std in tqdm(test_loader, desc = "Evaluating"):
            x, y_true_t1 = x.to(device), y_true_t1.to(device)
            y_pred_t1, _ = model(x)

            x_t0_denorm = denormalize_input(x, input_mean, input_std, normalization_mode, per_sample_stream_mean = s_mean, per_sample_stream_std = s_std).unsqueeze(1)
            y_pred_denorm = denormalize(y_pred_t1, output_mean, output_std, normalization_mode, per_sample_stream_mean = s_mean, per_sample_stream_std = s_std)
            y_true_denorm = denormalize(y_true_t1, output_mean, output_std, normalization_mode, per_sample_stream_mean = s_mean, per_sample_stream_std = s_std)

            y_pred = torch.cat([ x_t0_denorm, y_pred_denorm ], dim = 1)
            y_true = torch.cat([ x_t0_denorm, y_true_denorm ], dim = 1)

            all_preds.append(y_pred.cpu())
            all_targets.append(y_true.cpu())
            all_indices.append(indices.cpu())

    preds = torch.cat(all_preds, dim = 0)
    targets = torch.cat(all_targets, dim = 0)
    original_indices = torch.cat(all_indices, dim = 0)

    # Total (both vorticity and streamfunction) metric
    L1_comb, L2_comb = relative_Lp_error(preds, targets)
    
    # Calculate channel-specific metrics
    vort_preds = preds[:, :, 0, ...]
    vort_targets = targets[:, :, 0, ...]
    stream_preds = preds[:, :, 1, ...]
    stream_targets = targets[:, :, 1, ... ]
    L1_vort, L2_vort = relative_Lp_error(vort_preds, vort_targets)
    L1_stream, L2_stream = relative_Lp_error(stream_preds, stream_targets)

    vort_r2 = r2_score(vort_targets.numpy().flatten(), vort_preds.numpy().flatten())
    stream_r2 = r2_score(stream_targets.numpy().flatten(), stream_preds.numpy().flatten())
    
    metrics = {
        "Relative L1 Error (Combined)": L1_comb.item(),
        "Relative L2 Error (Combined)": L2_comb.item(),
        "Relative L1 Error (Vorticity)": L1_vort.item(),
        "Relative L2 Error (Vorticity)": L2_vort.item(),
        "R^2 (Vorticity)": vort_r2,
        "Relative L1 Error (Streamfunction)": L1_stream.item(),
        "Relative L2 Error (Streamfunction)": L2_stream.item(),
        "R^2 (Streamfunction)": stream_r2,
    }    
    return metrics, preds.numpy(), targets.numpy(), original_indices.numpy()



# ------------------------
# Diagnostics
# ------------------------
def save_plot(data, path, cmap, vmin = None, vmax = None):
    fig, ax = plt.subplots(figsize = (7, 6))
    im = ax.imshow(data, cmap = cmap, vmin = vmin, vmax = vmax)
    ax.set_xticks([ ])
    ax.set_yticks([ ])
    fig.colorbar(im, ax = ax, fraction = 0.046, pad = 0.04)
    fig.tight_layout()
    plt.savefig(path, dpi = 300)
    plt.close(fig)



def save_diagnostics(metrics, preds, targets, args, original_indices):
    """
    Save evaluation metrics and sample comparison plots for both vorticity and streamfunction.
    """
    # Save metrics
    metrics_path = os.path.join(args.diagnostics_dir, "evaluation_metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent = 4)
    print(f"Metrics saved to {metrics_path}")
    wandb.log(metrics)

    num_timesteps = preds.shape[ 1 ]
    num_samples = preds.shape[ 0 ]

    print("Generating and saving diagnostic plots...")
    for i in tqdm(range(num_samples), desc = "Saving sample plots"):
        sample_idx = original_indices[ i ]

        # Create sample directory
        sample_dir = os.path.join(args.diagnostics_dir, f"sample_{sample_idx}")
        vort_dir = os.path.join(sample_dir, "vorticity")
        stream_dir = os.path.join(sample_dir, "streamfunction")
        os.makedirs(vort_dir, exist_ok = True)
        os.makedirs(stream_dir, exist_ok = True)

        for t in range(num_timesteps):

            # Calculate color limits
            vmin_vort = min(targets[ i, t, 0, ... ].min(), preds[ i, t, 0, ... ].min())
            vmax_vort = max(targets[ i, t, 0, ... ].max(), preds[ i, t, 0, ... ].max())
            vmin_stream = min(targets[ i, t, 1, ... ].min(), preds[ i, t, 1, ... ].min())
            vmax_stream = max(targets[ i, t, 1, ... ].max(), preds[ i, t, 1, ... ].max())
            vmax_err_vort = np.abs(targets[ i, t, 0, ... ] - preds[ i, t, 0, ... ]).max()
            vmax_err_stream = np.abs(targets[ i, t, 1, ... ] - preds[ i, t, 1, ... ]).max()

            # --- VORTICITY ---
            true_vort, pred_vort = targets[ i, t, 0, ... ], preds[ i, t, 0, ... ]
            error_vort = np.abs(true_vort - pred_vort)

            save_plot(true_vort, os.path.join(vort_dir, f"sample_{sample_idx}_true_{t}.png"), "berlin", vmin_vort, vmax_vort)
            save_plot(pred_vort, os.path.join(vort_dir, f"sample_{sample_idx}_pred_{t}.png"), "berlin", vmin_vort, vmax_vort)
            save_plot(error_vort, os.path.join(vort_dir, f"sample_{sample_idx}_error_{t}.png"), "afmhot", vmin = 0, vmax = vmax_err_vort)

            # --- STREAMFUNCTION ---
            true_stream, pred_stream = targets[ i, t, 1, ... ], preds[ i, t, 1, ... ]
            error_stream = np.abs(true_stream - pred_stream)

            save_plot(true_stream, os.path.join(stream_dir, f"sample_{sample_idx}_true_{t}.png"), "berlin", vmin_stream, vmax_stream)
            save_plot(pred_stream, os.path.join(stream_dir, f"sample_{sample_idx}_pred_{t}.png"), "berlin", vmin_stream, vmax_stream)
            save_plot(error_stream, os.path.join(stream_dir, f"sample_{sample_idx}_error_{t}.png"), "afmhot", vmin = 0, vmax = vmax_err_stream)



# ------------------------
# Main
# ------------------------
def main():
    """
    Main evaluation function.
    """
    args, cfg = Parse_arguments()
    device = set_device()

    # Load stats & spec
    stats = np.load(os.path.join(args.experiment_path, "normalization_stats.npz"))
    input_mean = torch.tensor(stats[ 'input_mean' ], device = device)
    input_std = torch.tensor(stats[ 'input_std' ], device = device)
    output_mean = torch.tensor(stats[ 'output_mean' ], device = device)
    output_std = torch.tensor(stats[ 'output_std' ], device = device)

    data_spec = autodetect_spec(args.data_folder)
    model_data_spec = DataSpec(
        nx = data_spec.nx, 
        T = data_spec.T - 1, 
        in_channels = data_spec.in_channels, 
        out_channels = data_spec.out_channels,
        dx = 1 / data_spec.nx
    )

    # Load data & model
    test_loader = load_test_data(args, cfg, stats, data_spec)
    model = load_trained_model(args, cfg, model_data_spec, device)

    # Evaluate
    metrics, preds, targets, original_indices = evaluate_model(model, test_loader, input_mean, input_std, output_mean, output_std, device, cfg.normalization)

    # Save diagnostics
    save_diagnostics(metrics, preds, targets, args, original_indices)

    wandb.finish()
    print(f"Evaluation complete. Diagnostics saved to {args.diagnostics_dir}")



if __name__ == "__main__":
    main()