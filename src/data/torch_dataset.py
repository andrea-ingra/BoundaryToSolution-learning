import os
import re
import numpy as np
import torch
from typing import Optional
from torch.utils.data import Dataset
from src.utils import DataSpec



class Fwd_FNO_Dataset(Dataset):
    """
    Ad hoc PyTorch Dataset class for the forward problem [ initial vorticity, BC coefficients ] --> [ Vorticity, Streamfunction ] (full spatio-temporal solution).
    Class handles:
        1. Loads a fixed initial vorticity field.
        2. Loads per-sample initial streamfunction (time-invariant BC fis embedded in the initial condition).
        4. Stacks initial vorticity and initial streamfunction to form a 2-channel input.
        5. Loads the corresponding simulation sample_i.npz (matched by index) from 'samples_dir' as target.
        6. Applies normalisation to inputs and outputs.

    Notes:
        - Assumes 'samples_dir' and 'BC_data_dir' contain files named 'sample_<i>.npz'.
        - Each .npz in 'samples_dir' must contain arrays "vorticity" and "streamfunction" of length T and size nx*nx per time step (will be reshaped to [ T, nx, nx ]).
        - Each .npz in 'BC_data_dir'must contain an array "streamfunction_t0" of shape [ nx, nx ].
    """
    def __init__(self, samples_dir: str, BC_data_dir: str, initial_vort_path: str, data_spec: DataSpec, normalization: str = "global",
                input_mean: Optional[ torch.Tensor ] = None,
                input_std: Optional[ torch.Tensor ] = None,
                output_mean: Optional[ torch.Tensor ] = None,
                output_std: Optional[ torch.Tensor ] = None):
        """
        Args:
            samples_dir: Folder with 'sample_<i>.npz' files.
            coeffs_file: Numpy .npy/.npz path containing the BC coefficient matrix with rows like [ a0, a11, b11, c11, a12, b12, c12, ..., aNN, bNN, cNN ].
            initial_vorticity_path: Path to the .npy file for the initial vorticity field (t = 0).
            data_spec: DataSpec object.
            normalization: The normalization strategy ('global', 'per_sample').
            input_mean/std:  Optional tensors to normalize the lifted BC grid x.
            output_mean/std: Optional tensors to normalize the targets y.
        """
        self.samples_dir = samples_dir
        self.BC_data_dir = BC_data_dir
        self.data_spec = data_spec
        self.normalization = normalization

        self.input_mean = input_mean
        self.input_std = input_std
        self.output_mean = output_mean
        self.output_std = output_std

        # Load the fixed initial vorticity field
        self.initial_vorticity = torch.from_numpy(np.load(initial_vort_path)).float()
        expected_shape = (data_spec.nx, data_spec.nx)
        assert self.initial_vorticity.shape == expected_shape, f"Initial vorticity shape mismatch. Expected {expected_shape}, got {self.initial_vorticity.shape}"

        # Build list of all sample_i.npz files
        self.file_list = sorted([ file for file in os.listdir(samples_dir) if file.startswith("sample_") and file.endswith(".npz") ], key=lambda f: int(re.search(r"sample_(\d+)", f).group(1)))
        self.num_samples = len(self.file_list)

        # Verify that initial streamfunction directory has same files
        streamfunction_files = sorted([ file for file in os.listdir(BC_data_dir) if file.startswith("sample_") and file.endswith(".npz") ], key = lambda f: int(re.search(r"sample_(\d+)", f).group(1)))

        # Verify that all expected files are present
        assert all(f in streamfunction_files for f in self.file_list), "Missing expected files in psi directory."



    @staticmethod
    def idx(n: int, k: int, N: int = 3) -> int:
        """
        Flat index into [ a_nk, b_nk, c_nk ] triplets following the packing convention.
        """
        return 1 + 3 * ((n - 1) * N + (k - 1))
    

    
    def __len__(self):
        """
        Returns the total number of samples in the dataset.
        """
        return self.num_samples
        

    def __getitem__(self, idx: int):
        """
        Load one training sample.

        Steps:
            1. Load the per-sample initial streamfunction from 'BC_data_dir'.
            2. Combine it with the shared initial vorticity field to create the 2-channel input 'x'.
            3. Load the corresponding full simulation 'sample_idx.npz' (vorticity and streamfunction time-series).
            4. Stack the full simulation data to create the target tensor 'y'.
            5. Optionally normalize 'x' and/or 'y'.

        Args:
            idx: Integer index (0 ≤ idx < len(self)).

        Returns:
            x: torch.FloatTensor, shape [ 2, nx, nx ]
               Input tensor with channels:
               x[ 0, :, : ] = initial vorticity
               x[ 1, :, : ] = initial streamfunction
            y: torch.FloatTensor, shape [ T - 1, 2, nx, nx ]
               Target tensor with channels:
                y[ :, 0, ... ] = vorticity 
                y[ :, 1, ... ] = streamfunction 
            original_index: The original sample index parsed from the filename.
            stream_mean (torch.Tensor): Per-sample mean (or dummy value)
            stream_std (torch.Tensor): Per-sample std (or dummy value)
        """
        file_name = self.file_list[ idx ]
        original_idx = int(re.search(r"sample_(\d+)", file_name).group(1))

        # --- Input channels ---            
        # Channel 0: Initial vorticity (same for all samples)
        init_vort = self.initial_vorticity.unsqueeze(0)
        # Channel 1: initial streamfunction (different for all samples)
        init_stream_path = os.path.join(self.BC_data_dir, file_name)
        with np.load(init_stream_path) as data:
            init_stream = torch.from_numpy(data[ "streamfunction_t0" ]).float().unsqueeze(0)
        x = torch.cat([ init_vort, init_stream ], dim = 0) # Shape: [ 2, nx, nx ]

        # --- Output channels ---
        file_path = os.path.join(self.samples_dir, file_name)
        data = np.load(file_path)
        vorticity = data[ "vorticity" ].reshape(self.data_spec.T, self.data_spec.nx, self.data_spec.nx) # Assumed shape: [ T, nx * nx ]
        streamfunction = data[ "streamfunction" ].reshape(self.data_spec.T, self.data_spec.nx, self.data_spec.nx) # Assumed shape: [ T, nx * nx ]
    
        y_full = torch.from_numpy(np.stack([ vorticity, streamfunction ], axis = 1)).float() # [ T, 2, nx, nx ]
        y = y_full[ 1:, ... ] # Shape: [ T - 1, 2, nx, nx ] -> the input is the solution at step t  = 0.

        # --- Apply normalisation ---
        vort_mean, vort_std, stream_mean, stream_std = torch.tensor(0.0), torch.tensor(1.0), torch.tensor(0.0), torch.tensor(1.0)

        if self.normalization == "global":
            if self.input_mean is not None and self.input_std is not None:
                mean = self.input_mean.view(self.data_spec.in_channels, 1, 1)
                std = self.input_std.view(self.data_spec.in_channels, 1, 1)
                x = (x - mean) / (std + 1e-8)   # Making sure no division by zero occurs
            if self.output_mean is not None and self.output_std is not None:
                mean = self.output_mean.view(1, self.data_spec.out_channels, 1, 1)
                std = self.output_std.view(1, self.data_spec.out_channels, 1, 1)
                y = (y - mean) / (std + 1e-8) # Making sure no division by zero occurs

        elif self.normalization == "per_sample":
            # Calculate per-sample stats for input streamfunction (channel 1)
            stream_mean = x[ 1, :, : ].mean()
            stream_std = x[ 1, :, : ].std().clamp(min = 1e-8)

            # Normalize input 'x'
            if self.input_mean is not None and self.input_std is not None:
                # Channel 0 (vorticity) with global stats
                vort_mean_in = self.input_mean[ 0 ]
                vort_std_in = self.input_std[ 0 ]
                x[ 0, :, : ] = (x[ 0, :, : ] - vort_mean_in) / (vort_std_in + 1e-8)
            # Channel 1 (streamfunction) with per-sample stats
            x[ 1, :, : ] = (x[ 1, :, : ] - stream_mean) / stream_std
            
            # Normalize output 'y'
            if self.output_mean is not None and self.output_std is not None:
                # Channel 0 (vorticity) with global stats
                vort_mean_out = self.output_mean[ 0 ]
                vort_std_out = self.output_std[ 0 ]
                y[ :, 0, :, : ] = (y[ :, 0, :, : ] - vort_mean_out) / (vort_std_out + 1e-8)
            # Channel 1 (streamfunction) with the same per-sample stats from input
            y[ :, 1, :, : ] = (y[ :, 1, :, : ] - stream_mean) / stream_std
        
        return x, y, original_idx, vort_mean, vort_std, stream_mean, stream_std

