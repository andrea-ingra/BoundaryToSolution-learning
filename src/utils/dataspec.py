import os
import numpy as np
from dataclasses import dataclass



@dataclass(frozen = True)
class DataSpec:
    """
    A dataclass to hold the physical specifications of the dataset.
    """
    nx: int = 64 # Number of grid points in x and y
    T: int = 51 # Number of time steps
    in_channels: int = 2 # Input channels: fwd problem -> [ \omega(t = 0), Streamfunction BC ], inverse problem -> [ vorticity, streamfunction ]
    out_channels: int = 2 # Output channels (e.g., vorticity and streamfunction)
    dx: float = 1.0 / nx # Grid spacing

def autodetect_spec(samples_dir: str, fallback: DataSpec = DataSpec()) -> DataSpec:
    """
    Automatically detects the spatial (nx) and temporal (T) dimensions from a sample file in the dataset directory. 
    """
    sample_file = next((os.path.join(samples_dir, f) for f in os.listdir(samples_dir) if f.startswith("sample_") and f.endswith(".npz")), None)

    if sample_file is None:
        print(f"Warning: no sample files found in {samples_dir}. Using fallback spec.")
        return fallback
    
    with np.load(sample_file) as data:
        # Assumed shape for vorticity/streamfunction is [ T, nx*nx ]
        if "vorticity" not in data:
            print(f"Warning: 'vorticity' key not in {sample_file}. Using fallback spec.")
            return fallback
            
        T, nx_squared = data[ "vorticity" ].shape
        nx = int(np.sqrt(nx_squared))
        
        if nx * nx != nx_squared:
            print(f"Warning: Could not determine square grid size from shape {data[ 'vorticity' ].shape}. Using fallback.")
            return fallback
            
    return DataSpec(nx = nx, T = T, in_channels = fallback.in_channels, out_channels = fallback.out_channels, dx = 1.0 / nx)