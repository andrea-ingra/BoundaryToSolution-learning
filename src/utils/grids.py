import torch



def unit_grid(batch_size: int = 8, nx: int = 64, T: int = 51, device = None) -> torch.Tensor:
    """
    Creates a 3D grid of coordinates normalized to the [0, 1] domain. For (x, y) the coordinates are cell-centered.
    This grid is concatenated to the input to make the model "location-aware".

    Returns:
        A tensor of shape (batch_size, 3, nx, nx, T) representing (x, y, t) coordinates.
    """

    # Cell centers are at (i + 0.5) / nx, for i = 0, ..., nx - 1
    x_coords = (torch.arange(nx, device = device, dtype = torch.float32) + 0.5) / nx
    y_coords = (torch.arange(nx, device = device, dtype = torch.float32) + 0.5) / nx

    t_coords = torch.linspace(0, 1, T, device = device)

    # Create a 3D meshgrid. Shape: (nx, nx, T)
    grid_x, grid_y, grid_t = torch.meshgrid(x_coords, y_coords, t_coords, indexing = "ij")

    coords = torch.stack([ grid_x, grid_y, grid_t ], dim = 0) # Shape: [ 3, nx, nx, T ]

    return coords.unsqueeze(0).repeat(batch_size, 1, 1, 1, 1) # Shape: [ batch_size, 3, nx, nx, T ]

