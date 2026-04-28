import torch
import torch.nn as nn
import torch.nn.functional as F
from src.utils import unit_grid, DataSpec



class SpectralConv3D(nn.Module):
    """
    A 3D spectral convolutional layer that performs multiplication in the Fourier domain.
    It does FFT, linear transform, and Inverse FFT.
    """
    def __init__(self, in_channels, out_channels, modes_x, modes_y, modes_t):
        super(SpectralConv3D, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes_x, self.modes_y, self.modes_t = modes_x, modes_y, modes_t # Number of Fourier modes to keep in each dimension

        self.scale = (1 / (in_channels * out_channels))
        # Learnable weights for the Fourier modes
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes_x, self.modes_y, self.modes_t, dtype = torch.cfloat))
        self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes_x, self.modes_y, self.modes_t, dtype = torch.cfloat))
        self.weights3 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes_x, self.modes_y, self.modes_t, dtype = torch.cfloat))
        self.weights4 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes_x, self.modes_y, self.modes_t, dtype = torch.cfloat))
        

    def compl_mult3d(self, input, weights):
        """
        Complex multiplication. input and weights are torch.complex numbers.
        [ batch, in_channel, x, y, t ],  [ in_channel, out_channel, x, y, t ] -> [ batch, out_channel, x, y, t ].
        """
        return torch.einsum("bixyz, ioxyz -> boxyz", input, weights)
    

    def forward(self, x):
        batchsize = x.shape[ 0 ]

        # 1. Compute 3D Fourier transform
        x_ft = torch.fft.rfftn(x, dim = [ -3, -2, -1 ])

        # 2. Multiply relevant Fourier modes with weights
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-3), x.size(-2), x.size(-1) // 2 + 1, dtype = torch.cfloat, device = x.device)
        out_ft[ :, :, :self.modes_x, :self.modes_y, :self.modes_t ] = self.compl_mult3d(x_ft[ :, :, :self.modes_x, :self.modes_y, :self.modes_t ], self.weights1)
        out_ft[ :, :, -self.modes_x:, :self.modes_y, :self.modes_t ] = self.compl_mult3d(x_ft[ :, :, -self.modes_x:, :self.modes_y, :self.modes_t ], self.weights2)
        out_ft[ :, :, :self.modes_x, -self.modes_y:, :self.modes_t ] = self.compl_mult3d(x_ft[ :, :, :self.modes_x, -self.modes_y:, :self.modes_t ], self.weights3)
        out_ft[ :, :, -self.modes_x:, -self.modes_y:, :self.modes_t ] = self.compl_mult3d(x_ft[ :, :, -self.modes_x:, -self.modes_y:, :self.modes_t ], self.weights4)

        # 3. Return to physical space with inverse 3D Fourier transform
        x = torch.fft.irfftn(out_ft, s = (x.size(-3), x.size(-2), x.size(-1)), norm = "forward")

        return x
    


class FNO_3D(nn.Module):
    """
    3D Fourier Neural Operator for mapping Boundary Conditions to spatio-temporal solutions.

    We are getting the FNO model's structure from 'Zongyi Li et al., Fourier Neural Operator for Parametriv Partial Differential Equations', 
    https://github.com/li-Pingan/fourier-neural-operator/blob/main/FNO-torch.1.6/fourier_3d.py.

    However, given the different problem setting (our input is the BC function), we swap the single linear layer for the initial lifting with a small MLP, positive that it will give the model more expressive power
    to map between physical and latent space.
    Instead of ReLU we use GeLU, which has been proven to be better in cases like this one.
    Also added Dropouts to prevent overfitting on training data.
    """
    def __init__(self, data_spec: DataSpec, modes_x: int, modes_y: int, modes_t: int, width: int):
        super().__init__()
        self.data_spec = data_spec
        self.modes_x, self.modes_y, self.modes_t = modes_x, modes_y, modes_t
        self.width = width # Width of the model, i.e. number of channels in hidden layers

        # Input channels = 2 (initial vorticity + lifted BC) + 3 (x, y, t)
        self.fc_in = nn.Sequential(
            nn.Linear(data_spec.in_channels + 3, self.width * 2),
            nn.GELU(),
            nn.Dropout(p = 0.2),
            nn.Linear(self.width * 2, self.width)
        )

        # Fourier layers: global, frequency-domain operators [ Spectral convolution ].
        self.conv0 = SpectralConv3D(self.width, self.width, modes_x, modes_y, modes_t)
        self.conv1 = SpectralConv3D(self.width, self.width, modes_x, modes_y, modes_t)
        self.conv2 = SpectralConv3D(self.width, self.width, modes_x, modes_y, modes_t)
        self.conv3 = SpectralConv3D(self.width, self.width, modes_x, modes_y, modes_t)

        # Local, pointwise convolutional layers: "non-spectral" part of FNO. 1x1x1 convolutions [ linear transformation ].
        self.w0 = nn.Conv3d(self.width, self.width, 1)
        self.w1 = nn.Conv3d(self.width, self.width, 1)
        self.w2 = nn.Conv3d(self.width, self.width, 1)
        self.w3 = nn.Conv3d(self.width, self.width, 1)

        # Normalisation layers
        self.bn0 = torch.nn.BatchNorm3d(self.width)
        self.bn1 = torch.nn.BatchNorm3d(self.width)
        self.bn2 = torch.nn.BatchNorm3d(self.width)
        self.bn3 = torch.nn.BatchNorm3d(self.width)

        # Projection MLP to map back to output dimension
        self.fc_out = nn.Sequential(
            nn.Linear(self.width, 128),
            nn.GELU(),
            # Added Dropout
            nn.Dropout(p = 0.2),
            nn.Linear(128, data_spec.out_channels)
        )
        



    def forward(self, x):
        # x input shape: [ batch_size, in_channels, nx, nx ]
        batch_size = x.shape[ 0 ]

        # Lift input to higher dimension: get coordinate grid and expand input to match time dimension
        coord = unit_grid(batch_size, self.data_spec.nx, self.data_spec.T, x.device) # [ B, 3, nx, nx, T ]
        x = x.unsqueeze(-1).repeat(1, 1, 1, 1, self.data_spec.T) # [ B, C_in, nx, nx, T ]

        # Concatenate lifted BCs and coords
        x = torch.cat((x, coord), dim = 1) # [ B, C_in + 3, nx, nx, T ]

        # Permute for the linear layer
        x = x.permute(0, 2, 3, 4, 1) # [ B, nx, nx, T, C_in + 3 ]
        x = self.fc_in(x)
        x = x.permute(0, 4, 1, 2, 3) # [ B, width, nx, nx, T ]

        # Apply Fourier layers with skip layers and apply GeLU activation
        x1 = self.conv0(x)
        x2 = self.w0(x)
        x = self.bn0(x1 + x2)
        x = F.gelu(x)
        # Added Dropout
        x = nn.Dropout3d(p = 0.1)(x) 

        x1 = self.conv1(x)
        x2 = self.w1(x)
        x = self.bn1(x1 + x2)
        x = F.gelu(x)
        # Added Dropout
        x = nn.Dropout3d(p = 0.1)(x) 

        x1 = self.conv2(x)
        x2 = self.w2(x)
        x = self.bn2(x1 + x2)
        x = F.gelu(x)
        # Added Dropout
        x = nn.Dropout3d(p = 0.1)(x) 

        x1 = self.conv3(x)
        x2 = self.w3(x)
        x = self.bn3(x1 + x2)

        # Project back to output dimension
        x = x.permute(0, 2, 3, 4, 1) # [ B, nx, nx, T, width ]
        x = self.fc_out(x)  # [ B, nx, nx, T, C_out ]

        # Final permutation to match target shape: [ B, T, C_out, nx, nx ]
        return x.permute(0, 3, 4, 1, 2), coord




