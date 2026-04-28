from .fno_3d import FNO_3D

def get_model(name, **kwargs):
    if name == "3d_fno":
        return FNO_3D(**kwargs)
    else:
        raise ValueError(f"Unknown model: {name}.")
