from .torch_dataset import Fwd_FNO_Dataset 

def get_dataset(name, **kwargs):
    if name == "FNO_dataset":
        return Fwd_FNO_Dataset(**kwargs)
    else:
        raise ValueError(f"Unknown Dataset: {name}.")