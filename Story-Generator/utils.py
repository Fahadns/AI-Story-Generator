import torch


def get_device():

    if torch.cuda.is_available():

        print("=" * 50)
        print("CUDA Available : YES")
        print("GPU :", torch.cuda.get_device_name(0))
        print("Torch :", torch.__version__)
        print("=" * 50)

        return torch.device("cuda")

    print("=" * 50)
    print("CUDA Available : NO")
    print("=" * 50)

    return torch.device("cpu")