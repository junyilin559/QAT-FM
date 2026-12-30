"""Compile the CUDA KD-tree for this PyTorch environment."""

from qatfm._cuda import load_extension

if __name__ == "__main__":
    load_extension()
    print("CUDA KD-tree ready.")
