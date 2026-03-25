import numpy as np
from scipy import io
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', type=str, default = "signal.npy")
    args = parser.parse_args()
    print(args.file)

    data=np.load(args.file)
    io.savemat(f"{args.file[:-4]}.mat",{"sig":data})