import sys
import chess
import pandas
import numpy
import sklearn
import matplotlib
import jupyter
import tqdm
import torch

print("=== VERIFICATION SUMMARY ===")
print("EXECUTABLE:", sys.executable)
print("PYTHON_VERSION:", sys.version.split()[0])
print("TORCH_VERSION:", torch.__version__)
print("CHESS_VERSION:", chess.__version__)
print("PANDAS_VERSION:", pandas.__version__)
print("NUMPY_VERSION:", numpy.__version__)
print("SKLEARN_VERSION:", sklearn.__version__)
print("MATPLOTLIB_VERSION:", matplotlib.__version__)
print("JUPYTER_PACKAGE: OK")
print("TQDM_VERSION:", tqdm.__version__)
print("TORCH_TENSOR_EVAL:", (torch.tensor([1, 2, 3]) * 2).tolist())
