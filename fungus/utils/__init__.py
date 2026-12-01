"""Small helpers shared by all the Fungus programs: paths, settings, files, console progress."""
import warnings

# PyTorch prints "torch.jit.script is deprecated".  It is a FutureWarning
warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*", category=FutureWarning)
