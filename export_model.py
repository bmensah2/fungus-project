"""Copies a trained run into the Fungus App's Models folder (one subfolder per model, holding just model.pt).

    python export_model.py "<run folder>" "<Models folder>" [name]

New runs from the Fungus Training Studio already keep their settings inside model.pt, so for those you can also simply
copy model.pt into a new subfolder of the Models folder.  Older runs need this once (their settings are in config.json).
"""
import sys

from fungus.train.runs import export_model


def main(argv):
    if len(argv) not in (2, 3):
        print(__doc__)
        return 1
    dest = export_model(argv[0], argv[1], argv[2] if len(argv) == 3 else "")
    print(f"Exported to {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
