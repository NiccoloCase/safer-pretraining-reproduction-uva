import sys
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))


def main():
    parser = argparse.ArgumentParser(
        description="[Re] Towards Safer Pretraining"
    )
    parser.add_argument(
        "command",
        choices=["ttp"],
        help="Task to run"
    )

    args = parser.parse_args()

    if args.command == "ttp":
        from TTP.ttp import main as ttp_main
        ttp_main()



if __name__ == "__main__":
    main()
