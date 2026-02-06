import argparse
from manager import EvolutionManager

def main():
    parser = argparse.ArgumentParser(description="Evolutionary Prompt System")
    parser.add_argument("--prompt", type=str, required=True, help="Initial user prompt")
    args = parser.parse_args()

    manager = EvolutionManager()
    manager.run(args.prompt)

if __name__ == "__main__":
    main()
