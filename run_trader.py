#!/usr/bin/env python3
import argparse
from orchestrator import Orchestrator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', default='config.yaml')
    args = parser.parse_args()

    orch = Orchestrator(args.config)
    orch.run()


if __name__ == '__main__':
    main()