"""Extract windowed features for every configured signal into data/csvs/."""

import argparse

from stress_detection.features import EXTRACTORS, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--signals",
        nargs="+",
        choices=list(EXTRACTORS),
        default=config.SIGNALS,
        help="signals to process (default: %(default)s)",
    )
    args = parser.parse_args()

    for name in EXTRACTORS:
        if name in args.signals:
            EXTRACTORS[name](
                config.SECTIONS,
                config.WINDOW_SIZE,
                config.WINDOW_SHIFT,
                labels_precision=config.LABELS_PRECISION,
            ).start()


if __name__ == "__main__":
    main()
