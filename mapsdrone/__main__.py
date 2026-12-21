import sys


def main():
    if len(sys.argv) > 1 and not sys.argv[1].lower().endswith(".mdsproj"):
        from mapsdrone.cli import main as cli_main
        return cli_main(sys.argv[1:])
    from mapsdrone.ui.app import run
    return run()


if __name__ == "__main__":
    sys.exit(main())
