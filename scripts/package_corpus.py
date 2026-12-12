import json
import argparse
from pathlib import Path
from collections.abc import Sequence


def package_directory(input_dir: Path) -> list[dict[str, str]]:
    """Convert .md and .txt files in a directory into rag-bench corpus.json records."""
    docs: list[dict[str, str]] = []
    for path in sorted(input_dir.rglob("*")):
        if path.suffix.lower() in {".md", ".txt"} and path.is_file():
            docs.append(
                {
                    "id": path.stem,
                    "title": path.stem.replace("-", " ").title(),
                    "text": path.read_text(encoding="utf-8").strip(),
                }
            )
    return docs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Package .md/.txt files to corpus.json"
    )
    parser.add_argument("input_dir", type=Path, help="Directory of text/markdown files")
    parser.add_argument("-o", "--output", type=Path, default=Path("corpus.json"))
    args = parser.parse_args(argv)

    docs = package_directory(args.input_dir)
    args.output.write_text(json.dumps(docs, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
