"""Refresh the README from the same data as Maria's banners, without Psi4."""
import json
from pathlib import Path
from textwrap import fill

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src/maria/data"


def render(readme):
    data = json.loads((DATA / "contributors.json").read_text(encoding="utf-8"))
    credits = [
        fill(", ".join(data["contributors"]), width=78),
        "",
        "| Method | Key developers |",
        "| --- | --- |",
    ]
    papers = []
    for method in data["methods"].values():
        title = method["title"]
        developers = ", ".join(method["developers"])
        credits.append(f"| {title} | {developers} |")
        if "citation" in method:
            path = DATA / method["citation"]
            entry = path.read_text(encoding="utf-8").strip()
            papers.append(
                f"<details>\n<summary>{title}</summary>\n\n"
                f"[BibTeX file]({path.relative_to(ROOT).as_posix()})\n\n"
                f"```bibtex\n{entry}\n```\n\n</details>"
            )
    for section, body in (("credits", "\n".join(credits)), ("papers", "\n\n".join(papers))):
        start = f"<!-- {section}-start -->"
        end = f"<!-- {section}-end -->"
        left = readme.index(start) + len(start)
        right = readme.index(end, left)
        readme = readme[:left] + "\n\n" + body + "\n\n" + readme[right:]
    return readme


if __name__ == "__main__":
    path = ROOT / "README.md"
    path.write_text(render(path.read_text(encoding="utf-8")), encoding="utf-8")
