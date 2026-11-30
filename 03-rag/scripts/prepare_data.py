import argparse
import csv
import re
from pathlib import Path

from bs4 import BeautifulSoup

from lawrag.config import settings

UI_LINES = {"Вниманию пользователей!", "Для удобства пользования РЦПИ создано", "ОГЛАВЛЕНИЕ", "Оглавление",
            "ПРЕСС-РЕЛИЗ", ".", "Президент", "Республики Казахстан"}
NEW_PARAGRAPH = re.compile(r"^(Статья|Глава|Раздел|Сноска|Примечание|Настоящий|\d+(-\d+)*[.)]|[а-я]\))")


def html_to_text(path: Path) -> str:
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "lxml")
    for tag in soup(("script", "style", "noscript", "nav", "header", "footer", "svg", "form")):
        tag.decompose()
    return soup.get_text("\n", strip=True)


def clean(text: str) -> str:
    start = text.find("Воспользуйтесь вкладкой")
    start = text.find("\n", start) + 1 if start != -1 else 0
    end = text.find("Поиск в тексте")
    lines = [ln.strip() for ln in text[start : end if end != -1 else len(text)].splitlines()]
    paragraphs: list[str] = []
    for line in (ln for ln in lines if ln and ln not in UI_LINES):
        if paragraphs and not NEW_PARAGRAPH.match(line) and not paragraphs[-1].endswith((".", ":", ";", "!", "?")):
            paragraphs[-1] += " " + line
        else:
            paragraphs.append(line)
    return "\n".join(paragraphs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Turn saved adilet.zan.kz pages into clean .txt files")
    parser.add_argument("raw_dir", type=Path, help="folder with the saved .html pages")
    args = parser.parse_args()

    out_dir = settings.data_dir / "laws"
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = sorted(args.raw_dir.glob("*.html"))
    with open(settings.data_dir / "manifest.csv", encoding="utf-8") as f:
        for law in csv.DictReader(f):
            page = next(p for p in pages if law["match"] in p.name)
            text = clean(html_to_text(page))
            (out_dir / f"{law['id']}.txt").write_text(text + "\n", encoding="utf-8")
            n_articles = len(re.findall(r"^Статья \d", text, re.MULTILINE))
            print(f"{law['id']:<18} {len(text):>8,} chars  {n_articles:>4} articles  <- {page.name[:60]}")


if __name__ == "__main__":
    main()
