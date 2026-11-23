"""Assemble the exact standalone vector pages, without a cover or duplicated captions."""

import pymupdf
from common import OUT
from plates import PLATES


def main():
    with pymupdf.open() as book:
        toc = []
        for folder, name, label, caption in PLATES:
            with pymupdf.open(OUT / folder / (name + ".pdf")) as plate:
                book.insert_pdf(plate)
            toc.append([1, label + " " + caption.split(". ")[0], len(book)])
        book.set_toc(toc)
        book.set_metadata({"title": "Speaker coverage and recovery across six multi-speaker baselines"})
        book.save(OUT / "observation_report/figure_collection.pdf", garbage=4, deflate=True, no_new_id=True)


if __name__ == "__main__":
    main()
