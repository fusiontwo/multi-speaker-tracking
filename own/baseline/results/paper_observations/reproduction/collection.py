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
        main_count = sum(folder == "figures_main" for folder, *_ in PLATES)
        assert all(row[0] == "figures_main" for row in PLATES[:main_count])
        with pymupdf.open() as main_only:
            main_only.insert_pdf(book, from_page=0, to_page=main_count - 1)
            main_only.set_toc(toc[:main_count])
            main_only.save(
                OUT / "observation_report/main_figures.pdf", garbage=4, deflate=True, no_new_id=True
            )
        book.set_toc(toc)
        book.set_metadata({"title": "Speaker coverage and recovery across six multi-speaker baselines"})
        book.save(OUT / "observation_report/figure_collection.pdf", garbage=4, deflate=True, no_new_id=True)


if __name__ == "__main__":
    main()
