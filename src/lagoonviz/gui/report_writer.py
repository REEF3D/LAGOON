# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A case's report as a Word or PDF file. The PDF is laid out by Qt.

lagoon-report ~/runs/flume                  # flume-report.docx in the case folder
lagoon-report ~/runs/flume report.pdf --files
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from lagoonviz.core.report import Block, Heading, Parts, case_blocks, write_docx
from lagoonviz.render.report import report_figures, to_html, water_of

FORMATS = (".docx", ".pdf")


def write_report(
    folder: str | Path,
    path: str | Path,
    parts: Parts | None = None,
    title: str = "",
    progress=None,
) -> Path:
    """The report of a case in a file: .docx or .pdf by its name. ``progress(done of 1,
    text)`` while outputs are read for the discharge and the flooded land."""
    path = Path(path).expanduser()
    if path.suffix.lower() not in FORMATS:
        raise ValueError(f"{path.name}: a report is a .docx or a .pdf")
    with tempfile.TemporaryDirectory(prefix="lagoon-report-") as place:
        figures = report_figures(folder, place, parts)
        water, drawn = water_of(Path(folder).expanduser(), place, parts, progress)
        blocks = case_blocks(folder, parts, title, figures + drawn, water)
        path.parent.mkdir(parents=True, exist_ok=True)
        return (
            write_docx(blocks, path) if path.suffix.lower() == ".docx" else write_pdf(blocks, path)
        )


def write_pdf(blocks: list[Block], path: str | Path) -> Path:
    """The blocks as a PDF (A4), laid out by Qt."""
    from PySide6.QtCore import QMarginsF, QRectF, QSizeF, Qt
    from PySide6.QtGui import (
        QFont,
        QGuiApplication,
        QPageLayout,
        QPageSize,
        QPainter,
        QPdfWriter,
        QTextDocument,
    )

    app = QGuiApplication.instance()
    if app is None:  # a script: Qt's fonts need an application
        app = QGuiApplication(["lagoon-report", "-platform", "offscreen"])
    path = Path(path).expanduser()
    new = path.with_name(f".{path.name}.new")
    writer = QPdfWriter(str(new))
    writer.setPageSize(QPageSize(QPageSize.A4))
    writer.setPageMargins(QMarginsF(20, 18, 20, 18), QPageLayout.Millimeter)
    writer.setResolution(300)
    writer.setTitle(next((b.text for b in blocks if isinstance(b, Heading)), path.stem))
    # laid out in points, then drawn at the writer's resolution
    scale = 300.0 / 72.0
    page = QSizeF(writer.width() / scale, writer.height() / scale - 16.0)
    document = QTextDocument()
    document.setDocumentMargin(0.0)
    document.setPageSize(page)
    document.setHtml(to_html(blocks, page.width()))
    painter = QPainter(writer)
    if not painter.isActive():
        raise OSError(f"{path} cannot be written")
    count = document.pageCount()
    small = QFont(document.defaultFont())
    small.setPixelSize(round(7.5 * scale))
    painter.setFont(small)
    for number in range(count):
        if number:
            writer.newPage()
        painter.save()
        painter.scale(scale, scale)
        painter.translate(0.0, -number * page.height())
        document.drawContents(
            painter, QRectF(0.0, number * page.height(), page.width(), page.height())
        )
        painter.restore()
        painter.save()
        painter.setPen(Qt.gray)
        foot = QRectF(0.0, writer.height() - 14.0 * scale, writer.width(), 14.0 * scale)
        painter.drawText(foot, Qt.AlignRight | Qt.AlignBottom, f"{number + 1} / {count}")
        painter.restore()
    painter.end()
    new.replace(path)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lagoon-report", description="A case as a report.")
    parser.add_argument("case", help="the case folder")
    parser.add_argument("output", nargs="?", help="report.docx or report.pdf")
    parser.add_argument("--title", default="", help="instead of the folder's name")
    parser.add_argument("--files", action="store_true", help="with the input files at the end")
    parser.add_argument(
        "--no-water",
        action="store_true",
        help="without discharge, water balance and flooded land (they may take a while)",
    )
    given = parser.parse_args(argv)
    folder = Path(given.case).expanduser()
    path = Path(given.output) if given.output else folder / f"{folder.resolve().name}-report.docx"
    try:
        print(
            write_report(
                folder, path, Parts(files=given.files, water=not given.no_water), given.title
            )
        )
    except (OSError, ValueError) as error:
        print(f"lagoon-report: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
