# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A case as a report: what it is, how it is set up, what the check says, how the run
went and what came out (no Qt, no plotting).

:func:`case_blocks` collects it as blocks, headings, paragraphs, tables and figures;
the figures are drawn by :mod:`lagoonviz.render.report`; the GUI writes the PDF.
:func:`write_docx` writes the blocks as a Word file with Word's own heading, caption and
table styles, so that it takes on the look of the document it is pasted into.
"""

from __future__ import annotations

import datetime
import math
import struct
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape

from lagoonviz.core.data.controlfile import CONTROL, CTRL, Catalog, ControlFile
from lagoonviz.core.data.setup import read_setup
from lagoonviz.core.run_monitor import duration


# ======================================================================== the blocks
@dataclass
class Heading:
    text: str
    level: int = 1


@dataclass
class Paragraph:
    text: str
    #: "", "note" (small and grey), "code" (a file's text, line by line)
    style: str = ""


@dataclass
class Table:
    rows: list[tuple[str, ...]]
    #: the names of the columns; empty: two columns, name and value
    head: tuple[str, ...] = ()
    caption: str = ""


@dataclass
class Figure:
    """A picture (PNG) and its caption."""

    image: Path
    caption: str = ""
    width_mm: float = 160.0


Block = Heading | Paragraph | Table | Figure


@dataclass
class Parts:
    """What a report has in it."""

    sketch: bool = True
    settings: bool = True
    check: bool = True
    results: bool = True
    #: the input files as they are, at the end
    files: bool = False
    #: pictures of the 3D view: (PNG file, caption)
    views: list[tuple[Path, str]] = field(default_factory=list)
    #: with the results: discharge, water balance and flooded land
    water: bool = True


# ======================================================================== the content
def _value_words(catalog: Catalog, code: str, values: list[str], words) -> str:
    """A command's values as they are read: "H 0.1 m, T 2 s", or an option's words."""
    info = catalog.get(code)
    if info is not None and info.options and len(values) == 1 and values[0] in info.options:
        said = info.options[values[0]].split(":")[0].split(";")[0].strip(" *")
        if said.upper() in ("ON", "OFF"):
            return said.lower()
        return f"{said} ({values[0]})" if len(said) < 90 else values[0]
    parts = []
    for k, value in enumerate(values):
        name = words.name(k) if words is not None and len(values) > 1 else ""
        unit = words.unit(k) if words is not None else ""
        parts.append(" ".join(p for p in (name, value, unit) if p))
    return ", ".join(parts)


def settings_tables(folder: str | Path) -> list[tuple[str, list[tuple[str, str, str]]]]:
    """The settings of a case's files in plain words, by the areas of the Guided set-up:
    (area, [(setting, value, command)]). Those that do not count in this case are left
    out."""
    from lagoonviz.core.data.gui_schema import GuiSchema
    from lagoonviz.core.data.plain import counts, plain

    folder = Path(folder)
    setup = read_setup(folder)
    files = {CTRL: setup.ctrl, CONTROL: setup.control}
    catalogs = {CTRL: Catalog.load("reef3d"), CONTROL: Catalog.load("divemesh")}
    schema = GuiSchema.load()
    out: list[tuple[str, list[tuple[str, str, str]]]] = []
    seen: set[tuple[str, str]] = set()
    for node in schema.walk():
        rows = []
        for entry in schema.given(node.id, files):
            file = files[entry.file]
            if (
                not file
                or entry.key in seen
                or not counts(entry.file, entry.code, files, setup.solver)
            ):
                continue
            seen.add(entry.key)
            if entry.key == (CONTROL, "M 10") and "M 10" in setup.ctrl:
                continue  # (the same in both)
            words = plain(entry.file, entry.code)
            info = catalogs[entry.file].get(entry.code)
            label = words.label if words else (info.title if info and info.title else entry.code)
            lines = file.entries(entry.code)
            for number, line in enumerate(lines[:12]):
                text = _value_words(catalogs[entry.file], entry.code, line.values, words)
                name = f"{label} {number + 1}" if len(lines) > 1 else label
                code = entry.code if entry.file == CTRL else f"{entry.code} (control.txt)"
                rows.append((name, text, code))
            if len(lines) > 12:
                rows.append((f"{label}: {len(lines) - 12} more", "", entry.code))
        if rows:
            title = schema.title_path(node.id).split(" › ")[0].lstrip("0123456789 ")
            if out and out[-1][0] == title:
                out[-1][1].extend(rows)
            else:
                out.append((title, rows))
    return out


def run_facts(folder: str | Path) -> list[tuple[str, str]]:
    """How the latest run in a folder went; empty when there was none."""
    from lagoonviz.core.run_monitor import run_status
    from lagoonviz.core.validation import reef3d_version

    folder = Path(folder)
    setup = read_setup(folder)
    try:
        status = run_status(folder, setup.solver)
    except (OSError, ValueError):
        return []
    ended = folder / "LAGOON_Run" / "exit"
    if status.state == "no run" and not ended.is_file():
        return []
    facts = []
    version = reef3d_version(folder)
    if version:
        facts.append(("REEF3D", version))
    if status.started is not None:
        facts.append(("Started", f"{status.started:%Y-%m-%d %H:%M}"))
    if status.state != "no run":
        more = f": {status.ended}" if status.ended and status.ended != status.state else ""
        facts.append(("State", status.state + more))
    if status.time is not None:
        text = f"{status.time:.5g} s"
        if status.end_time is not None and status.end_time < 1e8:
            text += f" of {status.end_time:g} s"
        facts.append(("Simulated", text))
    if status.iteration is not None:
        facts.append(("Time steps", f"{status.iteration:,}"))
    ranks = setup.ctrl.int("M 10", 1) if setup.ctrl else 1
    seconds = status.elapsed
    try:
        begin = (folder / "LAGOON_Run" / "run.sh").stat().st_mtime
        seconds = max(ended.stat().st_mtime - begin, 0.0)
    except OSError:
        pass
    if seconds:
        on = f"on {ranks} processes" if ranks > 1 else "on one process"
        facts.append(("Computing time", f"{duration(seconds)} {on}"))
    facts += [("Warning", text) for text in status.warnings]
    return facts


def _of_water(number) -> bool:
    """Whether :func:`water_blocks` shows it."""
    return number.source == "flood" or number.column in ("Q", "volume")


def result_rows(folder: str | Path) -> list[tuple[str, str]]:
    """The numbers a campaign's table would start with, of one run."""
    from lagoonviz.core.campaign_results import Window, single_run_numbers

    rows = []
    for number, value, unit, _why in single_run_numbers(folder, Window()):
        if math.isfinite(value) and not _of_water(number):
            rows.append((number.label, f"{value:.4g} {unit}".strip()))
    return rows


def water_blocks(found) -> list[Block]:
    """The discharges, the balances and the flooded land (``flows`` and ``flood`` of
    :mod:`lagoonviz.core.flood`) as tables."""
    lines = [f for f in found.flows if f["kind"] == "discharge"]
    areas = [f for f in found.flows if f["kind"] == "balance"]
    if not lines and not areas and not found.flood:
        return []

    from lagoonviz.core.flood import said as number

    def said(value, unit: str) -> str:
        text = number(value)
        return text if text == "–" else f"{text} {unit}"

    out: list[Block] = [Heading("Discharge and flood", 2)]
    if lines:
        rows = [
            (f["name"], said(f["highest"], "m³/s"), said(f["time"], "s"), said(f["last"], "m³/s"),
             said(f["volume"], "m³"))
            for f in lines
        ]  # fmt: skip
        out.append(Table(rows, ("Line", "Highest discharge", "At", "At the end", "Volume")))
    if areas:
        rows = [
            (f["name"], *(said(f[k], "m³") for k in ("inflow", "stored", "unaccounted")))
            for f in areas
        ]
        out.append(Table(rows, ("Area", "Net inflow", "Change of storage", "Unaccounted")))
    notes = [f"{f['name']}: {note}" for f in found.flows for note in f.get("notes", [])]
    land = found.flood
    if land:
        rows = [("Flooded land", said(land.get("area"), "m²"))]
        if land.get("area"):
            rows += [
                ("Greatest depth on it", said(land.get("depth"), "m")),
                ("Highest speed on it", said(land.get("speed"), "m/s")),
            ]
        rows.append(
            ("Largest area under water",
             f"{said(land.get('water'), 'm²')} at {said(land.get('water_time'), 's')}")
        )  # fmt: skip
        out.append(Table(rows))
        notes.append(
            "Flooded land: dry at the first output, under more than "
            f"{said(land.get('wet_from'), 'm')} of water at a later one"
        )
        notes += land.get("notes", [])
    out += [Paragraph(f"{note}.", "note") for note in notes]
    return out


def case_blocks(
    folder: str | Path,
    parts: Parts | None = None,
    title: str = "",
    figures: list[tuple[str, Path, str]] | None = None,
    water=None,
) -> list[Block]:
    """The report of a case. ``figures``: (section, PNG, caption) drawn for it, section
    "sketch", "results" or "water"; ``water``: its discharge and flood
    (:func:`water_blocks`)."""
    from lagoonviz import __version__
    from lagoonviz.core.campaigns import case_scenario
    from lagoonviz.core.input_check import check_case

    folder = Path(folder).expanduser().resolve()
    parts = parts or Parts()
    figures = figures or []
    if not (folder / CTRL).is_file() and not (folder / CONTROL).is_file():
        raise FileNotFoundError(f"{folder} has no ctrl.txt and no control.txt")
    setup = read_setup(folder)
    out: list[Block] = [Heading(title or folder.name, 0)]
    today = datetime.date.today()
    out.append(
        Paragraph(
            f"REEF3D::{setup.solver or 'CFD'} case {folder.name}, report made by LAGOON "
            f"{__version__} on {today.day} {today:%B %Y}",
            "note",
        )
    )
    # ---- what it is
    out.append(Heading("The case"))
    try:
        scenario = case_scenario(folder) if (folder / CTRL).is_file() else None
    except (OSError, ValueError):
        scenario = None
    if scenario is not None:
        out.append(Paragraph(f"{scenario.title}. {scenario.description}"))
        out.append(Table([(n, t) for n, t in scenario.facts() if n != "Run time"]))
    else:
        out.append(Table([(n, t) for n, t in setup.facts()]))
    out += [Figure(image, text) for section, image, text in figures if section == "sketch"]
    out += [Figure(Path(image), text) for image, text in parts.views]
    # ---- how it is set up
    if parts.settings:
        tables = settings_tables(folder)
        if tables:
            out.append(Heading("Set-up"))
            for area, rows in tables:
                out.append(Heading(area, 2))
                out.append(Table(list(rows), ("Setting", "Value", "Command")))
    # ---- what the check says
    if parts.check:
        report = check_case(folder)
        out.append(Heading("Check of the input"))
        if report.facts:
            out.append(Table([(n, t) for n, t in report.facts]))
        if report.problems:
            rows = [(p.level, p.where, p.message) for p in report.problems]
            out.append(Table(rows, ("", "Where", "What")))
        else:
            out.append(Paragraph("The check found nothing."))
    # ---- what came out
    if parts.results:
        facts = run_facts(folder)
        rows = result_rows(folder)
        drawn = [Figure(image, text) for section, image, text in figures if section == "results"]
        flows = water_blocks(water) if water is not None else []
        flows += [Figure(image, text) for section, image, text in figures if section == "water"]
        if facts or rows or drawn or flows:
            out.append(Heading("Results"))
            if facts:
                out += [Heading("The run", 2), Table(facts)]
            if rows:
                out += [
                    Heading("Numbers", 2),
                    Table(rows),
                    Paragraph(
                        "Of the settled part of the run: the last eight periods of regular "
                        "waves, all but the first quarter of irregular ones, else the whole run.",
                        "note",
                    ),
                ]
            out += drawn + flows
        else:
            out += [Heading("Results"), Paragraph("The case has not run yet.")]
    if parts.files:
        for name in (CONTROL, CTRL):
            if (folder / name).is_file():
                text = ControlFile.read(folder / name).text().rstrip("\n")
                out += [Heading(name), Paragraph(text, "code")]
    return out


# ======================================================================== Word
_NS = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"'
)
_XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
#: A4 with margins of 25 mm, in twentieths of a point
_PAGE, _MARGIN = (11906, 16838), 1417
_TEXT_WIDTH = _PAGE[0] - 2 * _MARGIN
EMU_PER_MM = 36000


def png_size(path: Path) -> tuple[int, int]:
    """Width and height of a PNG in pixels."""
    head = path.read_bytes()[:24]
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path.name} is no PNG")
    return struct.unpack(">II", head[16:24])


def _style(name: str, kind: str, label: str, based: str, paragraph: str, run: str) -> str:
    on = f'<w:basedOn w:val="{based}"/>' if based else ""
    default = ' w:default="1"' if name == "Normal" else ""
    return (
        f'<w:style w:type="{kind}" w:styleId="{name}"{default}>'
        f'<w:name w:val="{label}"/>{on}<w:qFormat/>'
        f"<w:pPr>{paragraph}</w:pPr><w:rPr>{run}</w:rPr></w:style>"
    )


def _styles() -> str:
    def size(points: float) -> str:
        return f'<w:sz w:val="{round(2 * points)}"/><w:szCs w:val="{round(2 * points)}"/>'

    def space(before: float, after: float) -> str:
        return f'<w:spacing w:before="{round(20 * before)}" w:after="{round(20 * after)}"/>'

    dark, grey = '<w:color w:val="1F3A5F"/>', '<w:color w:val="666666"/>'
    keep = "<w:keepNext/>"
    fonts = '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
    code = '<w:rFonts w:ascii="Menlo" w:hAnsi="Menlo" w:cs="Courier New"/>'

    def level(n: int) -> str:
        return f'<w:outlineLvl w:val="{n}"/>'

    styles = [
        _style("Normal", "paragraph", "Normal", "", space(0, 6), fonts + size(10.5)),
        _style("Title", "paragraph", "Title", "Normal", space(0, 4), "<w:b/>" + dark + size(22)),
        _style("Heading1", "paragraph", "heading 1", "Normal", keep + space(18, 6) + level(0),
               "<w:b/>" + dark + size(15)),
        _style("Heading2", "paragraph", "heading 2", "Normal", keep + space(12, 4) + level(1),
               "<w:b/>" + dark + size(11.5)),
        _style("Caption", "paragraph", "caption", "Normal", space(3, 12), grey + size(9)),
        _style("Note", "paragraph", "Note", "Normal", space(0, 8), grey + size(9)),
        _style("Code", "paragraph", "Code", "Normal", space(0, 0), code + size(7.5)),
        _style("Cell", "paragraph", "Cell", "Normal", space(2, 2), size(9.5)),
    ]  # fmt: skip
    border = "".join(
        f'<w:{side} w:val="single" w:sz="4" w:space="0" w:color="BFC7D1"/>'
        for side in ("top", "bottom", "insideH")
    )
    styles.append(
        '<w:style w:type="table" w:styleId="ReportTable"><w:name w:val="Report Table"/>'
        f"<w:tblPr><w:tblBorders>{border}</w:tblBorders>"
        '<w:tblCellMar><w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/>'
        "</w:tblCellMar></w:tblPr></w:style>"
    )
    return f"{_XML}<w:styles {_NS}>{''.join(styles)}</w:styles>"


def _text(text: str, run: str = "") -> str:
    clean = "".join(c for c in text if c in "\t\n" or ord(c) >= 32)
    lines = clean.split("\n")
    parts = [f'<w:t xml:space="preserve">{escape(line)}</w:t>' for line in lines]
    return f"<w:r><w:rPr>{run}</w:rPr>{'<w:br/>'.join(parts)}</w:r>"


def _paragraph(text: str, style: str = "", run: str = "", extra: str = "") -> str:
    named = f'<w:pStyle w:val="{style}"/>' if style else ""
    return f"<w:p><w:pPr>{named}{extra}</w:pPr>{_text(text, run)}</w:p>"


def column_shares(table: Table) -> list[float]:
    """The columns' shares of the width, by their longest texts, none below an eighth."""
    count = max(len(r) for r in table.rows)
    longest = [
        max(min(len(str(r[k])) if k < len(r) else 0, 60) for r in [*table.rows, table.head])
        for k in range(count)
    ]
    share = [max(n, 6) for n in longest]
    parts = [max(n / sum(share), 0.12) for n in share]
    return [p / sum(parts) for p in parts]


def _docx_table(table: Table) -> str:
    widths = [round(_TEXT_WIDTH * share) for share in column_shares(table)]

    def row(cells, head: bool = False) -> str:
        out = []
        for k, width in enumerate(widths):
            text = str(cells[k]) if k < len(cells) else ""
            run = (
                "<w:b/>"
                if head
                else '<w:color w:val="555555"/>'
                if k == 0 and not table.head
                else ""
            )
            shade = '<w:shd w:val="clear" w:color="auto" w:fill="EEF2F7"/>' if head else ""
            out.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/>{shade}</w:tcPr>'
                f"{_paragraph(text, 'Cell', run)}</w:tc>"
            )
        repeat = "<w:tblHeader/>" if head else ""
        return f"<w:tr><w:trPr><w:cantSplit/>{repeat}</w:trPr>{''.join(out)}</w:tr>"

    rows = [row(table.head, True)] if table.head else []
    rows += [row(r) for r in table.rows]
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    return (
        '<w:tbl><w:tblPr><w:tblStyle w:val="ReportTable"/>'
        f'<w:tblW w:w="{sum(widths)}" w:type="dxa"/><w:tblLayout w:type="fixed"/></w:tblPr>'
        f"<w:tblGrid>{grid}</w:tblGrid>{''.join(rows)}</w:tbl>"
        + (_paragraph(table.caption, "Caption") if table.caption else _paragraph("", "Note"))
    )


def _docx_figure(figure: Figure, number: int) -> str:
    width, height = png_size(figure.image)
    wide = min(figure.width_mm, _TEXT_WIDTH / 1440 * 25.4)
    tall = wide * height / width
    if tall > 200.0:
        wide, tall = wide * 200.0 / tall, 200.0
    cx, cy = round(wide * EMU_PER_MM), round(tall * EMU_PER_MM)
    name = escape(figure.caption or figure.image.name, {'"': "&quot;"})
    return (
        "<w:p><w:pPr><w:keepNext/></w:pPr><w:r><w:drawing>"
        f'<wp:inline><wp:extent cx="{cx}" cy="{cy}"/>'
        f'<wp:docPr id="{number}" name="Figure {number}" descr="{name}"/>'
        '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f'<pic:pic><pic:nvPicPr><pic:cNvPr id="{number}" name="image{number}.png"/><pic:cNvPicPr/>'
        f'</pic:nvPicPr><pic:blipFill><a:blip r:embed="rImage{number}"/>'
        "<a:stretch><a:fillRect/></a:stretch></pic:blipFill>"
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
        "</a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>"
        + _paragraph(f"Figure {number}: {figure.caption}" if figure.caption else "", "Caption")
    )


def write_docx(blocks: list[Block], path: str | Path) -> Path:
    """The blocks as a Word file."""
    path = Path(path).expanduser()
    body, images = [], []
    for block in blocks:
        if isinstance(block, Heading):
            style = "Title" if block.level == 0 else f"Heading{min(block.level, 2)}"
            body.append(_paragraph(block.text, style))
        elif isinstance(block, Paragraph):
            if block.style == "code":
                body += [_paragraph(line, "Code") for line in block.text.split("\n")]
            else:
                body.append(_paragraph(block.text, "Note" if block.style == "note" else ""))
        elif isinstance(block, Table):
            if block.rows:
                body.append(_docx_table(block))
        else:
            images.append(block.image)
            body.append(_docx_figure(block, len(images)))
    foot = (
        f'{_XML}<w:ftr {_NS}><w:p><w:pPr><w:pStyle w:val="Note"/><w:jc w:val="right"/></w:pPr>'
        '<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText>PAGE</w:instrText></w:r>'
        '<w:r><w:fldChar w:fldCharType="end"/></w:r></w:p></w:ftr>'
    )
    section = (
        '<w:sectPr><w:footerReference w:type="default" r:id="rFooter"/>'
        f'<w:pgSz w:w="{_PAGE[0]}" w:h="{_PAGE[1]}"/>'
        f'<w:pgMar w:top="{_MARGIN}" w:right="{_MARGIN}" w:bottom="{_MARGIN}" '
        f'w:left="{_MARGIN}" w:header="708" w:footer="708" w:gutter="0"/></w:sectPr>'
    )
    office = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    package = "http://schemas.openxmlformats.org/package/2006"
    word = "application/vnd.openxmlformats-officedocument.wordprocessingml"
    links = [
        ("rStyles", "styles", "styles.xml"),
        ("rFooter", "footer", "footer1.xml"),
        *((f"rImage{k}", "image", f"media/image{k}.png") for k in range(1, len(images) + 1)),
    ]
    files = {
        "[Content_Types].xml": f'{_XML}<Types xmlns="{package}/content-types">'
        '<Default Extension="rels" '
        'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Default Extension="png" ContentType="image/png"/>'
        f'<Override PartName="/word/document.xml" ContentType="{word}.document.main+xml"/>'
        f'<Override PartName="/word/styles.xml" ContentType="{word}.styles+xml"/>'
        f'<Override PartName="/word/footer1.xml" ContentType="{word}.footer+xml"/></Types>',
        "_rels/.rels": f'{_XML}<Relationships xmlns="{package}/relationships">'
        f'<Relationship Id="rDocument" Type="{office}/officeDocument" '
        'Target="word/document.xml"/></Relationships>',
        "word/_rels/document.xml.rels": f'{_XML}<Relationships xmlns="{package}/relationships">'
        + "".join(
            f'<Relationship Id="{name}" Type="{office}/{kind}" Target="{target}"/>'
            for name, kind, target in links
        )
        + "</Relationships>",
        "word/styles.xml": _styles(),
        "word/footer1.xml": foot,
        "word/document.xml": f"{_XML}<w:document {_NS}><w:body>{''.join(body)}{section}"
        "</w:body></w:document>",
    }
    new = path.with_name(f".{path.name}.new")
    with zipfile.ZipFile(new, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, text in files.items():
            archive.writestr(name, text)
        for number, image in enumerate(images, 1):
            archive.write(image, f"word/media/image{number}.png")
    new.replace(path)
    return path


__all__ = [
    "Figure",
    "Heading",
    "Paragraph",
    "Parts",
    "Table",
    "case_blocks",
    "result_rows",
    "run_facts",
    "settings_tables",
    "water_blocks",
    "write_docx",
]
