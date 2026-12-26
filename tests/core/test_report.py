# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A case's report (core.report, gui.report_writer): its content, a Word file that Word's
own reader opens, a PDF."""

import xml.dom.minidom
import zipfile

import pytest
from campaign_fixtures import write_run

from lagoonviz.core.data.controlfile import CTRL, ControlFile
from lagoonviz.core.report import (
    Heading,
    Paragraph,
    Parts,
    Table,
    case_blocks,
    settings_tables,
    write_docx,
)
from lagoonviz.core.scenarios import WaveFlume
from lagoonviz.gui.report_writer import main, write_report


@pytest.fixture
def run(tmp_path):
    folder = WaveFlume(height=0.1, period=2.0).write(tmp_path / "flume_0.1")
    write_run(folder, 0.1, 2.0)
    return folder


def _texts(blocks):
    for block in blocks:
        if isinstance(block, Heading | Paragraph):
            yield block.text
        elif isinstance(block, Table):
            for row in block.rows:
                yield " | ".join(str(c) for c in row)


def test_what_is_in_it(run):
    texts = list(_texts(case_blocks(run)))
    assert texts[0] == "flume_0.1" and "REEF3D::NHFLOW case flume_0.1" in texts[1]
    assert any(t.startswith("Wave flume. Regular waves") for t in texts)
    assert any("Wave height and period | height 0.1 m, period 2 s | B 93" in t for t in texts)
    assert any("Still water level | 1 m | F 60" in t for t in texts)
    assert sum(t.endswith("| M 10") for t in texts) == 1  # not once per file
    heights = [t for t in texts if "P1: mean wave height" in t]
    assert heights and heights[0].endswith(" m")
    assert any("Fx: largest, either sign | 105" in t for t in texts)
    short = list(_texts(case_blocks(run, Parts(False, False, False, False, True), "Mine")))
    assert short[0] == "Mine" and not any("B 93" in t for t in short[2:-1])
    assert short[-1].startswith("// REEF3D input")


def test_settings_that_do_not_count_are_left_out(run):
    ctrl = ControlFile.read(run / CTRL)
    ctrl.add("B 88", [3.3])  # a spectrum's peak: the waves are regular
    ctrl.write()
    codes = [code for _area, rows in settings_tables(run) for _name, _value, code in rows]
    assert "B 93" in codes and "B 88" not in codes


def test_a_case_that_has_not_run(tmp_path):
    folder = WaveFlume(solver="FNPF").write(tmp_path / "new")
    texts = list(_texts(case_blocks(folder)))
    assert "The case has not run yet." in texts
    with pytest.raises(FileNotFoundError):
        case_blocks(tmp_path)


def test_word_and_pdf(run, tmp_path, qapp):
    made = write_report(run, tmp_path / "report.docx", Parts(files=True), "Waves < & > 0.1 m")
    with zipfile.ZipFile(made) as archive:
        assert archive.testzip() is None
        names = archive.namelist()
        for name in names:
            if name.endswith((".xml", ".rels")):
                xml.dom.minidom.parseString(archive.read(name))  # well formed
        body = archive.read("word/document.xml").decode()
        links = archive.read("word/_rels/document.xml.rels").decode()
    images = [n for n in names if n.startswith("word/media/")]
    assert len(images) >= 3  # the sketch, the gauges, the force
    assert all(f"media/image{k}.png" in links for k in range(1, len(images) + 1))
    assert "Waves &lt; &amp; &gt; 0.1 m" in body and "Figure 1: The set-up" in body
    pdf = write_report(run, tmp_path / "report.pdf")
    data = pdf.read_bytes()
    assert data.startswith(b"%PDF") and data.count(b"/Type /Page\n") + data.count(b"/Page ") >= 1
    with pytest.raises(ValueError, match=r"a \.docx or a \.pdf"):
        write_report(run, tmp_path / "report.txt")


def test_docx_opens_with_python_docx(run, tmp_path):
    docx = pytest.importorskip("docx")
    document = docx.Document(str(write_docx(case_blocks(run), tmp_path / "r.docx")))
    styles = [p.style.name for p in document.paragraphs]
    assert styles[0] == "Title" and "Heading 1" in styles and "Heading 2" in styles
    assert document.tables[0].rows[0].cells[0].text


def test_from_a_terminal(run, capsys):
    assert main([str(run)]) == 0
    assert (run / "flume_0.1-report.docx").is_file()
    assert main([str(run / "nothing")]) == 1
    assert "lagoon-report:" in capsys.readouterr().err


def test_a_flood_run_with_its_discharge_and_flooded_land(tmp_path):
    from flood_fixtures import rising

    from lagoonviz.core import Session
    from lagoonviz.core.nwt import Recipe
    from lagoonviz.render.post import post_process

    case = rising(tmp_path / "flood", 1.4)
    session = Session()
    session.open_case(str(case))
    session.add_discharge([(2, 2), (2, 0)], name="Weir")
    before = {p for p in case.rglob("*") if p.is_file()}

    def words(**parts) -> str:
        path = write_report(case, tmp_path / "flood.docx", Parts(check=False, **parts))
        with zipfile.ZipFile(path) as archive:
            pictures = sum(n.startswith("word/media/") for n in archive.namelist())
            return archive.read("word/document.xml").decode(), pictures

    body, pictures = words()
    for said in ("Discharge and flood", "Highest discharge", "Weir", "Flooded land"):
        assert said in body
    # the discharge, the map, the land over time; nothing left in the case
    assert "Discharge: Weir" in body and "Land under water over time" in body
    assert {p for p in case.rglob("*") if p.is_file()} == before
    plain, fewer = words(water=False)
    assert "Flooded land" not in plain and fewer == pictures - 3
    # post-processed: taken from there, with a balance only it has
    post_process(
        case, Recipe(times=[], flows=[{"name": "Weir", "points": [[2, 2], [2, 0]]}], balance=True)
    )
    body, more = words()
    assert "Water balance: Domain" in body and more == pictures + 1
