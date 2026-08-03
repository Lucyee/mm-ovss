#!/usr/bin/env python3
import argparse
import os
import re
import zipfile
from datetime import datetime
from xml.sax.saxutils import escape


METRIC_HEADER = ("mIoU", "fwIoU", "mACC", "pACC")


def parse_log(log_path):
    if not os.path.exists(log_path):
        return {}
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    metrics = {}
    for idx, line in enumerate(lines):
        if "copypaste: mIoU,fwIoU,mACC,pACC" not in line:
            continue
        for next_line in lines[idx + 1:idx + 6]:
            marker = "copypaste:"
            if marker not in next_line:
                continue
            values = next_line.split(marker, 1)[1].strip()
            if not re.match(r"^[0-9.+-]", values):
                continue
            parts = [x.strip() for x in values.split(",")]
            if len(parts) >= 4:
                metrics = {name: float(value) for name, value in zip(METRIC_HEADER, parts[:4])}
                break
    return metrics


def collect_rows(output_roots):
    rows = []
    for output_root in output_roots:
        mode = os.path.basename(output_root.rstrip("/")).split("_")[-1]
        if not os.path.isdir(output_root):
            rows.append([mode, "", "", "", "", "", "missing output root"])
            continue
        for name in sorted(os.listdir(output_root)):
            out_dir = os.path.join(output_root, name)
            if not os.path.isdir(out_dir):
                continue
            metrics = parse_log(os.path.join(out_dir, "log.txt"))
            note = "" if metrics else "missing metrics in log.txt"
            rows.append([
                mode,
                name,
                metrics.get("mIoU", ""),
                metrics.get("fwIoU", ""),
                metrics.get("mACC", ""),
                metrics.get("pACC", ""),
                note,
            ])
    return rows


def col_name(index):
    name = ""
    while index:
        index, rem = divmod(index - 1, 26)
        name = chr(65 + rem) + name
    return name


def cell_xml(row_idx, col_idx, value):
    ref = f"{col_name(col_idx)}{row_idx}"
    if isinstance(value, (int, float)):
        return f'<c r="{ref}"><v>{value}</v></c>'
    text = escape(str(value))
    return f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>'


def write_xlsx(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    header = ["mode", "dataset", "mIoU", "fwIoU", "mACC", "pACC", "note"]
    all_rows = [header] + rows
    sheet_rows = []
    for row_idx, row in enumerate(all_rows, start=1):
        cells = "".join(cell_xml(row_idx, col_idx, value) for col_idx, value in enumerate(row, start=1))
        sheet_rows.append(f'<row r="{row_idx}">{cells}</row>')
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>'
        '<sheetData>'
        + "".join(sheet_rows)
        + '</sheetData></worksheet>'
    )
    now = datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>""")
        zf.writestr("_rels/.rels", """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>""")
        zf.writestr("xl/workbook.xml", """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets><sheet name="summary" sheetId="1" r:id="rId1"/></sheets>
</workbook>""")
        zf.writestr("xl/_rels/workbook.xml.rels", """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
</Relationships>""")
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
        zf.writestr("docProps/core.xml", f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
<dc:creator>mm-ovss</dc:creator><cp:lastModifiedBy>mm-ovss</cp:lastModifiedBy><dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created><dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified>
</cp:coreProperties>""")
        zf.writestr("docProps/app.xml", """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"><Application>mm-ovss</Application></Properties>""")


def write_txt(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    header = ["mode", "dataset", "mIoU", "fwIoU", "mACC", "pACC", "note"]
    all_rows = [header] + rows
    widths = [0] * len(header)
    for row in all_rows:
        for idx, value in enumerate(row):
            widths[idx] = max(widths[idx], len(str(value)))

    with open(path, "w", encoding="utf-8") as f:
        for row_idx, row in enumerate(all_rows):
            line = "  ".join(str(value).ljust(widths[idx]) for idx, value in enumerate(row))
            f.write(line.rstrip() + "\n")
            if row_idx == 0:
                f.write("  ".join("-" * width for width in widths).rstrip() + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-roots", nargs="+", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--txt", default="")
    parser.add_argument("--xlsx", default="")
    args = parser.parse_args()
    rows = collect_rows(args.output_roots)
    output = args.output or args.txt or args.xlsx
    if not output:
        parser.error("one of --output, --txt, or --xlsx is required")
    if output.lower().endswith(".xlsx") or args.xlsx:
        write_xlsx(output, rows)
    else:
        write_txt(output, rows)
    print(output)


if __name__ == "__main__":
    main()
