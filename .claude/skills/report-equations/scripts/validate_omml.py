#!/usr/bin/env python3
"""Validate word/document.xml of .docx files against the ISO 29500 WordprocessingML schema (incl. OMML).

Usage:
    ./.venv/bin/python .claude/skills/report-equations/scripts/validate_omml.py reports/<report>.docx [--schema PATH]

Prints `valid=True/False` and the number of <m:oMath> equations per file; exits 1 if any file is invalid.
The schema ships with the synced docx skill; it is found automatically unless --schema is given.
(The docx skill's own validate.py needs Python >= 3.10; this repo's venv is 3.9, hence this script.)
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import zipfile

from lxml import etree

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
MC_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"
SCHEMA_GLOB = "~/.claude/skills/synced/*/docx/scripts/office/schemas/ISO-IEC29500-4_2016/wml.xsd"


def strip_ignorable(root: etree._Element) -> None:
    """Apply Markup Compatibility rules before strict validation.

    A file saved by Word declares extension namespaces (w14, w15, ...) in mc:Ignorable and adds
    attributes such as w14:paraId. A consumer that does not know them must ignore them, so they are
    removed here; mc:AlternateContent is replaced by its mc:Fallback content.
    """
    prefixes = (root.get(f"{{{MC_NS}}}Ignorable") or "").split()
    ignorable = {root.nsmap[p] for p in prefixes if p in root.nsmap}
    for alt in list(root.iter(f"{{{MC_NS}}}AlternateContent")):
        fallback = alt.find(f"{{{MC_NS}}}Fallback")
        parent = alt.getparent()
        index = parent.index(alt)
        for child in reversed(list(fallback) if fallback is not None else []):
            parent.insert(index, child)
        parent.remove(alt)
    for el in list(root.iter()):
        if not isinstance(el.tag, str):
            continue
        if etree.QName(el).namespace in ignorable:
            el.getparent().remove(el)
            continue
        for attr in list(el.attrib):
            ns = etree.QName(attr).namespace
            if ns in ignorable or ns == MC_NS:
                del el.attrib[attr]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("docx", nargs="+")
    parser.add_argument("--schema", default=None, help="Path to ISO-IEC29500-4_2016/wml.xsd")
    args = parser.parse_args()

    schema_path = args.schema or next(iter(sorted(glob.glob(os.path.expanduser(SCHEMA_GLOB)))), None)
    if not schema_path:
        print(f"wml.xsd not found (looked for {SCHEMA_GLOB}); pass --schema.", file=sys.stderr)
        return 2
    schema = etree.XMLSchema(etree.parse(schema_path))

    all_ok = True
    for path in args.docx:
        with zipfile.ZipFile(path) as zf:
            doc = etree.fromstring(zf.read("word/document.xml"))
        strip_ignorable(doc)
        ok = schema.validate(doc)
        all_ok &= ok
        print(f"{path}: valid={ok}, oMath equations={len(doc.findall(f'.//{{{M_NS}}}oMath'))}")
        for err in list(schema.error_log)[:15]:
            print(f"  line {err.line}: {err.message}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
