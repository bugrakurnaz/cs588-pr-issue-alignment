"""Standard-library XLSX reader adapted from the original vote audit."""
import collections
import hashlib
import json
from pathlib import Path
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NS = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}


def read_book(path):
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        strings = [''.join(x.itertext()) for x in ET.fromstring(
            archive.read('xl/sharedStrings.xml')).findall('s:si', NS)] if 'xl/sharedStrings.xml' in archive.namelist() else []
        relationships = {r.get('Id'): r.get('Target') for r in ET.fromstring(
            archive.read('xl/_rels/workbook.xml.rels'))}
        result = {}
        for sheet in ET.fromstring(archive.read('xl/workbook.xml')).findall('s:sheets/s:sheet', NS):
            target = relationships[sheet.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')]
            target = target.lstrip('/') if target.startswith('/') else posixpath.normpath('xl/' + target)
            xml = ET.fromstring(archive.read(target))
            cells = {}
            for cell in xml.findall('.//s:c', NS):
                value = cell.find('s:v', NS)
                value = (value.text or '') if value is not None else ''
                if cell.get('t') == 's':
                    value = strings[int(value)]
                elif cell.get('t') == 'inlineStr':
                    value = ''.join(cell.find('s:is', NS).itertext())
                formula = cell.find('s:f', NS)
                cells[cell.get('r')] = dict(value=value, formula=formula.text if formula is not None else None,
                                            error=cell.get('t') == 'e')
            result[sheet.get('name')] = dict(cells=cells, xml=xml)
        return result

