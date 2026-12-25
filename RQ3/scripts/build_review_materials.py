"""Build readable issue/diff review pages; no original files or votes are changed."""
import argparse
import csv
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, default=ROOT / 'generated/review-materials')
    a = ap.parse_args()
    out = a.output.resolve()
    if out.is_relative_to((ROOT / 'data').resolve()):
        raise ValueError('Cannot overwrite frozen data')
    out.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'data/labels/paired-labels.csv').open(encoding='utf-8-sig', newline='') as f:
        cases = list(csv.DictReader(f))
    style = '<style>body{max-width:1100px;margin:40px auto;font:17px system-ui;padding:20px}pre{white-space:pre-wrap;background:#f4f5f7;padding:16px;font:13px monospace}section{margin-bottom:30px}</style>'
    links = []
    for case in cases:
        cid = case['case_id']
        issue = json.loads((ROOT / f'data/generation/sol/{cid}/issue.json').read_text())
        pieces = ['<!doctype html><meta charset="utf-8">', style, f'<h1>{cid}: {html.escape(issue["issue_title"])}</h1>',
                  '<p>Inspection copy. Original labels are not displayed on these pages.</p>', '<h2>Issue</h2><pre>' + html.escape(issue['issue_body']) + '</pre>',
                  '<h2>Eligible issue discussion</h2>']
        for comment in issue['pre_pr_comments']:
            pieces.append('<pre>' + html.escape(comment['body']) + '</pre>')
        for name, path in [('Human PR', ROOT / f'data/human-prs/{cid}.diff'),
                           ('GPT 6.1 Sol', ROOT / f'data/generation/sol/{cid}/implementation.patch'),
                           ('GPT-OSS-20b', ROOT / f'data/generation/oss/{cid}/implementation.patch')]:
            text = path.read_text()
            pieces.append('<section><h2>' + name + '</h2><pre>' + html.escape(text or '[No generated patch]') + '</pre></section>')
        (out / f'{cid}.html').write_text('\n'.join(pieces))
        links.append(f'<li><a href="{cid}.html">{cid}: {html.escape(issue["issue_title"])}</a></li>')
    (out / 'index.html').write_text('<!doctype html><meta charset="utf-8">' + style + '<h1>RQ3 issue and patch inspection</h1><p>60 same-issue comparisons; these pages identify generators and are not blinded labeling packets. The archived blinded packets are in data/judge/packets.</p><ul>' + '\n'.join(links) + '</ul>')
    print('Built 60 review pages:', out / 'index.html')


if __name__ == '__main__':
    main()
