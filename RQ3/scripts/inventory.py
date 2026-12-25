"""Regenerate machine-readable inventory, excluding transient outputs/self."""
from collections import Counter
import json
from pathlib import Path
from verify_package import files

ROOT = Path(__file__).resolve().parents[1]


def main():
    paths = [p for p in files(ROOT) if p.name not in {'inventory.json','CHECKSUMS.json'}]
    counts, sizes = Counter(), Counter()
    for p in paths:
        parts = p.relative_to(ROOT).parts
        section = parts[0] if len(parts) > 1 else '[root documentation/config]'
        counts[section] += 1
        sizes[section] += p.stat().st_size
    result = {'scope':'Primary RQ3 and exploratory automated assessment; RQ1/RQ2 supplied separately',
              'excludes':['inventory.json','CHECKSUMS.json','Git metadata','ignored generated outputs'],
              'sections':{k:{'files':counts[k],'bytes':sizes[k]} for k in sorted(counts)},
              'total_measured_files':len(paths),'total_measured_bytes':sum(sizes.values()),
              'coverage':{'original_pairs':194,'eligible_pairs':186,'selected_pairs':60,'initial_votes':120,
                          'adjudications':13,'generation_attempts':120,'human_pr_diffs':60,'judge_records':180,
                          'nonempty_judge_packets':150,'no_patch_outcomes':30},
              'verification':'See validation/VERIFICATION.md and executable verification scripts',
              'fresh_inference_tested':False}
    (ROOT/'inventory.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'measured_files':len(paths),'measured_bytes':sum(sizes.values())},indent=2))


if __name__ == '__main__':
    main()
