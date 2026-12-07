"""Measure and render the real OpenSketch concept sketches inside a bank."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from quality_metrics import sketch_metrics, aggregate
from sketch_eval import rasterize, fit_transform, write_png, contact_sheet

def main(out_dir, *banks):
    report, images = {}, []
    for path in banks:
        bank = json.load(open(path))
        by = {}
        for s in bank['strokes']:
            by.setdefault(s['sketch_index'], []).append(s)
        rows = []
        for k, strokes in sorted(by.items()):
            size = 512
            tf, scale = fit_transform(strokes, size)
            # OpenSketch rendering rule: width = pen_width * p, opacity = p (pen 1.5 at ~972 px canvas)
            img = rasterize(strokes, size, 1.5 * scale * 1.4, flip_y=False, transform=tf)
            rows.append(sketch_metrics(strokes, img))
            images.append(img)
        report[bank['designer']] = {'per_sketch': rows, 'mean': aggregate(rows)}
        print(bank['designer'], {k: round(v, 3) for k, v in aggregate(rows).items()})
    os.makedirs(out_dir, exist_ok=True)
    json.dump(report, open(os.path.join(out_dir, 'real_sketch_stats.json'), 'w'), indent=1)
    write_png(os.path.join(out_dir, 'real_sketches.png'), contact_sheet(images, 6))

if __name__ == '__main__':
    main(sys.argv[1], *sys.argv[2:])
