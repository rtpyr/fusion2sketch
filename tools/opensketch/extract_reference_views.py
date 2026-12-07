"""Copy a small validation set out of the released CAD2Sketch dataset tar.

Offline research tool. Streams the (uncompressed) ``cad2sketch_dataset`` tar
and, for the first ``N`` objects, copies one view's files needed to validate
the stylization port: ``final_edges.json`` (selected lines, labels,
visibility), ``synthetic_sketch.svg`` (reference projection + perturbation
before stroke matching), ``npr_sketch.svg`` (released stylized output), the
reference PNG renders, and the object's last ``shape_*.obj`` (camera framing).

Output goes to a gitignored folder; the data is covered by the CAD2Sketch
internal-research EULA and must not be committed.

    python -I tools/opensketch/extract_reference_views.py <dataset_tar> <out_dir> [N]
"""

import os
import re
import sys
import tarfile

VIEW_FILES = {'final_edges.json', 'synthetic_sketch.svg', 'npr_sketch.svg'}


def main(tar_path, out_dir, count):
    objects, chosen_view, last_shape = [], {}, {}
    with tarfile.open(tar_path, 'r:') as archive:
        for member in archive:
            parts = member.name.split('/')
            if not member.isfile() or len(parts) < 2:
                continue
            obj = parts[0]
            if obj not in objects:
                if len(objects) >= count:
                    break
                objects.append(obj)
            match = re.fullmatch(r'shape_(\d+)\.obj', parts[1]) if len(parts) == 2 else None
            if match:
                index = int(match.group(1))
                if index >= last_shape.get(obj, (-1, None))[0]:
                    last_shape[obj] = (index, archive.extractfile(member).read())
                continue
            if len(parts) < 3:
                continue
            view = parts[1]
            chosen_view.setdefault(obj, view)
            if chosen_view[obj] != view:
                continue
            name = parts[-1]
            wanted = name in VIEW_FILES or (
                len(parts) == 4 and parts[2] == 'training_data' and name.startswith('npr_')
                and name.endswith('.png'))
            if not wanted:
                continue
            target = os.path.join(out_dir, obj, view, name)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, 'wb') as stream:
                stream.write(archive.extractfile(member).read())
    for obj, (index, data) in last_shape.items():
        if obj in chosen_view:
            with open(os.path.join(out_dir, obj, 'last_shape.obj'), 'wb') as stream:
                stream.write(data)
    print('extracted', {obj: chosen_view.get(obj) for obj in objects})


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 12)
