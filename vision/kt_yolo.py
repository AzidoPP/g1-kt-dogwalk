"""Prepare KT training data and review detections near the camera boundary."""
import argparse
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

CLASS_NAME = 'tianracer_kt'


def collect_sessions(sessions, split, group_splits):
    samples = {}
    positives = 0
    for session in sessions:
        # The GUI uses replay/ for static practice frames and video/ for real clips.
        if session.parent.name == 'replay':
            raise ValueError(f'{session} contains practice annotations')
        images = sorted((session / 'images').glob('*.jpg'))
        if not images:
            raise ValueError(f'{session} has no labeled JPEGs')
        for image in images:
            label = session / 'labels' / image.with_suffix('.txt').name
            metadata_path = session / 'metadata' / image.with_suffix('.json').name
            metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
            if metadata.get('replay') and 'capture_group' not in metadata:
                raise ValueError(f'{image} is a practice sample')
            group = metadata.get('capture_group', session.name)
            previous_split = group_splits.setdefault(group, split)
            if previous_split != split:
                raise ValueError(f'{session} shares a live session or source clip with {previous_split}')
            rows = label.read_text(encoding='utf-8').split()
            if rows:
                if len(rows) != 5 or rows[0] != '0':
                    raise ValueError(f'{label} must contain one class-0 box or be empty')
                x, y, width, height = map(float, rows[1:])
                if not all(math.isfinite(n) for n in (x, y, width, height)) or min(
                    width, height
                ) <= 0 or min(x-width/2, y-height/2) < -1e-6 or max(x+width/2, y+height/2) > 1+1e-6:
                    raise ValueError(f'{label} has invalid normalized coordinates')
                positives += 1
            if image.name in samples:
                raise ValueError(f'duplicate sample {image.name}')
            samples[image.name] = image, label
    if positives == 0:
        raise ValueError(f'{split} needs at least one frame containing KT')
    return samples, positives


def prepare(args):
    groups = {}
    train = collect_sessions(args.train, 'train', groups)
    val = collect_sessions(args.val, 'val', groups)
    destination = args.output.resolve()
    if destination.exists():
        raise ValueError(f'{destination} already exists; choose a new dataset directory')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / 'dataset'
        for name, (samples, positives) in (('train', train), ('val', val)):
            images = stage / 'images' / name
            labels = stage / 'labels' / name
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            for image, label in samples.values():
                shutil.copyfile(image, images / image.name)
                shutil.copyfile(label, labels / label.name)
            print(f'{name}: {len(samples)} frames ({positives} with KT)')
        yaml = f'path: {json.dumps(destination.as_posix(), ensure_ascii=False)}\n'
        yaml += f'train: images/train\nval: images/val\nnames:\n  0: {CLASS_NAME}\n'
        (stage / 'data.yaml').write_text(yaml, encoding='utf-8')
        stage.rename(destination)
    print(destination / 'data.yaml')


def visibility(box, width, height, margin=0.15):
    """Return contacted edge bands, expressed in image coordinates."""
    x1, y1, x2, y2 = box
    return [edge for edge, close in (
        ('LEFT', x1 <= width*margin), ('RIGHT', x2 >= width*(1-margin)),
        ('TOP', y1 <= height*margin), ('BOTTOM', y2 >= height*(1-margin)),
    ) if close]


def preview(args):
    import cv2
    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    if model.names.get(0) != CLASS_NAME or len(model.names) != 1:
        raise ValueError(f'Expected a single-class KT checkpoint ({CLASS_NAME})')
    video = cv2.VideoCapture(str(args.video))
    fps = video.get(cv2.CAP_PROP_FPS)
    ok, frame = video.read()
    if not ok or not math.isfinite(fps) or fps <= 0:
        video.release()
        raise ValueError(f'cannot read video {args.video}')
    height, width = frame.shape[:2]
    output = args.output.resolve()
    log = output.with_suffix('.jsonl')
    if output.exists() or log.exists():
        video.release()
        raise ValueError('choose a new output video name')
    output.parent.mkdir(exist_ok=True, parents=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not writer.isOpened():
        video.release()
        writer.release()
        raise ValueError('cannot write MP4 preview')
    counts = {'KT': 0, 'EDGE': 0, 'NO DETECTION': 0}
    frame_number = 0
    try:
        with log.open('w', encoding='utf-8') as stream:
            while ok:
                result = model.predict(frame, imgsz=640, conf=args.conf, device=args.device, verbose=False)[0]
                record = {'frame': frame_number, 'time_s': round(frame_number/fps, 4),
                          'status': 'NO DETECTION'}
                color = (80, 80, 245)
                if len(result.boxes):
                    index = int(result.boxes.conf.argmax())
                    box = result.boxes.xyxy[index].tolist()
                    edges = visibility(box, width, height)
                    confidence = float(result.boxes.conf[index])
                    record.update(status='EDGE' if edges else 'KT', edges=edges,
                                  box_xyxy=box, score=round(confidence, 4))
                    x1, y1, x2, y2 = map(round, box)
                    color = (35, 190, 255) if edges else (65, 216, 108)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                summary = record['status']
                counts[summary] += 1
                if record.get('edges'):
                    summary += ' ' + '/'.join(record['edges'])
                if 'score' in record:
                    summary += f"  {record['score']:.2f}"
                for x in (round(width*.15), round(width*.85)):
                    cv2.line(frame, (x, 0), (x, height), (120, 120, 120), 1)
                cv2.rectangle(frame, (0, 0), (min(width, 450), 38), (25, 25, 25), -1)
                cv2.putText(frame, summary, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, .72, color, 2)
                writer.write(frame)
                stream.write(json.dumps(record)+'\n')
                frame_number += 1
                ok, frame = video.read()
    finally:
        writer.release()
        video.release()
    print(json.dumps(counts), output, log, sep='\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    data = commands.add_parser('prepare', help='Build a YOLO dataset from labeled GUI sessions')
    data.add_argument('--train', nargs='+', type=Path, required=True)
    data.add_argument('--val', nargs='+', type=Path, required=True)
    data.add_argument('--output', type=Path, required=True)
    data.set_defaults(run=prepare)
    review = commands.add_parser('preview', help='Overlay KT confidence and field-of-view status on a video')
    review.add_argument('--weights', type=Path, required=True)
    review.add_argument('--video', type=Path, required=True)
    review.add_argument('--output', type=Path, required=True)
    review.add_argument('--device', default='0')
    review.add_argument('--conf', type=float, default=.35)
    review.set_defaults(run=preview)
    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
