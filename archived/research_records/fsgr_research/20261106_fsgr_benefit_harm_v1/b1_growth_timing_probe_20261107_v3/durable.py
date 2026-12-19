"""Exclusive local task receipts and fsynced resource event/abort sinks."""
from contextlib import contextmanager
import json
import os
from pathlib import Path


def _sync_dir(path):
    fd = os.open(str(path), os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def write_once(path, record):
    path = Path(path)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(record, f, sort_keys=True)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
    finally:
        _sync_dir(path.parent)


@contextmanager
def resource_sinks(output_dir):
    root = Path(output_dir)
    event_path = root / 'resource_events.jsonl'
    fd = os.open(str(event_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    event_file = os.fdopen(fd, 'w')
    _sync_dir(root)
    def event_sink(record):
        event_file.write(json.dumps(record, sort_keys=True) + '\n')
        event_file.flush()
        os.fsync(event_file.fileno())
    def abort_sink(record):
        write_once(root / 'resource_abort.json', record)
    try:
        yield abort_sink, event_sink
    finally:
        event_file.flush()
        os.fsync(event_file.fileno())
        event_file.close()


@contextmanager
def timing_sink(output_dir):
    root = Path(output_dir)
    fd = os.open(str(root/'timing_events.jsonl'), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    event_file = os.fdopen(fd, 'w')
    _sync_dir(root)
    def write(record):
        event_file.write(json.dumps(record, sort_keys=True) + '\n')
        event_file.flush(); os.fsync(event_file.fileno())
    try: yield write
    finally:
        event_file.flush(); os.fsync(event_file.fileno()); event_file.close()
