"""Immutable artifact publication, with deterministic multiprocess interleavings."""
import errno
import hashlib
import io
import multiprocessing
from contextlib import contextmanager
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from or_harness.core import artifacts
from or_harness.core.storage import StorageError


def _capture(home, data):
    return artifacts.capture(home, data, kind="test", source="test-worker")


def _capture_worker(home, data, connection):
    try:
        connection.send(("ok", _capture(home, data)))
    except Exception as exc:
        connection.send(("error", type(exc).__name__, str(exc)))
    finally:
        connection.close()


def _publish_together(home, data, barrier, connection):
    original_link = artifacts.os.link

    def publish(source, target):
        barrier.wait(timeout=20)
        return original_link(source, target)

    with patch.object(artifacts.os, "link", side_effect=publish):
        _capture_worker(home, data, connection)


class _PausedWrite:
    """Expose a flushed partial write before allowing the remainder/close."""
    def __init__(self, stream, started, release):
        self.stream = stream
        self.started = started
        self.release = release

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return self.stream.__exit__(*args)

    def write(self, data):
        midpoint = max(1, len(data) // 2)
        written = self.stream.write(data[:midpoint])
        self.stream.flush()
        self.started.set()
        if not self.release.wait(timeout=20):
            raise TimeoutError("test did not release the paused writer")
        return written + self.stream.write(data[midpoint:])


def _paused_capture(home, data, started, release, connection):
    original_open = io.open

    def open_output(file, mode="r", *args, **kwargs):
        stream = original_open(file, mode, *args, **kwargs)
        if "b" in mode and ("w" in mode or "x" in mode):
            return _PausedWrite(stream, started, release)
        return stream

    # Both the old target writes and new temporary writes use io.open.
    with patch("io.open", side_effect=open_output):
        _capture_worker(home, data, connection)


class TestArtifacts(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name)
        self.processes = multiprocessing.get_context("spawn")

    def target(self, data):
        version = hashlib.sha256(data).hexdigest()
        return self.home / "artifacts" / version[:2] / version

    def assert_files(self, *targets):
        files = {p for p in (self.home / "artifacts").rglob("*") if p.is_file()}
        self.assertEqual(files, set(targets))

    def stop(self, process):
        if process.is_alive():
            process.terminate()
        process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        self.assertFalse(process.is_alive(), "test worker did not stop")
        process.close()

    def start(self, worker, *args):
        receiver, sender = self.processes.Pipe(duplex=False)
        self.addCleanup(receiver.close)
        process = self.processes.Process(target=worker, args=(*args, sender))
        process.start()
        sender.close()
        self.addCleanup(self.stop, process)
        return process, receiver

    def result(self, process, receiver):
        self.assertTrue(receiver.poll(20), "worker did not return a result")
        result = receiver.recv()
        process.join(timeout=5)
        self.assertEqual(process.exitcode, 0)
        self.assertEqual(result[0], "ok", result)
        return result[1]

    def test_write_read_and_reference_format_for_bytes_text_and_empty_content(self):
        for data in (b"artifact\x00\xff", "中文工件", b""):
            with self.subTest(data=data):
                expected = data.encode("utf-8") if isinstance(data, str) else data
                reference = _capture(self.home, data)
                version = hashlib.sha256(expected).hexdigest()
                self.assertEqual(reference, {"path": f"artifacts/{version[:2]}/{version}",
                    "sha256": version, "bytes": len(expected), "kind": "test", "source": "test-worker"})
                self.assertEqual(artifacts.read(self.home, reference), expected)
                self.assertEqual(self.target(expected).read_bytes(), expected)
        self.assert_files(*(self.target(d) for d in (b"artifact\x00\xff", "中文工件".encode(), b"")))

    def test_repeated_content_reuses_existing_file_without_replacing_metadata(self):
        data = b"same content"
        first = _capture(self.home, data)
        inode = self.target(data).stat().st_ino
        second = artifacts.capture(self.home, data, kind="other", source="other-source")
        self.assertEqual(first["path"], second["path"])
        self.assertEqual(second["kind"], "other")
        self.assertEqual(second["source"], "other-source")
        self.assertEqual(self.target(data).stat().st_ino, inode)
        self.assertEqual(artifacts.read(self.home, second), data)
        self.assert_files(self.target(data))

    def test_existing_artifact_layout_remains_readable_and_reusable(self):
        data = b"artifact saved by an older version"
        target = self.target(data)
        target.parent.mkdir(parents=True)
        target.write_bytes(data)
        reference = {"sha256": target.name}
        self.assertEqual(artifacts.read(self.home, reference), data)
        self.assertEqual(artifacts.read(self.home, _capture(self.home, data)), data)
        self.assert_files(target)

    def test_target_is_not_visible_while_write_is_incomplete(self):
        data = b"partial write " * 8192
        started, release = self.processes.Event(), self.processes.Event()
        process, receiver = self.start(_paused_capture, self.home, data, started, release)
        try:
            self.assertTrue(started.wait(20), "writer did not pause")
            self.assertFalse(self.target(data).exists(), "partial content was published")
        finally:
            release.set()
        reference = self.result(process, receiver)
        self.assertEqual(artifacts.read(self.home, reference), data)
        self.assert_files(self.target(data))

    def test_second_process_publishes_same_content_while_first_is_still_writing(self):
        data = b"deterministic race " * 8192
        started, release = self.processes.Event(), self.processes.Event()
        first, first_result = self.start(_paused_capture, self.home, data, started, release)
        try:
            self.assertTrue(started.wait(20), "writer did not pause")
            second, second_result = self.start(_capture_worker, self.home, data)
            reference = self.result(second, second_result)
            self.assertEqual(artifacts.read(self.home, reference), data)
            self.assertTrue(first.is_alive(), "first writer should still be paused")
        finally:
            release.set()
        self.assertEqual(self.result(first, first_result), reference)
        self.assert_files(self.target(data))

    def test_multiprocess_same_content_publication(self):
        data = b"shared " * 8192
        barrier = self.processes.Barrier(4)
        workers = [self.start(_publish_together, self.home, data, barrier) for _ in range(4)]
        references = [self.result(*worker) for worker in workers]
        self.assertTrue(all(ref == references[0] for ref in references))
        self.assertEqual(artifacts.read(self.home, references[0]), data)
        self.assert_files(self.target(data))

    def test_multiprocess_different_content_publication(self):
        data = [bytes([index]) * 65536 for index in range(4)]
        barrier = self.processes.Barrier(4)
        workers = [self.start(_publish_together, self.home, item, barrier) for item in data]
        references = [self.result(*worker) for worker in workers]
        self.assertEqual(len({ref["path"] for ref in references}), len(data))
        for reference, item in zip(references, data):
            self.assertEqual(artifacts.read(self.home, reference), item)
        self.assert_files(*(self.target(item) for item in data))

    def test_corrupt_existing_target_is_not_overwritten_and_temp_is_removed(self):
        data = b"expected content"
        target = self.target(data)
        target.parent.mkdir(parents=True)
        target.write_bytes(b"corrupted")
        inode = target.stat().st_ino
        with self.assertRaisesRegex(StorageError, "integrity failure"):
            _capture(self.home, data)
        self.assertEqual(target.read_bytes(), b"corrupted")
        self.assertEqual(target.stat().st_ino, inode)
        with self.assertRaisesRegex(StorageError, "integrity failure"):
            artifacts.read(self.home, {"sha256": target.name})
        self.assert_files(target)

    def test_publication_uses_closed_complete_temp_in_the_target_directory(self):
        data = b"complete before link"
        factory, original_link = Path.open, artifacts.os.link
        opened = []

        def tracked_temp(path, mode="r", *args, **kwargs):
            output = factory(path, mode, *args, **kwargs)
            if mode == "xb":
                opened.append(output)
            return output

        def publish(source, target):
            self.assertTrue(opened[0].closed)
            self.assertEqual(Path(source).parent, Path(target).parent)
            self.assertEqual(Path(source).read_bytes(), data)
            self.assertFalse(Path(target).exists())
            original_link(source, target)

        with patch.object(Path, "open", tracked_temp):
            with patch.object(artifacts.os, "link", side_effect=publish):
                reference = _capture(self.home, data)
        self.assertFalse(Path(opened[0].name).exists())
        self.assertEqual(artifacts.read(self.home, reference), data)
        self.assert_files(self.target(data))

    def test_temp_creation_failure_propagates_without_publishing(self):
        with patch.object(Path, "open",
                          side_effect=PermissionError("injected creation failure")):
            with self.assertRaisesRegex(PermissionError, "injected creation failure"):
                _capture(self.home, b"not written")
        self.assert_files()

    def test_write_failure_cleans_partial_temp_without_publishing(self):
        factory = Path.open

        def failing_temp(path, *args, **kwargs):
            output = factory(path, *args, **kwargs)
            write = output.write

            def fail(data):
                write(data[:1])
                output.flush()
                raise OSError("injected write failure")

            output.write = fail
            return output

        with patch.object(Path, "open", failing_temp):
            with self.assertRaisesRegex(OSError, "injected write failure"):
                _capture(self.home, b"incomplete")
        self.assert_files()

    def test_close_failure_cleans_temp_without_publishing(self):
        factory = Path.open

        @contextmanager
        def failing_temp(path, *args, **kwargs):
            with factory(path, *args, **kwargs) as output:
                yield output
            raise OSError("injected close failure")

        with patch.object(Path, "open", failing_temp):
            with self.assertRaisesRegex(OSError, "injected close failure"):
                _capture(self.home, b"closed before publication")
        self.assert_files()

    def test_temp_name_collision_does_not_remove_another_writers_file(self):
        data = b"collision test"
        target = self.target(data)
        target.parent.mkdir(parents=True)
        temporary = target.with_name(f".{target.name}.collision.tmp")
        temporary.write_bytes(b"another writer's temporary file")
        with patch.object(artifacts.uuid, "uuid4") as unique:
            unique.return_value.hex = "collision"
            with self.assertRaises(FileExistsError):
                _capture(self.home, data)
        self.assertEqual(temporary.read_bytes(), b"another writer's temporary file")
        self.assert_files(temporary)

    def test_new_artifact_keeps_exclusive_create_permissions(self):
        data = b"same creation permissions"
        target = self.target(data)
        target.parent.mkdir(parents=True)
        control = target.with_name("permission-control")
        with control.open("xb"):
            pass
        expected = stat.S_IMODE(control.stat().st_mode)
        control.unlink()
        _capture(self.home, data)
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), expected)
        self.assert_files(target)

    def test_publication_failure_propagates_and_cleans_temp(self):
        error = OSError(errno.ENOSPC, "injected link failure")
        with patch.object(artifacts.os, "link", side_effect=error):
            with self.assertRaises(OSError) as caught:
                _capture(self.home, b"not published")
        self.assertIs(caught.exception, error)
        self.assert_files()

    def test_existing_target_read_failure_propagates_and_cleans_temp(self):
        data = b"existing valid content"
        reference = _capture(self.home, data)
        with patch.object(Path, "read_bytes", side_effect=PermissionError("injected read failure")):
            with self.assertRaisesRegex(PermissionError, "injected read failure"):
                _capture(self.home, data)
        self.assertEqual(artifacts.read(self.home, reference), data)
        self.assert_files(self.target(data))


if __name__ == "__main__":
    unittest.main()
