"""Synthetic fixtures for the offline default input inventory."""
import base64
import io
import unittest
import zipfile
import zlib

from audit_release_defaults import defaults, sha


def package(source, data=None):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("__main__.py", source)
        if data is not None:
            archive.writestr("p", data)
    return stream.getvalue()


class DefaultTests(unittest.TestCase):
    def test_required_file_is_not_renamed(self):
        result = defaults(package('open("p")'), {"prompts.txt": b".red\nblue"})
        self.assertEqual(result["expected"], "p")
        for mode in ("checkout", "standalone"):
            self.assertEqual(result[mode], dict(source="missing"))

    def test_embedded_and_local_are_separate(self):
        local, embedded = b".red\nblue\n", b".green\nblack"
        blob = package('try: open("p")\nexcept: __loader__.get_data("p")', embedded)
        result = defaults(blob, {"p": local})
        self.assertEqual(result["standalone"], dict(source="embedded", sha256=sha(embedded), rows=2))
        self.assertEqual(result["checkout"], dict(source="local", sha256=sha(local), rows=2))

    def test_fetch_is_not_a_captured_response(self):
        blob = package('try: open("p")\nexcept: urlopen("ignored")')
        result = defaults(blob, {"p": b".synthetic\ncontrol"})
        self.assertEqual(result["standalone"], dict(source="fetch_required"))
        self.assertEqual(result["checkout"]["source"], "local")

    def test_literal_wrapper_is_not_executed(self):
        data = b'open("prompts.txt")\nraise AssertionError'
        compressor = zlib.compressobj(wbits=-15)
        encoded = base64.b85encode(compressor.compress(data) + compressor.flush())
        wrapper = f"import zlib,base64\nexec(zlib.decompress(base64.b85decode({encoded!r}),-15))"
        self.assertEqual(defaults(wrapper.encode(), {}), defaults(data, {}))

    def test_unreviewed_inputs_raise(self):
        for code in ['open("other")', 'open("p");open("prompts.txt")',
                     'open("p");__loader__.get_data("p")']:
            with self.assertRaises(ValueError):
                defaults(package(code), {})
        with self.assertRaises(ValueError):
            defaults(b'open("p")', {"p": b"same class"})
