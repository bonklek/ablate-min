"""Inventory the default inputs of pinned releases without running their code."""
import ast
import base64
import io
import json
import zipfile
import zlib

from audit_releases import ROOT, audit, git, sha


def source_files(artifact):
    if zipfile.is_zipfile(io.BytesIO(artifact)):
        with zipfile.ZipFile(io.BytesIO(artifact)) as archive:
            names = archive.namelist()
            if sorted(names) not in (["__main__.py"], ["__main__.py", "p"]):
                raise ValueError("unreviewed archive layout")
            return archive.read("__main__.py"), archive.read("p") if "p" in names else None
    if artifact.startswith(b"import zlib,base64"):
        # The historical plain script wraps raw DEFLATE in a base85 literal.
        payload, = [n.value for n in ast.walk(ast.parse(artifact))
                    if isinstance(n, ast.Constant) and isinstance(n.value, bytes)]
        artifact = zlib.decompress(base64.b85decode(payload), -15)
    return artifact, None


def contract(artifact):
    source, embedded = source_files(artifact)
    calls = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)]
    paths = [ast.literal_eval(call.args[0]) for call in calls
             if isinstance(call.func, ast.Name) and call.func.id == "open"]
    if paths not in (["p"], ["prompts.txt"]):
        raise ValueError("unreviewed local input")
    fetch = any(isinstance(c.func, ast.Name) and c.func.id == "urlopen" for c in calls)
    loader = any(isinstance(c.func, ast.Attribute) and c.func.attr == "get_data"
                 for c in calls)
    if loader != (embedded is not None) or (fetch and loader):
        raise ValueError("unreviewed fallback")
    return paths[0], embedded, fetch


def describe(source, data=None):
    result = dict(source=source)
    if data is not None:
        lines = [s.strip() for s in data.decode().splitlines() if s.strip()]
        if {s.startswith(".") for s in lines} != {True, False}:
            raise ValueError("review empty or unmixed shipped input")
        result.update(sha256=sha(data), rows=len(lines))
    return result


def defaults(artifact, files):
    name, embedded, fetch = contract(artifact)
    if embedded is not None:
        standalone = describe("embedded", embedded)
    else:
        standalone = describe("fetch_required" if fetch else "missing")
    checkout = describe("local", files[name]) if name in files else standalone
    return dict(expected=name, checkout=checkout, standalone=standalone)


def inventory(root, fixture):
    report = audit(root, fixture)
    if len(report["tags"]) != len(fixture["tags"]):
        raise ValueError("missing or mismatched pinned tag")
    rows = []
    for row in report["tags"]:
        ref = row["tag_commit"]
        blob = git(root, "show", f"{ref}:ablate.py")
        names = git(root, "ls-tree", "--name-only", ref, "--", "p", "prompts.txt")
        files = {p: git(root, "show", f"{ref}:{p}") for p in names.decode().splitlines()}
        rows.append(dict(tag=row["tag"], artifact=row["tag_sha256"], shipped=sorted(files),
                         **defaults(blob, files)))
    return dict(tags=rows, review=report["review"])


if __name__ == "__main__":
    metadata = json.loads((ROOT / "research/release-metadata.json").read_text())
    print(json.dumps(inventory(ROOT, metadata), indent=2))
