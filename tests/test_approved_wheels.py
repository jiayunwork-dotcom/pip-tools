from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path
from unittest import mock

import pytest
from pip._internal.network.session import PipSession

from piptools._compat import parse_requirements
from piptools.approved import (
    ApprovedModeError,
    load_approved_digests,
    match_lock_entries,
    parse_approved_lock,
    parse_approved_requirements_file,
    parse_approved_requirements_text,
    render_approved_lock,
    scan_approved_wheels,
    solve_approved,
    stage_wheels,
    verify_dependency_closure,
    write_lock_atomically,
)
from piptools.scripts.compile import cli as compile_cli
from piptools.scripts.sync import cli as sync_cli


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_wheel(
    directory: Path,
    *,
    metadata_name: str = "aw-pkg",
    version: str = "1.0.0",
    requires: tuple[str, ...] = (),
    build: str | None = None,
    tag: tuple[str, str, str] = ("py3", "none", "any"),
    filename: str | None = None,
) -> Path:
    """Create a minimal but valid wheel zip (METADATA/WHEEL/RECORD)."""
    directory.mkdir(parents=True, exist_ok=True)
    dist_name = metadata_name.replace("-", "_")
    dist_info = f"{dist_name}-{version}.dist-info"
    if filename is None:
        build_part = f"-{build}" if build is not None else ""
        filename = f"{dist_name}-{version}{build_part}-{tag[0]}-{tag[1]}-{tag[2]}.whl"
    path = directory / filename
    metadata = (
        "Metadata-Version: 2.1\n"
        f"Name: {metadata_name}\n"
        f"Version: {version}\n" + "".join(f"Requires-Dist: {req}\n" for req in requires)
    )
    wheel_metadata = (
        "Wheel-Version: 1.0\n"
        "Generator: piptools-test\n"
        "Root-Is-Purelib: true\n"
        f"Tag: {tag[0]}-{tag[1]}-{tag[2]}\n"
    )
    record = [
        f"{dist_info}/METADATA,,",
        f"{dist_info}/WHEEL,,",
        f"{dist_name}/__init__.py,,",
    ]
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{dist_info}/METADATA", metadata)
        zf.writestr(f"{dist_info}/WHEEL", wheel_metadata)
        zf.writestr(f"{dist_name}/__init__.py", '"""test package."""\n')
        zf.writestr(f"{dist_info}/RECORD", "\n".join(record) + "\n")
    return path


@pytest.fixture
def approved_world(tmp_path: Path):
    wheels_dir = tmp_path / "wheels"
    dep = build_wheel(wheels_dir, metadata_name="aw-dep", version="1.0.0")
    dep09 = build_wheel(wheels_dir, metadata_name="aw-dep", version="0.9.0")
    main = build_wheel(
        wheels_dir,
        metadata_name="aw-main",
        version="1.0.0",
        requires=("aw-dep>=1.0",),
    )
    twin_bad = build_wheel(
        wheels_dir,
        metadata_name="aw-twins",
        version="1.0.0",
        build="0",
        requires=("aw-missing==9.9",),
    )
    twin_good = build_wheel(
        wheels_dir,
        metadata_name="aw-twins",
        version="1.0.0",
        build="1",
        requires=("aw-dep>=1.0",),
    )
    marker_root = build_wheel(
        wheels_dir,
        metadata_name="aw-marker-root",
        version="1.0.0",
        requires=('aw-marker>=2.0; sys_platform == "linux"',),
    )
    marker = build_wheel(
        wheels_dir,
        metadata_name="aw-marker",
        version="2.0.0",
        requires=('aw-dep; python_version >= "3.10"',),
    )
    incompatible = build_wheel(
        wheels_dir,
        metadata_name="aw-arch",
        version="1.0.0",
        tag=("cp999", "cp999", "none"),
    )
    # Present in DIR but its digest is intentionally absent from the manifest.
    build_wheel(wheels_dir, metadata_name="aw-unapproved", version="1.0.0")

    all_wheels = [
        dep,
        dep09,
        main,
        twin_bad,
        twin_good,
        marker_root,
        marker,
        incompatible,
    ]
    approved_digests = {sha256_file(p) for p in all_wheels}
    manifest = tmp_path / "approved.txt"
    manifest.write_text("\n".join(sorted(approved_digests)) + "\n", encoding="utf-8")

    requirements = tmp_path / "requirements.in"
    requirements.write_text("# direct main\naw-main\n", encoding="utf-8")
    twins_requirements = tmp_path / "twins.in"
    twins_requirements.write_text("aw-twins\n", encoding="utf-8")
    marker_requirements = tmp_path / "marker.in"
    marker_requirements.write_text("aw-marker-root\n", encoding="utf-8")

    return {
        "tmp": tmp_path,
        "wheels_dir": wheels_dir,
        "manifest": manifest,
        "digests": {p.name: sha256_file(p) for p in wheels_dir.glob("*.whl")},
        "requirements": requirements,
        "twins_requirements": twins_requirements,
        "marker_requirements": marker_requirements,
        "paths": {
            "dep": dep,
            "dep09": dep09,
            "main": main,
            "twin_bad": twin_bad,
            "twin_good": twin_good,
            "twin_bad_digest": sha256_file(twin_bad),
            "twin_good_digest": sha256_file(twin_good),
            "main_digest": sha256_file(main),
            "dep_digest": sha256_file(dep),
        },
    }


# ---------------------------------------------------------------------------
# Manifest parsing
# ---------------------------------------------------------------------------


def test_manifest_accepts_blank_lines_and_digests(approved_world):
    digests = load_approved_digests(approved_world["manifest"])
    assert len(digests) == 8
    assert all(len(d) == 64 and d == d.lower() for d in digests)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("A" * 64 + "\n", "64 lowercase"),
        ("a" * 63 + "\n", "Invalid SHA-256"),
        ("a" * 65 + "\n", "Invalid SHA-256"),
        ("# just a comment\n" + "a" * 64 + "\n", "Invalid SHA-256"),
        (" " + "a" * 64 + "\n", "Invalid SHA-256"),
        ("zz" + "a" * 62 + "\n", "Invalid SHA-256"),
    ],
)
def test_manifest_rejects_malformed_lines(tmp_path, content, message):
    manifest = tmp_path / "approved.txt"
    if isinstance(content, str):
        manifest.write_text(content, encoding="utf-8")
    else:
        manifest.write_bytes(content)
    with pytest.raises(ApprovedModeError, match=message):
        load_approved_digests(manifest)


def test_manifest_rejects_non_utf8(tmp_path):
    manifest = tmp_path / "approved.txt"
    manifest.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ApprovedModeError, match="UTF-8"):
        load_approved_digests(manifest)


def test_manifest_blank_only_is_valid_but_empty(tmp_path):
    manifest = tmp_path / "approved.txt"
    manifest.write_text("\n  \n\t\n", encoding="utf-8")
    assert load_approved_digests(manifest) == frozenset()


# ---------------------------------------------------------------------------
# Catalog scanning and solving
# ---------------------------------------------------------------------------


def test_catalog_only_includes_approved_compatible_wheels(approved_world):
    catalog = scan_approved_wheels(
        [approved_world["wheels_dir"]],
        load_approved_digests(approved_world["manifest"]),
    )
    names = {wheel.name for wheel in catalog.wheels}
    assert "aw-unapproved" not in names
    assert "aw-arch" not in names  # cp999 tag is incompatible
    assert {"aw-dep", "aw-main", "aw-twins", "aw-marker", "aw-marker-root"} <= names
    # equal-version variants are ordered filename/digest ascending
    twins = catalog.by_name["aw-twins"]
    assert [w.filename for w in twins] == [
        "aw_twins-1.0.0-0-py3-none-any.whl",
        "aw_twins-1.0.0-1-py3-none-any.whl",
    ]


def test_solve_transitive_dependencies_and_markers(approved_world):
    catalog = scan_approved_wheels(
        [approved_world["wheels_dir"]],
        load_approved_digests(approved_world["manifest"]),
    )
    roots = parse_approved_requirements_text("aw-main\n", source="test")
    solution = solve_approved(roots, catalog)
    assert set(solution) == {"aw-dep", "aw-main"}
    assert solution["aw-main"].digest == approved_world["paths"]["main_digest"]
    assert solution["aw-dep"].version == "1.0.0"

    marker_roots = parse_approved_requirements_file(
        approved_world["marker_requirements"]
    )
    marker_solution = solve_approved(marker_roots, catalog)
    assert set(marker_solution) == {"aw-dep", "aw-marker", "aw-marker-root"}


def test_solve_twin_variant_fallback_and_determinism(approved_world):
    catalog = scan_approved_wheels(
        [approved_world["wheels_dir"]],
        load_approved_digests(approved_world["manifest"]),
    )
    roots = parse_approved_requirements_file(approved_world["twins_requirements"])
    first = solve_approved(roots, catalog)
    second = solve_approved(roots, catalog)
    assert first["aw-twins"].digest == approved_world["paths"]["twin_good_digest"]
    assert first["aw-twins"].filename.endswith("-1-py3-none-any.whl")
    assert {k: w.digest for k, w in first.items()} == {
        k: w.digest for k, w in second.items()
    }


def test_solve_without_solution(approved_world):
    catalog = scan_approved_wheels(
        [approved_world["wheels_dir"]],
        load_approved_digests(approved_world["manifest"]),
    )
    roots = parse_approved_requirements_text("aw-does-not-exist==1.0\n", source="test")
    with pytest.raises(ApprovedModeError, match="No resolvable"):
        solve_approved(roots, catalog)


@pytest.mark.parametrize(
    "line",
    [
        "aw-main[extra]\n",
        "aw-main @ https://example.com/aw_main.whl\n",
        "-e /tmp/wheels\n",
        "--index-url https://example.com/simple\n",
        "https://example.com/aw_main.whl\n",
    ],
)
def test_input_rejects_extras_urls_editables_options(line):
    with pytest.raises(ApprovedModeError):
        parse_approved_requirements_text(line, source="test")


def test_input_filters_inactive_markers():
    roots = parse_approved_requirements_text(
        'aw-main; python_version < "3.0"\naw-dep\n', source="test"
    )
    assert [root.name for root in roots] == ["aw-dep"]


# ---------------------------------------------------------------------------
# Lock parsing, matching and closure
# ---------------------------------------------------------------------------


def test_lock_parser_accepts_rendered_and_single_line(approved_world):
    catalog = scan_approved_wheels(
        [approved_world["wheels_dir"]],
        load_approved_digests(approved_world["manifest"]),
    )
    solution = solve_approved(
        parse_approved_requirements_file(approved_world["requirements"]), catalog
    )
    payload = render_approved_lock(list(solution.values()))
    lock_path = approved_world["tmp"] / "lock.txt"
    lock_path.write_text(payload, encoding="utf-8")
    entries = parse_approved_lock(lock_path)
    assert {e.name for e in entries} == {"aw-dep", "aw-main"}
    main_entry = next(e for e in entries if e.name == "aw-main")
    assert main_entry.digest == approved_world["paths"]["main_digest"]

    # The lock is also understandable by pip-tools' own requirements parser.
    ireqs = list(parse_requirements(str(lock_path), PipSession()))
    hashes = {ireq.name: ireq.hash_options for ireq in ireqs}
    assert hashes["aw-main"] == {"sha256": [approved_world["paths"]["main_digest"]]}


@pytest.mark.parametrize(
    "content",
    [
        "aw-main==1.0.0\n",  # missing hash
        "aw-main==1.0.0 --hash=md5:abc\n",  # wrong algorithm
        "aw-main==1.0.0 --hash=sha256:" + "A" * 64 + "\n",  # uppercase
        "aw-main>=1.0 --hash=sha256:" + "a" * 64 + "\n",  # not exact pin
        "aw-main==1.0.0 --hash=sha256:" + "a" * 63 + "\n",  # bad digest length
        "aw-main==1.0.0 --hash=sha256:" + "a" * 64 + "\n"
        "aw-main==2.0.0 --hash=sha256:" + "b" * 64 + "\n",  # duplicate
        "--find-links /tmp/wheels\n",  # option line
    ],
)
def test_lock_parser_rejects_malformed(tmp_path, content):
    lock = tmp_path / "bad.lock"
    lock.write_text(content, encoding="utf-8")
    with pytest.raises(ApprovedModeError):
        parse_approved_lock(lock)


def test_match_entries_detects_withdrawn_and_missing(approved_world):
    catalog = scan_approved_wheels(
        [approved_world["wheels_dir"]],
        load_approved_digests(approved_world["manifest"]),
    )
    from piptools.approved import LockEntry

    good = LockEntry("aw-main", "1.0.0", approved_world["paths"]["main_digest"], "")
    selected = match_lock_entries([good], catalog)
    assert selected[0].name == "aw-main"

    withdrawn = LockEntry("aw-main", "1.0.0", "0" * 64, "")
    with pytest.raises(ApprovedModeError, match="No approved"):
        match_lock_entries([withdrawn], catalog)


def test_closure_check_missing_and_version_mismatch(approved_world):
    catalog = scan_approved_wheels(
        [approved_world["wheels_dir"]],
        load_approved_digests(approved_world["manifest"]),
    )
    main_wheel = catalog.by_identity[
        ("aw-main", "1.0.0", approved_world["paths"]["main_digest"])
    ]
    from piptools.approved import LockEntry

    # aw-main requires aw-dep>=1.0; a lock without aw-dep fails.
    main_entry = LockEntry(
        "aw-main", "1.0.0", approved_world["paths"]["main_digest"], ""
    )
    with pytest.raises(ApprovedModeError, match="missing from the lock"):
        verify_dependency_closure([main_entry], [main_wheel])

    # Pinning aw-dep to 0.9.0 does not satisfy >=1.0.
    dep09_digest = approved_world["digests"]["aw_dep-0.9.0-py3-none-any.whl"]
    dep_entry = LockEntry("aw-dep", "0.9.0", dep09_digest, "")
    dep09_wheel = catalog.by_identity[("aw-dep", "0.9.0", dep09_digest)]
    with pytest.raises(ApprovedModeError, match="does not satisfy"):
        verify_dependency_closure([main_entry, dep_entry], [main_wheel, dep09_wheel])

    # The correct closure passes.
    dep_digest = approved_world["paths"]["dep_digest"]
    dep_entry_ok = LockEntry("aw-dep", "1.0.0", dep_digest, "")
    dep_wheel = catalog.by_identity[("aw-dep", "1.0.0", dep_digest)]
    verify_dependency_closure([main_entry, dep_entry_ok], [main_wheel, dep_wheel])


def test_stage_wheels_copies_and_rehashes(approved_world, tmp_path):
    catalog = scan_approved_wheels(
        [approved_world["wheels_dir"]],
        load_approved_digests(approved_world["manifest"]),
    )
    selected = [catalog.by_name["aw-main"][0], catalog.by_name["aw-dep"][0]]
    staging = tmp_path / "staging"
    staged = stage_wheels(selected, staging)
    assert len(staged) == 2
    for wheel, staged_path in zip(selected, staged):
        assert staged_path.parent == staging
        assert sha256_file(staged_path) == wheel.digest


def test_write_lock_atomically_preserves_old_on_error(tmp_path):
    target = tmp_path / "lock.txt"
    target.write_text("old", encoding="utf-8")
    # Invalid parent directory triggers an OSError wrapped as ApprovedModeError.
    with pytest.raises(ApprovedModeError):
        write_lock_atomically(str(tmp_path / "no-such-dir" / "lock.txt"), "new\n")
    assert target.read_text() == "old"


# ---------------------------------------------------------------------------
# CLI: pip-compile
# ---------------------------------------------------------------------------


def test_compile_approved_writes_single_hash_lock(runner, approved_world, tmp_path):
    lock = tmp_path / "requirements.txt"
    result = runner.invoke(
        compile_cli,
        [
            "--approved-wheels",
            str(approved_world["manifest"]),
            "--find-links",
            str(approved_world["wheels_dir"]),
            "-o",
            str(lock),
            str(approved_world["requirements"]),
        ],
    )
    assert result.exit_code == 0, result.output
    content = lock.read_text(encoding="utf-8")
    entries = parse_approved_lock(lock)
    assert {(e.name, e.version) for e in entries} == {
        ("aw-dep", "1.0.0"),
        ("aw-main", "1.0.0"),
    }
    assert content.count("--hash=sha256:") == 2
    assert approved_world["paths"]["main_digest"] in content


def test_compile_approved_twin_fallback_via_cli(runner, approved_world, tmp_path):
    lock = tmp_path / "twins.txt"
    result = runner.invoke(
        compile_cli,
        [
            "--approved-wheels",
            str(approved_world["manifest"]),
            "--find-links",
            str(approved_world["wheels_dir"]),
            "-o",
            str(lock),
            str(approved_world["twins_requirements"]),
        ],
    )
    assert result.exit_code == 0, result.output
    content = lock.read_text()
    assert approved_world["paths"]["twin_good_digest"] in content
    assert approved_world["paths"]["twin_bad_digest"] not in content


def test_compile_approved_failure_keeps_old_lock(runner, approved_world, tmp_path):
    lock = tmp_path / "existing.txt"
    lock.write_text("PRECIOUS\n", encoding="utf-8")
    bad_input = tmp_path / "bad.in"
    bad_input.write_text("aw-main[extra]\n", encoding="utf-8")
    result = runner.invoke(
        compile_cli,
        [
            "--approved-wheels",
            str(approved_world["manifest"]),
            "--find-links",
            str(approved_world["wheels_dir"]),
            "-o",
            str(lock),
            str(bad_input),
        ],
    )
    assert result.exit_code == 2
    assert lock.read_text() == "PRECIOUS\n"


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--index-url", "https://example.com/simple"],
        ["--extra-index-url", "https://example.com/extra"],
        ["--extra", "dev"],
        ["--pip-args", "--index-url https://example.com"],
    ],
)
def test_compile_approved_conflicting_options_exit_2(
    runner, approved_world, tmp_path, extra_args
):
    lock = tmp_path / "lock.txt"
    result = runner.invoke(
        compile_cli,
        [
            "--approved-wheels",
            str(approved_world["manifest"]),
            "--find-links",
            str(approved_world["wheels_dir"]),
            "-o",
            str(lock),
            *extra_args,
            str(approved_world["requirements"]),
        ],
    )
    assert result.exit_code == 2
    assert not lock.exists()


def test_compile_approved_bad_manifest_exit_2(runner, approved_world, tmp_path):
    bad_manifest = tmp_path / "bad.txt"
    bad_manifest.write_text("NOT-A-HASH\n", encoding="utf-8")
    lock = tmp_path / "lock.txt"
    result = runner.invoke(
        compile_cli,
        [
            "--approved-wheels",
            str(bad_manifest),
            "--find-links",
            str(approved_world["wheels_dir"]),
            "-o",
            str(lock),
            str(approved_world["requirements"]),
        ],
    )
    assert result.exit_code == 2
    assert "64 lowercase" in (result.stderr or result.output)
    assert not lock.exists()


def test_compile_approved_dry_run_does_not_write(runner, approved_world, tmp_path):
    lock = tmp_path / "lock.txt"
    result = runner.invoke(
        compile_cli,
        [
            "--approved-wheels",
            str(approved_world["manifest"]),
            "--find-links",
            str(approved_world["wheels_dir"]),
            "--dry-run",
            "-o",
            str(lock),
            str(approved_world["requirements"]),
        ],
    )
    assert result.exit_code == 0, result.output
    assert not lock.exists()
    assert "aw-main==1.0.0" in result.output + (result.stderr or "")


# ---------------------------------------------------------------------------
# CLI: pip-sync
# ---------------------------------------------------------------------------


def _compile_lock(runner, approved_world, tmp_path, requirements=None, name="lock.txt"):
    lock = tmp_path / name
    result = runner.invoke(
        compile_cli,
        [
            "--approved-wheels",
            str(approved_world["manifest"]),
            "--find-links",
            str(approved_world["wheels_dir"]),
            "-o",
            str(lock),
            str(requirements or approved_world["requirements"]),
        ],
    )
    assert result.exit_code == 0, result.output
    return lock


def _invoke_sync_with_mocked_run(runner, args):
    captured: dict[str, object] = {}

    def fake_run(argv, **kwargs):
        if len(argv) > 1 and argv[1] == "-m" and "install" in argv:
            req_path = argv[argv.index("-r") + 1]
            captured["argv"] = argv
            captured["req_content"] = Path(req_path).read_text()
            staging = Path(argv[argv.index("--find-links") + 1])
            captured["staging"] = str(staging)
            captured["staging_files"] = sorted(p.name for p in staging.iterdir())
        return mock.MagicMock()

    with mock.patch("piptools.sync.run", side_effect=fake_run):
        result = runner.invoke(sync_cli, args)
    return result, captured


def test_sync_approved_installs_staged_verified_wheels(
    runner, approved_world, tmp_path
):
    lock = _compile_lock(runner, approved_world, tmp_path)
    result, captured = _invoke_sync_with_mocked_run(
        runner,
        [
            "--approved-wheels",
            str(approved_world["manifest"]),
            "--find-links",
            str(approved_world["wheels_dir"]),
            str(lock),
        ],
    )
    assert result.exit_code == 0, result.output
    argv = captured["argv"]
    assert argv is not None
    assert "--no-index" in argv
    assert "--force-reinstall" in argv
    assert "--only-binary" in argv and ":all:" in argv
    staging = captured["staging"]
    assert staging != str(approved_world["wheels_dir"])
    assert captured["staging_files"] == [
        "aw_dep-1.0.0-py3-none-any.whl",
        "aw_main-1.0.0-py3-none-any.whl",
    ]
    req_content = captured["req_content"]
    assert "aw-main==1.0.0" in req_content
    assert approved_world["paths"]["main_digest"] in req_content
    assert req_content.count("--hash=") == 2
    assert not Path(staging).exists()  # cleaned up


def test_sync_approved_dry_run_validates_and_does_not_call_pip(
    runner, approved_world, tmp_path
):
    lock = _compile_lock(runner, approved_world, tmp_path)
    with mock.patch("piptools.sync.run") as run_mock:
        result = runner.invoke(
            sync_cli,
            [
                "--approved-wheels",
                str(approved_world["manifest"]),
                "--find-links",
                str(approved_world["wheels_dir"]),
                "--dry-run",
                str(lock),
            ],
        )
    assert result.exit_code == 1  # upstream dry-run reports pending changes
    run_mock.assert_not_called()
    assert "Would install:" in result.output


def test_sync_approved_withdrawn_digest_blocks(runner, approved_world, tmp_path):
    lock = _compile_lock(runner, approved_world, tmp_path)
    withdrawn = tmp_path / "withdrawn.txt"
    lines = [
        line
        for line in approved_world["manifest"].read_text().splitlines()
        if line != approved_world["paths"]["main_digest"]
    ]
    withdrawn.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with mock.patch("piptools.sync.run") as run_mock:
        result = runner.invoke(
            sync_cli,
            [
                "--approved-wheels",
                str(withdrawn),
                "--find-links",
                str(approved_world["wheels_dir"]),
                str(lock),
            ],
        )
    assert result.exit_code == 2
    run_mock.assert_not_called()
    assert "matches lock entry" in (result.stderr or result.output)


def test_sync_approved_missing_dependency_blocks(runner, approved_world, tmp_path):
    bad_lock = tmp_path / "missing-dep.lock"
    bad_lock.write_text(
        "aw-main==1.0.0 \\\n"
        f"    --hash=sha256:{approved_world['paths']['main_digest']}\n",
        encoding="utf-8",
    )
    with mock.patch("piptools.sync.run") as run_mock:
        result = runner.invoke(
            sync_cli,
            [
                "--approved-wheels",
                str(approved_world["manifest"]),
                "--find-links",
                str(approved_world["wheels_dir"]),
                str(bad_lock),
            ],
        )
    assert result.exit_code == 2
    run_mock.assert_not_called()
    assert "missing from the lock" in (result.stderr or result.output)


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--python-executable", "/usr/bin/python3"],
        ["--index-url", "https://example.com/simple"],
        ["--extra-index-url", "https://example.com/extra"],
    ],
)
def test_sync_approved_conflicting_options_exit_2(
    runner, approved_world, tmp_path, extra_args
):
    lock = _compile_lock(runner, approved_world, tmp_path)
    with mock.patch("piptools.sync.run") as run_mock:
        result = runner.invoke(
            sync_cli,
            [
                "--approved-wheels",
                str(approved_world["manifest"]),
                "--find-links",
                str(approved_world["wheels_dir"]),
                *extra_args,
                str(lock),
            ],
        )
    assert result.exit_code == 2
    run_mock.assert_not_called()
