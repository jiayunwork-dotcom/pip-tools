from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest
from pip._vendor.packaging.markers import (
    default_environment as default_marker_environment,
)
from pip._vendor.packaging.version import Version

from piptools.exceptions import TargetEnvironmentError
from piptools.scripts import sync
from piptools.scripts.sync import cli


@pytest.fixture(autouse=True)
def _temp_default_reqs(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sync, "DEFAULT_REQUIREMENTS_FILE", str(tmp_path / "requirements.txt")
    )


def test_run_as_module_sync():
    """piptools can be run as ``python -m piptools ...``."""

    result = subprocess.run(
        [sys.executable, "-m", "piptools", "sync", "--help"],
        stdout=subprocess.PIPE,
        check=True,
    )

    # Should have run pip-sync successfully.
    assert result.stdout.startswith(b"Usage:")
    assert b"Synchronize virtual environment with" in result.stdout


@mock.patch("piptools.sync.run")
def test_quiet_option(run, runner):
    """sync command can be run with `--quiet` or `-q` flag."""

    with open(sync.DEFAULT_REQUIREMENTS_FILE, "w") as req_in:
        req_in.write("six==1.10.0")

    out = runner.invoke(cli, ["-q"])
    assert not out.stderr_bytes
    assert out.exit_code == 0

    # for every call to pip ensure the `-q` flag is set
    assert run.call_count == 2
    for call in run.call_args_list:
        assert "-q" in call[0][0]


@mock.patch("piptools.sync.run")
def test_quiet_option_when_up_to_date(run, runner):
    """
    Sync should output nothing when everything is up to date and quiet option is set.
    """
    with open(sync.DEFAULT_REQUIREMENTS_FILE, "w"):
        pass

    with mock.patch("piptools.sync.diff", return_value=(set(), set())):
        out = runner.invoke(cli, ["-q"])

    assert not out.stderr_bytes
    assert out.exit_code == 0
    run.assert_not_called()


def test_no_requirements_file(runner):
    """
    It should raise an error if there are no input files
    and a requirements.txt file does not exist.
    """
    out = runner.invoke(cli)

    assert "No requirement files given" in out.stderr
    assert out.exit_code == 2


def test_input_files_with_dot_in_extension(runner, tmp_path):
    """
    It should raise an error if some of the input files have .in extension.
    """
    req_in = tmp_path / "requirements.in"
    req_in.write_text("six==1.10.0")

    out = runner.invoke(cli, [str(req_in)])

    assert "ERROR: Some input files have the .in extension" in out.stderr
    assert out.exit_code == 2


def test_force_files_with_dot_in_extension(runner, tmp_path):
    """
    It should print a warning and sync anyway if some of the input files
    have .in extension.
    """
    req_in = tmp_path / "requirements.in"
    req_in.write_text("six==1.10.0")

    with mock.patch("piptools.sync.run"):
        out = runner.invoke(cli, [str(req_in), "--force"])

    assert "WARNING: Some input files have the .in extension" in out.stderr
    assert out.exit_code == 0


@pytest.mark.parametrize(
    ("req_lines", "should_raise"),
    (
        (["six>1.10.0", "six<1.10.0"], True),
        (
            ["six>1.10.0 ; python_version>='3.0'", "six<1.10.0 ; python_version<'3.0'"],
            False,
        ),
    ),
)
def test_merge_error(req_lines, should_raise, runner):
    """
    Sync command should raise an error if there are merge errors.
    It should not raise an error if otherwise incompatible requirements
    are isolated by exclusive environment markers.
    """
    with open(sync.DEFAULT_REQUIREMENTS_FILE, "w") as req_in:
        for line in req_lines:
            req_in.write(line + "\n")

    with mock.patch("piptools.sync.run"):
        out = runner.invoke(cli, ["-n"])

    if should_raise:
        assert out.exit_code == 2
        assert "Incompatible requirements found" in out.stderr
    else:
        assert out.exit_code == 1


@pytest.mark.parametrize(
    "req_line",
    (
        "file:.",
        "-e file:.",
    ),
)
@mock.patch("piptools.sync.run")
def test_merge_no_name_urls(run, req_line, runner, tmp_path):
    """
    Test sync succeeds when merging requirements that lack names.
    """
    reqs_paths = [
        (tmp_path / name) for name in ("requirements.txt", "dev_requirements.txt")
    ]

    for reqs_path in reqs_paths:
        reqs_path.write_text(f"{req_line} \n")

    out = runner.invoke(cli, [str(path) for path in reqs_paths])
    assert out.exit_code == 0
    assert run.call_count == 2


@pytest.mark.parametrize(
    ("cli_flags", "expected_install_flags"),
    (
        (
            ["--find-links", "./libs1", "--find-links", "./libs2"],
            ["--find-links", "./libs1", "--find-links", "./libs2"],
        ),
        (["--no-index"], ["--no-index"]),
        (
            ["--index-url", "https://example.com"],
            ["--index-url", "https://example.com"],
        ),
        (
            ["--extra-index-url", "https://foo", "--extra-index-url", "https://bar"],
            ["--extra-index-url", "https://foo", "--extra-index-url", "https://bar"],
        ),
        (
            ["--trusted-host", "foo", "--trusted-host", "bar"],
            ["--trusted-host", "foo", "--trusted-host", "bar"],
        ),
        (["--user"], ["--user"]),
        (["--cert", "foo.crt"], ["--cert", "foo.crt"]),
        (["--client-cert", "foo.pem"], ["--client-cert", "foo.pem"]),
        (
            ["--pip-args", "--no-cache-dir --no-deps --no-warn-script-location"],
            ["--no-cache-dir", "--no-deps", "--no-warn-script-location"],
        ),
        (["--pip-args='--cache-dir=/tmp'"], ["--cache-dir=/tmp"]),
        (
            ["--pip-args=\"--cache-dir='/tmp/cache dir with spaces/'\""],
            ["--cache-dir='/tmp/cache dir with spaces/'"],
        ),
    ),
)
@mock.patch("piptools.sync.run")
def test_pip_install_flags(run, cli_flags, expected_install_flags, runner):
    """
    Test the cli flags have to be passed to the pip install command.
    """
    with open(sync.DEFAULT_REQUIREMENTS_FILE, "w") as req_in:
        req_in.write("six==1.10.0")

    runner.invoke(cli, cli_flags)

    call_args = [call[0][0] for call in run.call_args_list]
    called_install_options = [args[6:] for args in call_args if args[3] == "install"]
    assert called_install_options == [expected_install_flags], "Called args: {}".format(
        call_args
    )


@pytest.mark.parametrize(
    "install_flags",
    (
        ["--no-index"],
        ["--index-url", "https://example.com"],
        ["--extra-index-url", "https://example.com"],
        ["--find-links", "./libs1"],
        ["--trusted-host", "example.com"],
        ["--no-binary", ":all:"],
        ["--only-binary", ":all:"],
    ),
)
@mock.patch("piptools.sync.run")
def test_pip_install_flags_in_requirements_file(run, runner, install_flags):
    """
    Test the options from requirements.txt file pass to the pip install command.
    """
    with open(sync.DEFAULT_REQUIREMENTS_FILE, "w") as reqs:
        reqs.write(" ".join(install_flags) + "\n")
        reqs.write("six==1.10.0")

    out = runner.invoke(cli)
    assert out.exit_code == 0, out

    # Make sure pip install command has expected options
    call_args = [call[0][0] for call in run.call_args_list]
    called_install_options = [args[6:] for args in call_args if args[3] == "install"]
    assert called_install_options == [install_flags], f"Called args: {call_args}"


@mock.patch("piptools.sync.run")
def test_sync_ask_declined(run, runner):
    """
    Make sure nothing is installed if the confirmation is declined
    """
    with open(sync.DEFAULT_REQUIREMENTS_FILE, "w") as req_in:
        req_in.write("small-fake-a==1.10.0")

    runner.invoke(cli, ["--ask"], input="n\n")

    run.assert_not_called()


@mock.patch("piptools.sync.run")
def test_sync_ask_accepted(run, runner):
    """
    Make sure pip is called when the confirmation is accepted (even if
    --dry-run is given)
    """
    with open(sync.DEFAULT_REQUIREMENTS_FILE, "w") as req_in:
        req_in.write("small-fake-a==1.10.0")

    runner.invoke(cli, ["--ask", "--dry-run"], input="y\n")

    assert run.call_count == 2


def test_sync_dry_run_returns_non_zero_exit_code(runner):
    """
    Make sure non-zero exit code is returned when --dry-run is given.
    """
    with open(sync.DEFAULT_REQUIREMENTS_FILE, "w") as req_in:
        req_in.write("small-fake-a==1.10.0")

    out = runner.invoke(cli, ["--dry-run"])

    assert out.exit_code == 1


@mock.patch("piptools.sync.run")
def test_python_executable_option(
    run,
    runner,
    fake_dist,
):
    """
    Make sure sync command can run with `--python-executable` option.
    """
    with open(sync.DEFAULT_REQUIREMENTS_FILE, "w") as req_in:
        req_in.write("small-fake-a==1.10.0")

    custom_executable = os.path.abspath(sys.executable)

    runner.invoke(cli, ["--python-executable", custom_executable])

    assert run.call_count == 2

    call_args = [call[0][0] for call in run.call_args_list]
    called_uninstall_options = [
        args[:5] for args in call_args if args[3] == "uninstall"
    ]
    called_install_options = [args[:-1] for args in call_args if args[3] == "install"]

    assert called_uninstall_options == [
        [custom_executable, "-m", "pip", "uninstall", "-y"]
    ]
    assert called_install_options == [[custom_executable, "-m", "pip", "install", "-r"]]


@pytest.mark.parametrize(
    "python_executable",
    (
        "/tmp/invalid_executable",
        "invalid_python",
    ),
)
def test_invalid_python_executable(runner, python_executable):
    with open(sync.DEFAULT_REQUIREMENTS_FILE, "w") as req_in:
        req_in.write("small-fake-a==1.10.0")

    out = runner.invoke(cli, ["--python-executable", python_executable])
    assert out.exit_code == 2, out
    message = "Could not resolve '{}' as valid executable path or alias.\n"
    assert out.stderr == message.format(python_executable)


@mock.patch("piptools._internal._pip_api.get_pip_version_for_python_executable")
def test_invalid_pip_version_in_python_executable(
    get_pip_version_for_python_executable, runner, tmp_path
):
    with open(sync.DEFAULT_REQUIREMENTS_FILE, "w") as req_in:
        req_in.write("small-fake-a==1.10.0")

    # a dummy executable on Windows needs to end in `.exe` in order for
    # `shutil.which` to find it
    custom_executable = tmp_path / "custom_executable.exe"
    custom_executable.write_text("")

    custom_executable.chmod(0o700)

    get_pip_version_for_python_executable.return_value = Version("19.1")

    out = runner.invoke(cli, ["--python-executable", str(custom_executable)])
    assert out.exit_code == 2, out
    message = (
        "Target python executable '{}' has pip version 19.1 installed. "
        "Version"  # ">=20.3 is expected.\n" part is omitted
    )
    assert out.stderr.startswith(message.format(custom_executable))


@mock.patch("piptools.sync.run")
def test_default_python_executable_option(run, runner):
    """
    Make sure sys.executable is used when --python-executable is not provided.
    """
    with open(sync.DEFAULT_REQUIREMENTS_FILE, "w") as req_in:
        req_in.write("small-fake-a==1.10.0")

    runner.invoke(cli)

    assert run.call_count == 2

    call_args = [call[0][0] for call in run.call_args_list]
    called_install_options = [args[:-1] for args in call_args if args[3] == "install"]
    assert called_install_options == [
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
        ]
    ]


@mock.patch("piptools.sync.run")
def test_default_config_option(run, runner, make_config_file, tmpdir_cwd):
    make_config_file("dry-run", True)

    with open(sync.DEFAULT_REQUIREMENTS_FILE, "w") as reqs_txt:
        reqs_txt.write("six==1.10.0")

    out = runner.invoke(cli)

    assert out.exit_code == 1
    assert "Would install:" in out.stdout


@mock.patch("piptools.sync.run")
def test_config_option(run, runner, make_config_file):
    config_file = make_config_file("dry-run", True)

    with open(sync.DEFAULT_REQUIREMENTS_FILE, "w") as reqs_txt:
        reqs_txt.write("six==1.10.0")

    out = runner.invoke(cli, ["--config", config_file.as_posix()])

    assert out.exit_code == 1
    assert "Would install:" in out.stdout


@mock.patch("piptools.sync.run")
def test_no_config_option_overrides_config_with_defaults(run, runner, make_config_file):
    config_file = make_config_file("dry-run", True)

    with open(sync.DEFAULT_REQUIREMENTS_FILE, "w") as reqs_txt:
        reqs_txt.write("six==1.10.0")

    out = runner.invoke(cli, ["--no-config", "--config", config_file.as_posix()])

    assert out.exit_code == 0
    assert "Would install:" not in out.stdout


@mock.patch("piptools.sync.run")
def test_raise_error_on_unknown_config_option(run, runner, tmp_path, make_config_file):
    config_file = make_config_file("unknown-option", True)

    with open(sync.DEFAULT_REQUIREMENTS_FILE, "w") as reqs_txt:
        reqs_txt.write("six==1.10.0")

    out = runner.invoke(cli, ["--config", config_file.as_posix()])

    assert out.exit_code == 2
    assert "No such config key 'unknown_option'" in out.stderr


@mock.patch("piptools.sync.run")
def test_raise_error_on_invalid_config_option(run, runner, tmp_path, make_config_file):
    config_file = make_config_file("dry-run", ["invalid", "value"])

    with open(sync.DEFAULT_REQUIREMENTS_FILE, "w") as reqs_txt:
        reqs_txt.write("six==1.10.0")

    out = runner.invoke(cli, ["--config", config_file.as_posix()])

    assert out.exit_code == 2
    assert "Invalid value for config key 'dry_run': ['invalid', 'value']" in out.stderr


@mock.patch("piptools.sync.run")
def test_allow_in_config_pip_compile_option(run, runner, tmp_path, make_config_file):
    config_file = make_config_file("generate-hashes", True)  # pip-compile's option

    with open(sync.DEFAULT_REQUIREMENTS_FILE, "w") as reqs_txt:
        reqs_txt.write("six==1.10.0")

    out = runner.invoke(cli, ["--verbose", "--config", config_file.as_posix()])

    assert out.exit_code == 0
    assert "Using pip-tools configuration defaults found" in out.stderr


@mock.patch("piptools.sync.run")
def test_tool_specific_config_option(run, runner, make_config_file):
    config_file = make_config_file(
        "dry-run", True, section="pip-tools", subsection="sync"
    )

    with open(sync.DEFAULT_REQUIREMENTS_FILE, "w") as reqs_txt:
        reqs_txt.write("six==1.10.0")

    out = runner.invoke(cli, ["--config", config_file.as_posix()])

    assert out.exit_code == 1
    assert "Would install:" in out.stdout


# ---------------------------------------------------------------------------
# --python-executable: marker evaluation and protection use the TARGET env
# ---------------------------------------------------------------------------

FAKE_TARGET_EXECUTABLE = "/opt/pip-tools-test/fake-target-python"

SHARED_LOCK_LINES = (
    "shared-pkg==1.0.0 ; python_version < '3.10'\n"
    "other-pkg==2.0.0 ; python_version >= '3.10'\n"
)

#: Metadata of a target that has pip-tools installed with a dependency that
#: is only declared on Python < 3.10, plus its indirect dependency.
TARGET_TOOL_TREE = (
    (
        "pip-tools",
        "9.9.9",
        ("fake-tool-dep>=1.0 ; python_version < '3.10'",),
    ),
    (
        "fake-tool-dep",
        "1.2.3",
        ("fake-transitive>=1.0 ; python_version < '3.10'",),
    ),
    ("fake-transitive", "1.0.0", ()),
    ("other-pkg", "2.0.0", ()),
)


def _target_marker_environment(python_version: str = "3.9") -> dict[str, str]:
    environment = dict(default_marker_environment())
    environment["python_version"] = python_version
    environment["python_full_version"] = f"{python_version}.18"
    return environment


def _write_fake_target_tree(
    site_packages: Path,
    dists: tuple[tuple[str, str, tuple[str, ...]], ...] = TARGET_TOOL_TREE,
) -> None:
    site_packages.mkdir(parents=True, exist_ok=True)
    for name, version, requires in dists:
        dist_info = site_packages / f"{name.replace('-', '_')}-{version}.dist-info"
        dist_info.mkdir(parents=True, exist_ok=True)
        metadata = [
            "Metadata-Version: 2.1",
            f"Name: {name}",
            f"Version: {version}",
            *[f"Requires-Dist: {requirement}" for requirement in requires],
        ]
        (dist_info / "METADATA").write_text("\n".join(metadata) + "\n")


def _write_fake_target_executable(
    target_dir: Path,
    site_packages: Path,
    markers: dict[str, str],
    *,
    snapshot_mode: str = "json",
) -> Path:
    """Create a POSIX executable that double as a different Python target.

    It answers the two introspection snippets pip-tools sends: the pip
    version check (delegated to the test interpreter, which has pip) and
    the combined sys.path/marker snapshot (canned, so the simulated target
    can differ from the running interpreter).
    """
    executable = target_dir / "fake-target-python"
    script = f"""\
#!{sys.executable}
import json
import sys

SITE_PACKAGES = {str(site_packages)!r}
MARKERS = {markers!r}
SNAPSHOT_MODE = {snapshot_mode!r}

code = sys.argv[2] if len(sys.argv) >= 3 else ""
if "pip.__version__" in code:
    import pip

    print(pip.__version__)
elif "marker_environment" in code:
    if SNAPSHOT_MODE == "failure":
        print("target snapshot broken", file=sys.stderr)
        sys.exit(5)
    if SNAPSHOT_MODE == "bad-json":
        print("this is not json")
    else:
        print(json.dumps({{"sys_path": [SITE_PACKAGES], "marker_environment": MARKERS}}))
elif "sys.path" in code:
    print(json.dumps([SITE_PACKAGES]))
else:
    sys.exit(3)
"""
    executable.write_text(script)
    executable.chmod(0o700)
    return executable


def _plan_section(output: str, header: str) -> list[str]:
    lines = output.splitlines()
    if header not in lines:
        return []
    start = lines.index(header) + 1
    section = []
    for line in lines[start:]:
        if line.startswith("Would "):
            break
        if line.strip():
            section.append(line)
    return section


def test_python_executable_sync_plans_with_target_markers_and_protection(
    runner, fake_dist, tmp_path
):
    """Mocked target snapshot: merge/diff/protection all use target markers."""
    lock = tmp_path / "shared-lock.txt"
    lock.write_text(SHARED_LOCK_LINES)

    installed = [
        fake_dist(
            "pip-tools==9.9.9",
            ["fake-tool-dep>=1.0 ; python_version < '3.10'"],
        ),
        fake_dist(
            "fake-tool-dep==1.2.3",
            ["fake-transitive>=1.0 ; python_version < '3.10'"],
        ),
        fake_dist("fake-transitive==1.0.0"),
        fake_dist("other-pkg==2.0.0"),
    ]
    snapshot = sync._TargetEnvironment(
        marker_environment=_target_marker_environment("3.9"),
        installed_distributions=installed,
    )

    with (
        mock.patch("piptools.scripts.sync._validate_python_executable") as validate,
        mock.patch(
            "piptools.scripts.sync._get_target_environment",
            return_value=snapshot,
        ) as get_target_environment,
    ):
        out = runner.invoke(
            cli,
            [
                str(lock),
                "--python-executable",
                FAKE_TARGET_EXECUTABLE,
                "--dry-run",
            ],
        )

    assert out.exit_code == 1, out.output
    get_target_environment.assert_called_once_with(
        FAKE_TARGET_EXECUTABLE, user_only=False
    )
    validate.assert_called_once_with(FAKE_TARGET_EXECUTABLE)

    assert "Would install:" in out.stdout
    assert "shared-pkg==1.0.0" in out.stdout
    assert _plan_section(out.stdout, "Would uninstall:") == ["  other-pkg"]
    # The marker-gated tool dependency chain is protected via target markers.
    assert "fake-tool-dep" not in out.stdout
    assert "fake-transitive" not in out.stdout


def test_dry_run_plan_matches_actual_sync_plan(runner, fake_dist, tmp_path):
    """--dry-run and a real run compute the same install/uninstall plan."""
    lock = tmp_path / "shared-lock.txt"
    lock.write_text(SHARED_LOCK_LINES)

    installed = [
        fake_dist(
            "pip-tools==9.9.9",
            ["fake-tool-dep>=1.0 ; python_version < '3.10'"],
        ),
        fake_dist(
            "fake-tool-dep==1.2.3",
            ["fake-transitive>=1.0 ; python_version < '3.10'"],
        ),
        fake_dist("fake-transitive==1.0.0"),
        fake_dist("other-pkg==2.0.0"),
    ]
    snapshot = sync._TargetEnvironment(
        marker_environment=_target_marker_environment("3.9"),
        installed_distributions=installed,
    )

    with (
        mock.patch("piptools.scripts.sync._validate_python_executable"),
        mock.patch(
            "piptools.scripts.sync._get_target_environment",
            return_value=snapshot,
        ),
    ):
        dry_out = runner.invoke(
            cli,
            [
                str(lock),
                "--python-executable",
                FAKE_TARGET_EXECUTABLE,
                "--dry-run",
            ],
        )

        assert dry_out.exit_code == 1, dry_out.output
        assert _plan_section(dry_out.stdout, "Would uninstall:") == ["  other-pkg"]
        dry_install = _plan_section(dry_out.stdout, "Would install:")
        assert len(dry_install) == 1
        assert dry_install[0].strip() == "shared-pkg==1.0.0"

        install_req_lines: list[str] = []

        def _capture_pip_command(command, **_kwargs):
            if len(command) > 3 and command[3] == "install":
                req_file = command[command.index("-r") + 1]
                install_req_lines.extend(Path(req_file).read_text().splitlines())

        with mock.patch("piptools.sync.run") as run_mock:
            run_mock.side_effect = _capture_pip_command
            real_out = runner.invoke(
                cli,
                [str(lock), "--python-executable", FAKE_TARGET_EXECUTABLE],
            )

    assert real_out.exit_code == 0, real_out.output
    assert run_mock.call_count == 2
    uninstall_call = next(
        call for call in run_mock.call_args_list if call.args[0][3] == "uninstall"
    )
    uninstall_command = uninstall_call.args[0]
    assert uninstall_command[:5] == [
        FAKE_TARGET_EXECUTABLE,
        "-m",
        "pip",
        "uninstall",
        "-y",
    ]
    assert uninstall_command[5:] == ["other-pkg"]
    assert install_req_lines == ["shared-pkg==1.0.0"]


def test_target_environment_unavailable_exits_2_without_plan_or_pip(runner, tmp_path):
    """Unreadable target info: exit 2, no partial plan, no pip invocation."""
    lock = tmp_path / "lock.txt"
    lock.write_text("six==1.10.0\n")

    with (
        mock.patch("piptools.scripts.sync._validate_python_executable"),
        mock.patch(
            "piptools.scripts.sync._get_target_environment",
            side_effect=TargetEnvironmentError("target snapshot unavailable"),
        ),
        mock.patch("piptools.sync.run") as run_mock,
    ):
        out = runner.invoke(
            cli,
            [
                str(lock),
                "--python-executable",
                FAKE_TARGET_EXECUTABLE,
                "--dry-run",
            ],
        )

    assert out.exit_code == 2
    assert "target snapshot unavailable" in out.stderr
    assert "Would install" not in out.stdout
    assert "Would uninstall" not in out.stdout
    run_mock.assert_not_called()


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the integration double uses a POSIX shebang executable",
)
def test_python_executable_target_markers_end_to_end(runner, tmp_path):
    """Full loader + metadata scan path against a canned Python 3.9 target."""
    target_root = tmp_path / "target-py39"
    site_packages = target_root / "site-packages"
    _write_fake_target_tree(site_packages)
    executable = _write_fake_target_executable(
        target_root, site_packages, _target_marker_environment("3.9")
    )
    lock = tmp_path / "shared-lock.txt"
    lock.write_text(SHARED_LOCK_LINES)

    out = runner.invoke(
        cli,
        [str(lock), "--python-executable", str(executable), "--dry-run"],
    )

    assert out.exit_code == 1, out.output
    assert _plan_section(out.stdout, "Would uninstall:") == ["  other-pkg"]
    assert _plan_section(out.stdout, "Would install:") == ["  shared-pkg==1.0.0"]
    assert "fake-tool-dep" not in out.stdout
    assert "fake-transitive" not in out.stdout


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the integration double uses a POSIX shebang executable",
)
def test_two_targets_in_one_process_use_their_own_marker_snapshots(runner, tmp_path):
    """Two consecutive CLI calls in one process judge two targets separately."""
    lock = tmp_path / "shared-lock.txt"
    lock.write_text(SHARED_LOCK_LINES)

    py39_root = tmp_path / "target-py39"
    py39_site = py39_root / "site-packages"
    _write_fake_target_tree(py39_site)
    py39_executable = _write_fake_target_executable(
        py39_root, py39_site, _target_marker_environment("3.9")
    )

    py311_root = tmp_path / "target-py311"
    py311_site = py311_root / "site-packages"
    # Same installed metadata and same lock; only the reported markers differ.
    _write_fake_target_tree(py311_site)
    py311_executable = _write_fake_target_executable(
        py311_root, py311_site, _target_marker_environment("3.11")
    )

    out_py39 = runner.invoke(
        cli,
        [str(lock), "--python-executable", str(py39_executable), "--dry-run"],
    )
    assert out_py39.exit_code == 1, out_py39.output
    assert _plan_section(out_py39.stdout, "Would install:") == ["  shared-pkg==1.0.0"]
    assert _plan_section(out_py39.stdout, "Would uninstall:") == ["  other-pkg"]
    assert "fake-tool-dep" not in out_py39.stdout

    out_py311 = runner.invoke(
        cli,
        [str(lock), "--python-executable", str(py311_executable), "--dry-run"],
    )
    assert out_py311.exit_code == 1, out_py311.output
    # The py<3.10 lock entry is inactive on the 3.11 target, and the
    # marker-gated protection edges are dead, so the tool deps are uninstalled.
    assert "Would install:" not in out_py311.stdout
    assert _plan_section(out_py311.stdout, "Would uninstall:") == [
        "  fake-tool-dep",
        "  fake-transitive",
    ]


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the integration double uses a POSIX shebang executable",
)
@pytest.mark.parametrize("snapshot_mode", ("failure", "bad-json"))
def test_python_executable_unreadable_target_exits_2(runner, tmp_path, snapshot_mode):
    """A target that cannot report its snapshot fails cleanly with code 2."""
    target_root = tmp_path / "target-broken"
    site_packages = target_root / "site-packages"
    _write_fake_target_tree(site_packages)
    executable = _write_fake_target_executable(
        target_root,
        site_packages,
        _target_marker_environment("3.9"),
        snapshot_mode=snapshot_mode,
    )
    lock = tmp_path / "lock.txt"
    lock.write_text("six==1.10.0\n")

    with mock.patch("piptools.sync.run") as run_mock:
        out = runner.invoke(
            cli,
            [
                str(lock),
                "--python-executable",
                str(executable),
                "--dry-run",
            ],
        )

    assert out.exit_code == 2, out.output
    assert "Would install" not in out.stdout
    assert "Would uninstall" not in out.stdout
    run_mock.assert_not_called()
