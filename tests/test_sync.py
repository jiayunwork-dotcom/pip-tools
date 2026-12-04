from __future__ import annotations

import io
import os
import sys
import tempfile
from collections import Counter
from unittest import mock

import pytest
from pip._internal.utils.urls import path_to_url
from pip._vendor.packaging.markers import (
    default_environment as default_marker_environment,
)

from piptools.exceptions import IncompatibleRequirements
from piptools.sync import (
    dependency_tree,
    diff,
    get_dists_to_ignore,
    merge,
    sync,
)
from piptools.utils import key_from_ireq

from .constants import PACKAGES_PATH


def target_marker_environment(
    python_version: str = "3.9", sys_platform: str = "linux", **overrides: str
) -> dict[str, str]:
    """Build a full PEP 508 marker environment for a fake target.

    The values start from the running interpreter's defaults so that marker
    keys not overridden here stay valid, while the keys relevant to the
    regression scenarios are pinned to the simulated target.
    """
    environment = dict(default_marker_environment())
    environment["python_version"] = python_version
    environment["python_full_version"] = f"{python_version}.18"
    environment["sys_platform"] = sys_platform
    environment.update(overrides)
    return environment


@pytest.fixture
def mocked_tmp_file():
    with mock.patch.object(tempfile, "NamedTemporaryFile") as m:
        yield m.return_value


@pytest.fixture
def mocked_tmp_req_file(mocked_tmp_file):
    with mock.patch("os.unlink"):
        mocked_tmp_file.name = "requirements.txt"
        yield mocked_tmp_file


@pytest.mark.parametrize(
    ("installed", "root", "expected"),
    (
        ([], "pip-tools", []),
        ([("pip-tools==1", [])], "pip-tools", ["pip-tools"]),
        ([("pip-tools==1", []), ("django==1.7", [])], "pip-tools", ["pip-tools"]),
        (
            [("pip-tools==1", ["click>=2"]), ("django==1.7", []), ("click==3", [])],
            "pip-tools",
            ["pip-tools", "click"],
        ),
        (
            [("pip-tools==1", ["click>=2"]), ("django==1.7", []), ("click==1", [])],
            "pip-tools",
            ["pip-tools"],
        ),
        (
            [("root==1", ["child==2"]), ("child==2", ["grandchild==3"])],
            "root",
            ["root", "child"],
        ),
        (
            [
                ("root==1", ["child==2"]),
                ("child==2", ["grandchild==3"]),
                ("grandchild==3", []),
            ],
            "root",
            ["root", "child", "grandchild"],
        ),
        (
            [("root==1", ["child==2"]), ("child==2", ["root==1"])],
            "root",
            ["root", "child"],
        ),
    ),
)
def test_dependency_tree(fake_dist, installed, root, expected):
    installed = {
        distribution.key: distribution
        for distribution in (fake_dist(name, deps) for name, deps in installed)
    }

    actual = dependency_tree(installed, root)
    assert actual == set(expected)


def test_merge_detect_conflicts(from_line):
    requirements = [from_line("flask==1"), from_line("flask==2")]

    with pytest.raises(IncompatibleRequirements):
        merge(requirements, ignore_conflicts=False)


def test_merge_ignore_conflicts(from_line):
    requirements = [from_line("flask==1"), from_line("flask==2")]

    assert Counter(requirements[1:2]) == Counter(
        merge(requirements, ignore_conflicts=True)
    )


def test_merge(from_line):
    requirements = [
        from_line("flask==1"),
        from_line("flask==1"),
        from_line("django==2"),
    ]

    assert Counter(requirements[1:3]) == Counter(
        merge(requirements, ignore_conflicts=False)
    )


def test_merge_urls(from_line):
    requirements = [
        from_line("file:///example.zip#egg=example"),
        from_line("example"),
        from_line("file:///unrelated.zip"),
    ]

    assert Counter(requirements[1:]) == Counter(
        merge(requirements, ignore_conflicts=False)
    )


@pytest.mark.parametrize(
    "install_req",
    (
        "from_line",
        "from_editable",
    ),
)
def test_merge_no_name_urls(install_req, request):
    install_req = request.getfixturevalue(install_req)
    url = "file:///example.zip"
    requirements = [
        install_req(url),
        install_req(url),
    ]

    assert Counter(requirements[1:]) == Counter(
        merge(requirements, ignore_conflicts=False)
    )


def test_diff_should_do_nothing():
    installed = []  # empty env
    reqs = []  # no requirements

    to_install, to_uninstall = diff(reqs, installed)
    assert to_install == set()
    assert to_uninstall == set()


def test_diff_should_install(from_line):
    installed = []  # empty env
    reqs = [from_line("django==1.8")]

    to_install, to_uninstall = diff(reqs, installed)
    assert {str(x.req) for x in to_install} == {"django==1.8"}
    assert to_uninstall == set()


def test_diff_should_uninstall(fake_dist):
    installed = [fake_dist("django==1.8")]
    reqs = []

    to_install, to_uninstall = diff(reqs, installed)
    assert to_install == set()
    assert to_uninstall == {"django"}  # no version spec when uninstalling


def test_diff_should_not_uninstall(fake_dist):
    ignored = (
        "pip==7.1.0",
        "pip-tools==1.1.1",
        "pip-review==1.1.1",
        "pkg-resources==0.0.0",
        "python==3.0",
        "wsgiref==0.1",
        "argparse==0.1",
    )
    # on Python 3.12 and above, `ensurepip` and `venv` do not default to installing
    # 'setuptools' -- as such, `pip` changes behavior on many Python 3.12 environments
    # to use isolated builds
    if sys.version_info < (3, 12):
        ignored += (
            "setuptools==34.0.0",
            "wheel==0.29.0",
            "distribute==0.1",
        )
    installed = [fake_dist(pkg) for pkg in ignored]
    reqs = []

    to_uninstall = diff(reqs, installed)[1]
    assert to_uninstall == set()


def test_diff_should_update(fake_dist, from_line):
    installed = [fake_dist("django==1.7")]
    reqs = [from_line("django==1.8")]

    to_install, to_uninstall = diff(reqs, installed)
    assert {str(x.req) for x in to_install} == {"django==1.8"}
    assert to_uninstall == set()


def test_diff_should_install_with_markers(from_line):
    installed = []
    reqs = [from_line("subprocess32==3.2.7 ; python_version=='2.7'")]

    to_install, to_uninstall = diff(reqs, installed)
    assert to_install == set()
    assert to_uninstall == set()


def test_diff_should_uninstall_with_markers(fake_dist, from_line):
    installed = [fake_dist("subprocess32==3.2.7")]
    reqs = [from_line("subprocess32==3.2.7 ; python_version=='2.7'")]

    to_install, to_uninstall = diff(reqs, installed)
    assert to_install == set()
    assert to_uninstall == {"subprocess32"}


# ---------------------------------------------------------------------------
# Target-environment marker handling (pip-sync --python-executable)
# ---------------------------------------------------------------------------


def test_merge_evaluates_markers_against_target_environment(from_line):
    """Lock entries inactive in the target are dropped during merge."""
    target_env = target_marker_environment(python_version="3.9")
    requirements = [
        from_line("shared-pkg==1.0.0 ; python_version < '3.10'"),
        from_line("other-pkg==2.0.0 ; python_version >= '3.10'"),
    ]

    merged = merge(requirements, ignore_conflicts=False, marker_environment=target_env)

    assert {key_from_ireq(req) for req in merged} == {"shared-pkg"}


def test_merge_inactive_target_entry_does_not_trigger_conflict(from_line):
    """Conflicting pins isolated by markers exclusive to the target are fine."""
    # The initiating interpreter is Python 3.11 (>= 3.10), but the target is
    # Python 3.9 (< 3.10): only the ``six<1`` entry is active in the target.
    target_env = target_marker_environment(python_version="3.9")
    requirements = [
        from_line("six>1.0 ; python_version >= '3.10'"),
        from_line("six<1.0 ; python_version < '3.10'"),
    ]

    merged = merge(requirements, ignore_conflicts=False, marker_environment=target_env)

    assert len(list(merged)) == 1
    merged_req = next(iter(merged))
    assert str(merged_req.specifier) == "<1.0"


def test_merge_conflict_between_entries_active_in_target_raises(from_line):
    """When both conflicting entries hold in the target, the old rule applies."""
    target_env = target_marker_environment(sys_platform="linux")
    requirements = [
        from_line("six>1.0 ; sys_platform == 'linux'"),
        from_line("six<1.0 ; sys_platform == 'linux'"),
    ]

    with pytest.raises(IncompatibleRequirements):
        merge(requirements, ignore_conflicts=False, marker_environment=target_env)


def test_merge_conflict_active_in_target_respects_force(from_line):
    """``--force`` keeps the last active target entry, as on the default path."""
    target_env = target_marker_environment(sys_platform="linux")
    requirements = [
        from_line("six==1.0 ; sys_platform == 'linux'"),
        from_line("six==2.0 ; sys_platform == 'linux'"),
    ]

    merged = merge(requirements, ignore_conflicts=True, marker_environment=target_env)

    assert len(list(merged)) == 1
    assert next(iter(merged)).specifier == from_line("six==2.0").specifier


def test_diff_ignores_lock_entry_inactive_in_target(fake_dist, from_line):
    """An inactive target entry cannot make an installed dist satisfy the lock."""
    target_env = target_marker_environment(python_version="3.9")
    installed = [fake_dist("other-pkg==2.0.0")]
    reqs = [from_line("other-pkg==2.0.0 ; python_version >= '3.10'")]

    to_install, to_uninstall = diff(reqs, installed, marker_environment=target_env)

    assert to_install == set()
    assert to_uninstall == {"other-pkg"}


def test_diff_installs_entry_active_only_in_target(from_line):
    """An entry false under the initiator but true in the target is installed."""
    target_env = target_marker_environment(python_version="3.9")
    reqs = [from_line("shared-pkg==1.0.0 ; python_version < '3.10'")]

    to_install, to_uninstall = diff(reqs, [], marker_environment=target_env)

    assert len(to_install) == 1
    installed_req = next(iter(to_install))
    assert str(installed_req.req) == "shared-pkg==1.0.0"
    assert str(installed_req.markers) == 'python_version < "3.10"'
    assert to_uninstall == set()


def test_diff_matches_installed_version_for_target_active_marker(fake_dist, from_line):
    target_env = target_marker_environment(python_version="3.9")
    installed = [fake_dist("shared-pkg==1.0.0")]
    reqs = [from_line("shared-pkg==1.0.0 ; python_version < '3.10'")]

    assert diff(reqs, installed, marker_environment=target_env) == (set(), set())


@pytest.mark.parametrize(
    ("python_version", "sys_platform", "expected"),
    (
        # Target Python 3.9 on Linux: both marker edges hold.
        ("3.9", "linux", {"pip-tools", "fake-dep", "fake-trans"}),
        # Target Python 3.11: the python_version edge to fake-dep is dead,
        # so protection stops at pip-tools.
        ("3.11", "linux", {"pip-tools"}),
        # Target Python 3.9 on Windows: the first edge holds but the
        # sys_platform-gated indirect edge to fake-trans does not.
        ("3.9", "win32", {"pip-tools", "fake-dep"}),
    ),
)
def test_dependency_tree_markers_evaluated_against_target(
    fake_dist, python_version, sys_platform, expected
):
    installed = {
        distribution.key: distribution
        for distribution in (
            fake_dist(
                "pip-tools==1",
                ["fake-dep>=1 ; python_version < '3.10'"],
            ),
            fake_dist(
                "fake-dep==2",
                ["fake-trans>=1 ; sys_platform == 'linux'"],
            ),
            fake_dist("fake-trans==1"),
        )
    }
    target_env = target_marker_environment(
        python_version=python_version, sys_platform=sys_platform
    )

    assert (
        dependency_tree(installed, "pip-tools", marker_environment=target_env)
        == expected
    )


def test_dependency_tree_requires_satisfying_installed_version(fake_dist):
    """A marker-active edge still fails to propagate when the version misses."""
    target_env = target_marker_environment(python_version="3.9")
    installed = {
        distribution.key: distribution
        for distribution in (
            fake_dist(
                "pip-tools==1",
                ["fake-dep>=1 ; python_version < '3.10'"],
            ),
            fake_dist("fake-dep==0.5"),
        )
    }

    assert dependency_tree(installed, "pip-tools", marker_environment=target_env) == {
        "pip-tools"
    }


def test_get_dists_to_ignore_uses_alternative_protection_relationships(fake_dist):
    """A failed marker edge does not unprotect a package reached elsewhere."""
    # Target is Python 3.11: the pip-tools -> shared-dep marker edge is dead,
    # but the ungated pip -> shared-dep edge still protects shared-dep.
    target_env = target_marker_environment(python_version="3.11")
    installed = [
        fake_dist(
            "pip-tools==1",
            [
                "shared-dep>=1 ; python_version < '3.10'",
                "orphan-dep>=1 ; python_version < '3.10'",
            ],
        ),
        fake_dist("pip==26.0", ["shared-dep>=1"]),
        fake_dist("shared-dep==1.0"),
        fake_dist("orphan-dep==1.0"),
    ]

    ignored = set(get_dists_to_ignore(installed, marker_environment=target_env))

    assert {"pip-tools", "pip", "shared-dep"} <= ignored
    assert "orphan-dep" not in ignored

    # On a Python 3.9 target the pip-tools marker edges hold too, so the
    # orphan dependency becomes protected as well.
    py39_env = target_marker_environment(python_version="3.9")
    ignored_py39 = set(get_dists_to_ignore(installed, marker_environment=py39_env))
    assert "orphan-dep" in ignored_py39


def test_diff_protection_tree_uses_target_markers_end_to_end(fake_dist, from_line):
    """The full diff protects target-only tool dependencies via target markers."""
    target_env = target_marker_environment(python_version="3.9")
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
    # This lock entry is active under the initiating Python 3.11 but not
    # under the simulated Python 3.9 target.
    reqs = [from_line("other-pkg==2.0.0 ; python_version >= '3.10'")]

    to_install, to_uninstall = diff(reqs, installed, marker_environment=target_env)

    assert to_install == set()
    assert to_uninstall == {"other-pkg"}

    # With the initiating (Python 3.11) marker environment the protection
    # edges are dead and the tool dependencies would be uninstalled -- the
    # bug being fixed.
    initiator_env = target_marker_environment(python_version="3.11")
    _, buggy_uninstall = diff(reqs, installed, marker_environment=initiator_env)
    assert buggy_uninstall == {"fake-tool-dep", "fake-transitive"}


def test_diff_leave_packaging_packages_alone(fake_dist, from_line):
    # Suppose an env contains Django, and pip itself
    installed = [
        fake_dist("django==1.7"),
        fake_dist("first==2.0.1"),
        fake_dist("pip==7.1.0"),
    ]

    # Then this Django-only requirement should keep pip around (i.e. NOT
    # uninstall it), but uninstall first
    reqs = [from_line("django==1.7")]

    to_install, to_uninstall = diff(reqs, installed)
    assert to_install == set()
    assert to_uninstall == {"first"}


def test_diff_leave_piptools_and_its_dependencies_alone(fake_dist, from_line):
    # Suppose an env contains Django, and pip-tools itself (including all of
    # its dependencies)
    installed = [
        fake_dist("django==1.7"),
        fake_dist("first==2.0.1"),
        fake_dist("pip-tools==1.1.1", ["click>=4", "first", "six", "build"]),
        fake_dist("six==1.9.0"),
        fake_dist("click==4.1"),
        fake_dist("foobar==0.3.6"),
        fake_dist("build==0.10.0", ["pyproject_hooks"]),
        fake_dist("pyproject_hooks==1.0.0"),
    ]

    # Then this Django-only requirement should keep pip around (i.e. NOT
    # uninstall it), but uninstall first
    reqs = [from_line("django==1.7")]

    to_install, to_uninstall = diff(reqs, installed)
    assert to_install == set()
    assert to_uninstall == {"foobar"}


def test_diff_with_editable(fake_dist, from_editable):
    installed = [fake_dist("small-fake-with-deps==0.0.1"), fake_dist("six==1.10.0")]
    path_to_package = os.path.join(PACKAGES_PATH, "small_fake_with_deps")
    reqs = [from_editable(path_to_package)]
    to_install, to_uninstall = diff(reqs, installed)

    # FIXME: The editable package is uninstalled and reinstalled, including
    # all its dependencies, even if the version numbers match.
    assert to_uninstall == {"six", "small-fake-with-deps"}

    assert len(to_install) == 1
    package = list(to_install)[0]
    assert package.editable
    assert package.link.url == path_to_url(path_to_package)


def test_diff_with_matching_url_hash(fake_dist, from_line):
    # if URL version is explicitly provided, use it to avoid reinstalling
    line = "example@file:///example.zip#sha1=abc"
    installed = [fake_dist(line)]
    reqs = [from_line(line)]

    to_install, to_uninstall = diff(reqs, installed)
    assert to_install == set()
    assert to_uninstall == set()


@pytest.mark.parametrize(
    ("installed_dist", "compiled_req"),
    (
        pytest.param("Django==1.7", "django==1.7", id="case insensitive"),
        pytest.param(
            "jaraco.classes==3.2",
            "jaraco-classes==3.2",
            id="different namespace notation",
        ),
    ),
)
def test_diff_respects_canonical_package_names(
    fake_dist, from_line, installed_dist, compiled_req
):
    installed = [fake_dist(installed_dist)]
    reqs = [from_line(compiled_req)]
    to_install, to_uninstall = diff(reqs, installed)
    assert to_install == set()
    assert to_uninstall == set()


def test_diff_with_no_url_hash(fake_dist, from_line):
    # if URL hash is not provided, assume the contents have
    # changed and reinstall
    line = "example@file:///example.zip"
    installed = [fake_dist(line)]
    reqs = [from_line(line)]

    to_install, to_uninstall = diff(reqs, installed)
    assert to_install == set(reqs)
    assert to_uninstall == {"example"}


def test_diff_with_unequal_url_hash(fake_dist, from_line):
    # if URL hashes mismatch, assume the contents have
    # changed and reinstall
    line = "example@file:///example.zip#"
    installed = [fake_dist(line + "sha1=abc")]
    reqs = [from_line(line + "sha1=def")]

    to_install, to_uninstall = diff(reqs, installed)
    assert to_install == set(reqs)
    assert to_uninstall == {"example @ file:///example.zip#sha1=abc"}


def test_sync_install_temporary_requirement_file(
    from_line, from_editable, mocked_tmp_req_file
):
    with mock.patch("piptools.sync.run") as run:
        to_install = {from_line("django==1.8")}
        sync(to_install, set())
        run.assert_called_once_with(
            [sys.executable, "-m", "pip", "install", "-r", mocked_tmp_req_file.name],
            check=True,
        )


def test_temporary_requirement_file_deleted(from_line, from_editable, mocked_tmp_file):
    with mock.patch("piptools.sync.run"):
        to_install = {from_line("django==1.8")}

        with mock.patch("os.unlink") as unlink:
            sync(to_install, set())

            unlink.assert_called_once_with(mocked_tmp_file.name)


def test_sync_requirement_file(from_line, from_editable, mocked_tmp_req_file):
    with mock.patch("piptools.sync.run"):
        to_install = {
            from_line("django==1.8"),
            from_editable("git+git://fake.org/x/y.git#egg=y"),
            from_line("click==4.0"),
            from_editable("git+git://fake.org/i/j.git#egg=j"),
            from_line("pytz==2017.2"),
        }

        sync(to_install, set())

        expected = (
            "click==4.0\n"
            "django==1.8\n"
            "-e git+git://fake.org/i/j.git#egg=j\n"
            "pytz==2017.2\n"
            "-e git+git://fake.org/x/y.git#egg=y"
        )
        mocked_tmp_req_file.write.assert_called_once_with(expected)


def test_sync_requirement_file_with_hashes(
    from_line, from_editable, mocked_tmp_req_file
):
    with mock.patch("piptools.sync.run"):
        to_install = {
            from_line(
                "django==1.8",
                hash_options={
                    "sha256": [
                        "6a03ce2feafdd193a0ba8a26dbd9773e"
                        "757d2e5d5e7933a62eac129813bd381a"
                    ]
                },
            ),
            from_line(
                "click==4.0",
                hash_options={
                    "sha256": [
                        "9ab1d313f99b209f8f71a629f3683303"
                        "0c8d7c72282cf7756834baf567dca662"
                    ]
                },
            ),
            from_line(
                "pytz==2017.2",
                hash_options={
                    "sha256": [
                        "d1d6729c85acea542367138286862712"
                        "9432fba9a89ecbb248d8d1c7a9f01c67",
                        "f5c056e8f62d45ba8215e5cb8f50dfcc"
                        "b198b4b9fbea8500674f3443e4689589",
                    ]
                },
            ),
        }

        sync(to_install, set())

        expected = (
            "click==4.0 \\\n"
            "    --hash=sha256:9ab1d313f99b209f8f71a629"
            "f36833030c8d7c72282cf7756834baf567dca662\n"
            "django==1.8 \\\n"
            "    --hash=sha256:6a03ce2feafdd193a0ba8a26"
            "dbd9773e757d2e5d5e7933a62eac129813bd381a\n"
            "pytz==2017.2 \\\n"
            "    --hash=sha256:d1d6729c85acea542367138286"
            "8627129432fba9a89ecbb248d8d1c7a9f01c67 \\\n"
            "    --hash=sha256:f5c056e8f62d45ba8215e5cb8f"
            "50dfccb198b4b9fbea8500674f3443e4689589"
        )
        mocked_tmp_req_file.write.assert_called_once_with(expected)


def test_sync_up_to_date(capsys, runner):
    """
    Everything up-to-date should be printed.
    """
    sync(set(), set())
    captured = capsys.readouterr()
    assert captured.out.splitlines() == ["Everything up-to-date"]
    assert captured.err == ""


@mock.patch("piptools.sync.run")
def test_sync_verbose(run, from_line):
    """
    The -q option has to be passed to every pip calls.
    """
    sync({from_line("django==1.8")}, {from_line("click==4.0")})
    assert run.call_count == 2
    for call in run.call_args_list:
        run_args = call[0][0]
        assert "-q" not in run_args


@pytest.mark.parametrize(
    ("to_install", "to_uninstall", "expected_message"),
    (
        ({"django==1.8", "click==4.0"}, set(), "Would install:"),
        (set(), {"django==1.8", "click==4.0"}, "Would uninstall:"),
    ),
)
def test_sync_dry_run(
    capsys, runner, from_line, to_install, to_uninstall, expected_message
):
    """
    Sync with --dry-run option prints what's is going to be installed/uninstalled.
    """
    to_install = {from_line(pkg) for pkg in to_install}
    sync(to_install, to_uninstall, dry_run=True)
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [
        expected_message,
        "  click==4.0",
        "  django==1.8",
    ]
    assert captured.err == ""


@pytest.mark.parametrize(
    ("to_install", "to_uninstall", "expected_message"),
    (
        ({"django==1.8", "click==4.0"}, set(), "Would install:"),
        (set(), {"django==1.8", "click==4.0"}, "Would uninstall:"),
    ),
)
@mock.patch("piptools.sync.run")
def test_sync_ask_declined(
    run, monkeypatch, capsys, from_line, to_install, to_uninstall, expected_message
):
    """
    Sync with --ask option does a dry run if the user declines
    """

    monkeypatch.setattr("sys.stdin", io.StringIO("n\n"))
    to_install = {from_line(pkg) for pkg in to_install}
    sync(to_install, to_uninstall, ask=True)

    captured = capsys.readouterr()
    assert captured.out.splitlines() == [
        expected_message,
        "  click==4.0",
        "  django==1.8",
        "Would you like to proceed with these changes? [y/N]: ",
    ]
    assert captured.err == ""
    run.assert_not_called()


@pytest.mark.parametrize("dry_run", (True, False))
@mock.patch("piptools.sync.run")
def test_sync_ask_accepted(run, monkeypatch, capsys, from_line, dry_run):
    """
    pip should be called as normal when the user confirms, even with dry_run
    """
    monkeypatch.setattr("sys.stdin", io.StringIO("y\n"))
    sync(
        {from_line("django==1.8")},
        {from_line("click==4.0")},
        ask=True,
        dry_run=dry_run,
    )

    assert run.call_count == 2
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [
        "Would uninstall:",
        "  click==4.0",
        "Would install:",
        "  django==1.8",
        "Would you like to proceed with these changes? [y/N]: ",
    ]
    assert captured.err == ""


@mock.patch("piptools.sync.run")
def test_sync_uninstall_pip_command(run):
    to_uninstall = ["six", "django", "pytz", "click"]

    sync(set(), to_uninstall)
    run.assert_called_once_with(
        [sys.executable, "-m", "pip", "uninstall", "-y", *sorted(to_uninstall)],
        check=True,
    )
