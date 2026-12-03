from __future__ import annotations

import contextlib
import json
import os
import site
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

from piptools import profiles
from piptools._compat import Distribution
from piptools.profiles import (
    Ledger,
    ProfileError,
    compute_plan,
    journal_path_for,
    load_journal,
    load_ledger,
    parse_profile_lock,
    parse_profile_lock_text,
    save_ledger,
)
from piptools.scripts import sync as sync_script
from piptools.scripts.sync import cli

from .constants import MINIMAL_WHEELS_PATH

# ---------------------------------------------------------------------------
# Lock manifest parsing
# ---------------------------------------------------------------------------


def test_parse_lock_allows_empty_blank_lines_and_comments():
    text = """
    # a comment

    small-fake-a==0.1   # trailing comment
    Small_Fake_B==0.2
    """
    entries = parse_profile_lock_text(text, source="test")
    assert entries == {"small-fake-a": "0.1", "small-fake-b": "0.2"}


def test_parse_lock_empty_manifest_is_valid():
    assert parse_profile_lock_text("", source="test") == {}
    assert parse_profile_lock_text("# only a comment\n\n", source="test") == {}


@pytest.mark.parametrize(
    "line",
    [
        "small-fake-a",  # missing pin
        "small-fake-a>=0.1",  # not an exact pin
        "small-fake-a==0.1==0.2",  # malformed version
        "small-fake-a==",  # empty version
        "small-fake-a ==0.1",  # inner whitespace
        "small_fake_a[extra]==0.1",  # extras
        "small-fake-a @ https://example.com/pkg.whl",  # direct URL
        "-r other.txt",  # option line
        "--index-url https://example.com",  # option line
        "==0.1",  # missing name
    ],
)
def test_parse_lock_rejects_invalid_lines(line):
    with pytest.raises(ProfileError):
        parse_profile_lock_text(line + "\n", source="test")


def test_parse_lock_rejects_duplicate_packages():
    with pytest.raises(ProfileError, match="duplicate"):
        parse_profile_lock_text("small-fake-a==0.1\nSmall-Fake-A==0.2\n", source="t")


def test_parse_lock_rejects_unreadable_and_non_utf8_files(tmp_path):
    with pytest.raises(ProfileError, match="Cannot read lock file"):
        parse_profile_lock(tmp_path / "missing.lock")
    bad = tmp_path / "bad.lock"
    bad.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ProfileError, match="UTF-8"):
        parse_profile_lock(bad)


# ---------------------------------------------------------------------------
# Plan computation
# ---------------------------------------------------------------------------


def _plan(
    profile="app", manifest=None, profiles_map=None, managed=None, installed=None
):
    ledger = Ledger(profiles=profiles_map or {}, managed=managed or {})
    return compute_plan(
        profile=profile,
        manifest=manifest or {},
        ledger=ledger,
        installed=installed or {},
    )


def test_plan_first_sync_installs_everything_and_marks_managed():
    plan = _plan(manifest={"a": "1.0", "b": "2.0"})
    assert plan.to_install == {"a": "1.0", "b": "2.0"}
    assert plan.to_uninstall == {}
    assert plan.final_profiles == {"app": {"a": "1.0", "b": "2.0"}}
    assert plan.final_managed == {"a": "1.0", "b": "2.0"}


def test_plan_satisfied_environment_has_no_changes():
    plan = _plan(
        manifest={"a": "1.0"},
        profiles_map={"app": {"a": "1.0"}},
        managed={"a": "1.0"},
        installed={"a": "1.0"},
    )
    assert not plan.has_changes


def test_plan_version_comparison_follows_pep440():
    plan = _plan(
        manifest={"a": "1.0"},
        profiles_map={"app": {"a": "1.0"}},
        managed={"a": "1.0"},
        installed={"a": "1.0.0"},
    )
    assert not plan.has_changes


def test_plan_borrows_matching_unmanaged_package():
    plan = _plan(manifest={"a": "1.0"}, installed={"a": "1.0"})
    assert plan.to_install == {}
    assert plan.final_managed == {}  # borrowed, never managed


def test_plan_rejects_unmanaged_version_mismatch():
    with pytest.raises(ProfileError, match="not managed by any profile"):
        _plan(manifest={"a": "2.0"}, installed={"a": "1.0"})


def test_plan_rejects_other_profile_version_conflict():
    with pytest.raises(ProfileError, match="claimed by profile 'other'"):
        _plan(
            manifest={"a": "2.0"},
            profiles_map={"other": {"a": "1.0"}},
            managed={"a": "1.0"},
            installed={"a": "1.0"},
        )


def test_plan_allows_same_version_claimed_by_other_profile():
    plan = _plan(
        manifest={"a": "1.0"},
        profiles_map={"other": {"a": "1.0"}},
        managed={"a": "1.0"},
        installed={"a": "1.0"},
    )
    assert not plan.has_changes
    assert plan.final_profiles == {"app": {"a": "1.0"}, "other": {"a": "1.0"}}


def test_plan_upgrades_own_managed_package():
    plan = _plan(
        manifest={"a": "2.0"},
        profiles_map={"app": {"a": "1.0"}},
        managed={"a": "1.0"},
        installed={"a": "1.0"},
    )
    assert plan.to_install == {"a": "2.0"}
    assert plan.to_uninstall == {}
    assert plan.final_managed == {"a": "2.0"}


def test_plan_withdraws_claims_and_uninstalls_only_managed():
    plan = _plan(
        manifest={},
        profiles_map={"app": {"a": "1.0", "b": "2.0"}},
        managed={"a": "1.0"},  # b was borrowed, not managed
        installed={"a": "1.0", "b": "2.0"},
    )
    assert plan.to_uninstall == {"a": "1.0"}
    assert plan.final_profiles == {"app": {}}
    assert plan.final_managed == {}


def test_plan_keeps_shared_package_until_last_claim_withdrawn():
    plan = _plan(
        manifest={},
        profiles_map={"app": {"a": "1.0"}, "other": {"a": "1.0"}},
        managed={"a": "1.0"},
        installed={"a": "1.0"},
    )
    assert plan.to_uninstall == {}
    assert plan.final_managed == {"a": "1.0"}


def test_plan_reinstalls_managed_package_missing_from_environment():
    plan = _plan(
        manifest={"a": "1.0"},
        profiles_map={"app": {"a": "1.0"}},
        managed={"a": "1.0"},
        installed={},
    )
    assert plan.to_install == {"a": "1.0"}


# ---------------------------------------------------------------------------
# Ledger validation
# ---------------------------------------------------------------------------


def _write_state(path, **overrides):
    payload = {
        "version": 1,
        "environment": {"prefix": profiles.current_environment_id()},
        "profiles": {"app": {"a": "1.0"}},
        "managed": {"a": "1.0"},
    }
    payload.update(overrides)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_load_ledger_missing_file_returns_empty(tmp_path):
    ledger = load_ledger(tmp_path / "state.json")
    assert ledger == Ledger()


def test_load_ledger_roundtrip(tmp_path):
    state = tmp_path / "state.json"
    ledger = Ledger(profiles={"app": {"a": "1.0"}}, managed={"a": "1.0"})
    save_ledger(state, ledger)
    assert load_ledger(state) == ledger


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[]",
        json.dumps({"version": 2}),
        json.dumps({"version": 1, "environment": {}}),
        json.dumps({"version": 1, "environment": {"prefix": "/other/env"}}),
    ],
)
def test_load_ledger_rejects_corrupt_or_foreign(tmp_path, content):
    state = tmp_path / "state.json"
    state.write_text(content, encoding="utf-8")
    with pytest.raises(ProfileError):
        load_ledger(state)


def test_load_ledger_rejects_conflicting_profile_claims(tmp_path):
    state = _write_state(
        tmp_path / "state.json",
        profiles={"one": {"a": "1.0"}, "two": {"a": "2.0"}},
        managed={"a": "1.0"},
    )
    with pytest.raises(ProfileError, match="conflicting versions"):
        load_ledger(state)


def test_versions_match_treats_unparseable_as_mismatch():
    assert profiles.versions_match("1.0", "1.0.0")
    assert not profiles.versions_match("1.0", "not-a-version")


@pytest.mark.parametrize(
    "overrides",
    [
        {"profiles": []},
        {"profiles": {"": {"a": "1.0"}}},
        {"profiles": {"app": []}},
        {"profiles": {"app": {"a": 1.0}}},
        {"profiles": {"app": {"a": "not-a-version"}}},
        {"profiles": {"app": {"a": "1.0", "A": "2.0"}}},  # canonicalize to same
        {"managed": []},
        {"managed": {"a": 1.0}},
        {"managed": {"a": "not-a-version"}},
    ],
)
def test_load_ledger_rejects_invalid_pins(tmp_path, overrides):
    payload = {
        "version": 1,
        "environment": {"prefix": profiles.current_environment_id()},
        "profiles": {"app": {"a": "1.0"}},
        "managed": {"a": "1.0"},
    }
    payload.update(overrides)
    state = tmp_path / "state.json"
    state.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ProfileError, match="corrupt"):
        load_ledger(state)


def test_load_ledger_rejects_missing_sections(tmp_path):
    state = tmp_path / "state.json"
    state.write_text(
        json.dumps(
            {
                "version": 1,
                "environment": {"prefix": profiles.current_environment_id()},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ProfileError, match="missing 'profiles'"):
        load_ledger(state)


def test_save_ledger_wraps_os_errors(tmp_path):
    with pytest.raises(ProfileError, match="Cannot write profile state file"):
        save_ledger(tmp_path / "no-such-dir" / "state.json", Ledger())


def test_save_ledger_cleans_up_temp_file_on_failure(tmp_path):
    state = tmp_path / "state.json"
    state.mkdir()  # replacing a directory with a file fails
    with pytest.raises(ProfileError, match="Cannot write profile state file"):
        save_ledger(state, Ledger())
    assert list(tmp_path.iterdir()) == [state]  # no temp files left behind


def test_remove_journal_wraps_os_errors(tmp_path):
    state = tmp_path / "state.json"
    journal_path_for(state).mkdir()  # a directory cannot be unlinked
    with pytest.raises(ProfileError, match="Cannot remove pending sync journal"):
        profiles.remove_journal(state)


def _valid_journal_payload(**overrides):
    payload = {
        "version": 1,
        "environment": {"prefix": profiles.current_environment_id()},
        "profile": "app",
        "to_install": {},
        "to_uninstall": {},
        "install_flags": [],
        "ledger_existed": True,
        "pre_profiles": {},
        "pre_managed": {},
        "final_profiles": {},
        "final_managed": {},
    }
    payload.update(overrides)
    return payload


@pytest.mark.parametrize(
    "overrides",
    [
        {"profile": ""},
        {"profile": 1},
        {"install_flags": "--no-index"},
        {"install_flags": [1]},
        {"ledger_existed": "yes"},
        {"to_install": []},
        {"to_uninstall": {"a": "not-a-version"}},
        {"pre_profiles": []},
        {"final_managed": {"a": 2}},
    ],
)
def test_load_journal_rejects_invalid_fields(tmp_path, overrides):
    state = tmp_path / "state.json"
    journal_path_for(state).write_text(
        json.dumps(_valid_journal_payload(**overrides)), encoding="utf-8"
    )
    with pytest.raises(ProfileError, match="corrupt"):
        load_journal(state)


def test_load_journal_rejects_missing_keys(tmp_path):
    state = tmp_path / "state.json"
    payload = _valid_journal_payload()
    del payload["to_install"]
    journal_path_for(state).write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ProfileError, match="missing"):
        load_journal(state)


def test_load_journal_roundtrip(tmp_path):
    state = tmp_path / "state.json"
    journal = profiles.Journal(
        profile="app",
        to_install={"a": "1.0"},
        to_uninstall={"b": "2.0"},
        install_flags=["--no-index"],
        ledger_existed=True,
        pre_profiles={"app": {"b": "2.0"}},
        pre_managed={"b": "2.0"},
        final_profiles={"app": {"a": "1.0"}},
        final_managed={"a": "1.0"},
    )
    profiles.save_journal(state, journal)
    assert load_journal(state) == journal
    profiles.remove_journal(state)
    assert load_journal(state) is None


def test_load_ledger_rejects_unclaimed_managed_package(tmp_path):
    state = _write_state(tmp_path / "state.json", managed={"a": "1.0", "b": "2.0"})
    with pytest.raises(ProfileError, match="not claimed by any profile"):
        load_ledger(state)


def test_load_ledger_rejects_managed_version_mismatch(tmp_path):
    state = _write_state(tmp_path / "state.json", managed={"a": "2.0"})
    with pytest.raises(ProfileError, match="does not match"):
        load_ledger(state)


def test_load_journal_rejects_corrupt_and_foreign(tmp_path):
    state = tmp_path / "state.json"
    journal = journal_path_for(state)
    journal.write_text("{nope", encoding="utf-8")
    with pytest.raises(ProfileError, match="corrupt"):
        load_journal(state)

    journal.write_text(
        json.dumps({"version": 1, "environment": {"prefix": "/some/other/env"}}),
        encoding="utf-8",
    )
    with pytest.raises(ProfileError, match="different environment"):
        load_journal(state)


# ---------------------------------------------------------------------------
# CLI: option contract
# ---------------------------------------------------------------------------


@pytest.fixture
def profile_args(tmp_path):
    lock = tmp_path / "app.lock"
    lock.write_text("small-fake-a==0.1\n", encoding="utf-8")
    state = tmp_path / "state.json"
    return ["--profile", "app", "--profile-state", str(state), str(lock)]


def test_profile_and_profile_state_must_be_paired(runner, tmp_path):
    lock = tmp_path / "app.lock"
    lock.write_text("small-fake-a==0.1\n", encoding="utf-8")

    out = runner.invoke(cli, ["--profile", "app", str(lock)])
    assert out.exit_code == 2
    assert "must be used together" in out.stderr

    out = runner.invoke(cli, ["--profile-state", str(tmp_path / "s.json"), str(lock)])
    assert out.exit_code == 2
    assert "must be used together" in out.stderr


def test_profile_name_must_not_be_empty(runner, tmp_path):
    lock = tmp_path / "app.lock"
    lock.write_text("small-fake-a==0.1\n", encoding="utf-8")
    out = runner.invoke(
        cli,
        ["--profile", "", "--profile-state", str(tmp_path / "s.json"), str(lock)],
    )
    assert out.exit_code == 2
    assert "must not be empty" in out.stderr


@pytest.mark.parametrize(
    "extra",
    [
        ["--ask"],
        ["--force"],
        ["--user"],
        ["--verbose"],
        ["--quiet"],
        ["--index-url", "https://example.com"],
        ["--extra-index-url", "https://example.com"],
        ["--trusted-host", "example.com"],
        ["--cert", "cert.pem"],
        ["--client-cert", "cert.pem"],
        ["--pip-args", "--no-cache-dir"],
        ["--python-executable", sys.executable],
        ["--approved-wheels", "approved.txt"],
    ],
)
def test_profile_mode_rejects_other_options(runner, profile_args, extra, tmp_path):
    # --approved-wheels requires an existing file to pass click validation.
    (tmp_path / "approved.txt").write_text("", encoding="utf-8")
    extra = [
        str(tmp_path / "approved.txt") if arg == "approved.txt" else arg
        for arg in extra
    ]
    out = runner.invoke(cli, [*profile_args, *extra])
    assert out.exit_code == 2
    assert "only allows" in out.stderr


def test_profile_mode_requires_exactly_one_lock(runner, tmp_path):
    state = tmp_path / "state.json"
    out = runner.invoke(cli, ["--profile", "app", "--profile-state", str(state)])
    assert out.exit_code == 2
    assert "exactly one LOCK" in out.stderr

    lock = tmp_path / "app.lock"
    lock.write_text("small-fake-a==0.1\n", encoding="utf-8")
    out = runner.invoke(
        cli,
        ["--profile", "app", "--profile-state", str(state), str(lock), str(lock)],
    )
    assert out.exit_code == 2
    assert "exactly one LOCK" in out.stderr


def test_profile_mode_rejects_invalid_lock_before_pip(runner, tmp_path):
    lock = tmp_path / "bad.lock"
    lock.write_text("small-fake-a>=0.1\n", encoding="utf-8")
    with mock.patch("piptools.profiles.run") as run_mock:
        out = runner.invoke(
            cli,
            [
                "--profile",
                "app",
                "--profile-state",
                str(tmp_path / "s.json"),
                str(lock),
            ],
        )
    assert out.exit_code == 2
    assert "invalid lock entry" in out.stderr
    run_mock.assert_not_called()
    assert not (tmp_path / "s.json").exists()


# ---------------------------------------------------------------------------
# CLI: full state machine with a simulated environment
# ---------------------------------------------------------------------------


class FakeEnv:
    """Simulate installed distributions and pip's effect on them."""

    def __init__(self, installed=None):
        self.installed = dict(installed or {})
        self.pip_calls = []
        self.fail_next_install = False

    def dists(self):
        return [
            Distribution(name, version, [], None)
            for name, version in self.installed.items()
        ]

    def run(self, argv, **kwargs):
        self.pip_calls.append(list(argv))
        if "uninstall" in argv:
            for name in argv[argv.index("-y") + 1 :]:
                self.installed.pop(name, None)
        elif "install" in argv:
            if self.fail_next_install:
                self.fail_next_install = False
                raise subprocess.CalledProcessError(1, argv)
            req_file = Path(argv[argv.index("-r") + 1])
            for line in req_file.read_text().splitlines():
                name, version = line.split("==")
                self.installed[name] = version
        return subprocess.CompletedProcess(argv, 0)


@pytest.fixture
def fake_env(monkeypatch):
    env = FakeEnv()
    monkeypatch.setattr(profiles, "run", env.run)
    monkeypatch.setattr(
        sync_script,
        "_get_installed_distributions",
        lambda **kwargs: env.dists(),
    )
    return env


def _invoke(runner, tmp_path, manifest, profile="app", extra=(), state_name="s.json"):
    lock = tmp_path / f"{profile}.lock"
    lock.write_text(manifest, encoding="utf-8")
    state = tmp_path / state_name
    return runner.invoke(
        cli,
        [
            "--profile",
            profile,
            "--profile-state",
            str(state),
            "--no-index",
            *extra,
            str(lock),
        ],
    )


def test_first_sync_installs_and_creates_state_file(runner, tmp_path, fake_env):
    out = _invoke(runner, tmp_path, "small-fake-a==0.1\n")
    assert out.exit_code == 0, out.stderr
    assert fake_env.installed == {"small-fake-a": "0.1"}

    ledger = load_ledger(tmp_path / "s.json")
    assert ledger.profiles == {"app": {"small-fake-a": "0.1"}}
    assert ledger.managed == {"small-fake-a": "0.1"}
    # pip install must not drag in anything beyond the plan
    install_argv = next(a for a in fake_env.pip_calls if "install" in a)
    assert "--no-deps" in install_argv
    assert "--no-index" in install_argv


def test_find_links_is_forwarded_to_pip(runner, tmp_path, fake_env):
    lock = tmp_path / "app.lock"
    lock.write_text("small-fake-a==0.1\n", encoding="utf-8")
    out = runner.invoke(
        cli,
        [
            "--profile",
            "app",
            "--profile-state",
            str(tmp_path / "s.json"),
            "--no-index",
            "--find-links",
            "./wheels",
            str(lock),
        ],
    )
    assert out.exit_code == 0, out.stderr
    install_argv = next(a for a in fake_env.pip_calls if "install" in a)
    assert install_argv[install_argv.index("--find-links") + 1] == "./wheels"


def test_resync_same_manifest_does_not_reinstall(runner, tmp_path, fake_env):
    assert _invoke(runner, tmp_path, "small-fake-a==0.1\n").exit_code == 0
    fake_env.pip_calls.clear()
    out = _invoke(runner, tmp_path, "small-fake-a==0.1\n")
    assert out.exit_code == 0
    assert "Everything up-to-date" in out.stdout
    assert fake_env.pip_calls == []


def test_shared_package_survives_other_profile_withdrawal(runner, tmp_path, fake_env):
    assert (
        _invoke(runner, tmp_path, "small-fake-a==0.1\nsmall-fake-b==0.2\n").exit_code
        == 0
    )
    assert (
        _invoke(
            runner,
            tmp_path,
            "small-fake-b==0.2\nsmall-fake-with-deps==0.1\n",
            profile="other",
        ).exit_code
        == 0
    )

    out = _invoke(runner, tmp_path, "")
    assert out.exit_code == 0
    # small-fake-a left the plan, small-fake-b is still claimed by "other"
    assert fake_env.installed == {
        "small-fake-b": "0.2",
        "small-fake-with-deps": "0.1",
    }
    ledger = load_ledger(tmp_path / "s.json")
    assert ledger.managed == {
        "small-fake-b": "0.2",
        "small-fake-with-deps": "0.1",
    }

    out = _invoke(runner, tmp_path, "", profile="other")
    assert out.exit_code == 0
    assert fake_env.installed == {}
    assert load_ledger(tmp_path / "s.json").managed == {}


def test_unmanaged_package_is_borrowed_and_never_uninstalled(
    runner, tmp_path, fake_env
):
    fake_env.installed["small-fake-a"] = "0.1"  # pre-existing, unmanaged
    out = _invoke(runner, tmp_path, "small-fake-a==0.1\n")
    assert out.exit_code == 0
    assert fake_env.pip_calls == []  # borrowed, nothing installed
    assert load_ledger(tmp_path / "s.json").managed == {}

    out = _invoke(runner, tmp_path, "")
    assert out.exit_code == 0
    assert fake_env.installed == {"small-fake-a": "0.1"}  # always kept


def test_unmanaged_version_mismatch_exits_2_before_pip(runner, tmp_path, fake_env):
    fake_env.installed["small-fake-a"] = "0.1"
    out = _invoke(runner, tmp_path, "small-fake-a==0.2\n")
    assert out.exit_code == 2
    assert "not managed by any profile" in out.stderr
    assert fake_env.pip_calls == []
    assert fake_env.installed == {"small-fake-a": "0.1"}
    assert not (tmp_path / "s.json").exists()


def test_other_profile_version_conflict_exits_2(runner, tmp_path, fake_env):
    assert _invoke(runner, tmp_path, "small-fake-a==0.1\n").exit_code == 0
    fake_env.pip_calls.clear()
    out = _invoke(runner, tmp_path, "small-fake-a==0.2\n", profile="other")
    assert out.exit_code == 2
    assert "claimed by profile 'app'" in out.stderr
    assert fake_env.pip_calls == []
    assert fake_env.installed == {"small-fake-a": "0.1"}


def test_dry_run_lists_changes_and_keeps_everything(runner, tmp_path, fake_env):
    out = _invoke(runner, tmp_path, "small-fake-a==0.1\n", extra=("--dry-run",))
    assert out.exit_code == 1
    assert "Would install:" in out.stdout
    assert "small-fake-a==0.1" in out.stdout
    assert fake_env.installed == {}
    assert fake_env.pip_calls == []
    assert not (tmp_path / "s.json").exists()
    assert not (tmp_path / "s.json.journal").exists()
    assert not (tmp_path / "s.json.lock").exists()


def test_dry_run_up_to_date_exits_0(runner, tmp_path, fake_env):
    assert _invoke(runner, tmp_path, "small-fake-a==0.1\n").exit_code == 0
    out = _invoke(runner, tmp_path, "small-fake-a==0.1\n", extra=("--dry-run",))
    assert out.exit_code == 0
    assert "Everything up-to-date" in out.stdout


def test_dry_run_lists_uninstalls(runner, tmp_path, fake_env):
    assert _invoke(runner, tmp_path, "small-fake-a==0.1\n").exit_code == 0
    out = _invoke(runner, tmp_path, "", extra=("--dry-run",))
    assert out.exit_code == 1
    assert "Would uninstall:" in out.stdout
    assert "small-fake-a" in out.stdout
    assert fake_env.installed == {"small-fake-a": "0.1"}


def test_unwritable_state_directory_exits_2(runner, tmp_path, fake_env):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    lock = tmp_path / "app.lock"
    lock.write_text("small-fake-a==0.1\n", encoding="utf-8")
    out = runner.invoke(
        cli,
        [
            "--profile",
            "app",
            "--profile-state",
            str(blocker / "state.json"),
            str(lock),
        ],
    )
    assert out.exit_code == 2
    assert "Cannot create directory" in out.stderr
    assert fake_env.pip_calls == []


def test_failed_sync_keeps_old_state_and_journal(runner, tmp_path, fake_env):
    assert _invoke(runner, tmp_path, "small-fake-a==0.1\n").exit_code == 0
    fake_env.fail_next_install = True
    out = _invoke(runner, tmp_path, "small-fake-a==0.1\nsmall-fake-b==0.2\n")
    assert out.exit_code == 1

    # The unfinished plan must not be recorded as successful
    ledger = load_ledger(tmp_path / "s.json")
    assert ledger.profiles == {"app": {"small-fake-a": "0.1"}}
    journal = load_journal(tmp_path / "s.json")
    assert journal is not None
    assert journal.to_install == {"small-fake-b": "0.2"}


def test_interrupted_sync_is_completed_by_next_run(runner, tmp_path, fake_env):
    assert _invoke(runner, tmp_path, "small-fake-a==0.1\n").exit_code == 0
    fake_env.fail_next_install = True
    assert (
        _invoke(runner, tmp_path, "small-fake-a==0.1\nsmall-fake-b==0.2\n").exit_code
        == 1
    )

    out = _invoke(runner, tmp_path, "small-fake-a==0.1\nsmall-fake-b==0.2\n")
    assert out.exit_code == 0
    assert "Completed the interrupted sync" in out.stderr
    assert fake_env.installed == {"small-fake-a": "0.1", "small-fake-b": "0.2"}
    ledger = load_ledger(tmp_path / "s.json")
    assert ledger.profiles == {"app": {"small-fake-a": "0.1", "small-fake-b": "0.2"}}
    assert load_journal(tmp_path / "s.json") is None


def test_interrupted_sync_rolls_back_when_completion_impossible(
    runner, tmp_path, fake_env, monkeypatch
):
    assert _invoke(runner, tmp_path, "small-fake-a==0.1\n").exit_code == 0

    # Fail the install of small-fake-b forever: completion cannot succeed.
    real_run = fake_env.run

    def always_fail_b(argv, **kwargs):
        if "install" in argv:
            req_file = Path(argv[argv.index("-r") + 1])
            if "small-fake-b" in req_file.read_text():
                raise subprocess.CalledProcessError(1, argv)
        return real_run(argv, **kwargs)

    monkeypatch.setattr(profiles, "run", always_fail_b)
    assert (
        _invoke(runner, tmp_path, "small-fake-a==0.1\nsmall-fake-b==0.2\n").exit_code
        == 1
    )

    out = _invoke(runner, tmp_path, "small-fake-a==0.1\n")
    assert out.exit_code == 0
    assert "Rolled back the interrupted sync" in out.stderr
    assert fake_env.installed == {"small-fake-a": "0.1"}
    assert load_ledger(tmp_path / "s.json").profiles == {"app": {"small-fake-a": "0.1"}}
    assert load_journal(tmp_path / "s.json") is None


def test_rollback_of_failed_first_sync_leaves_no_state_file(
    runner, tmp_path, fake_env, monkeypatch
):
    # The very first sync fails after journaling: rolling it back must not
    # create a state file, since no sync ever succeeded.
    def always_fail_install(argv, **kwargs):
        if "install" in argv:
            raise subprocess.CalledProcessError(1, argv)
        return fake_env.run(argv, **kwargs)

    monkeypatch.setattr(profiles, "run", always_fail_install)
    assert _invoke(runner, tmp_path, "small-fake-a==0.1\n").exit_code == 1
    assert not (tmp_path / "s.json").exists()
    assert load_journal(tmp_path / "s.json") is not None

    # The next run rolls the nothing-to-undo change back, then fails its
    # own sync the same way; still no state file is created.
    out = _invoke(runner, tmp_path, "small-fake-a==0.1\n")
    assert out.exit_code == 1
    assert "Rolled back the interrupted sync" in out.stderr
    assert not (tmp_path / "s.json").exists()


def test_unrecoverable_pending_change_blocks_new_changes(
    runner, tmp_path, fake_env, monkeypatch
):
    assert _invoke(runner, tmp_path, "small-fake-a==0.1\n").exit_code == 0

    def always_fail_install(argv, **kwargs):
        if "install" in argv:
            raise subprocess.CalledProcessError(1, argv)
        return fake_env.run(argv, **kwargs)

    monkeypatch.setattr(profiles, "run", always_fail_install)
    # The plan uninstalls small-fake-a (succeeds) and installs small-fake-b
    # (fails), leaving the environment between states.
    assert _invoke(runner, tmp_path, "small-fake-b==0.2\n").exit_code == 1
    assert fake_env.installed == {}

    # Recovery cannot complete (small-fake-b will not install) and cannot
    # roll back either (reinstalling small-fake-a fails too): non-zero,
    # journal kept, no new changes.
    out = _invoke(runner, tmp_path, "small-fake-a==0.1\n")
    assert out.exit_code == 1
    assert "Recovery of the interrupted sync failed" in out.stderr
    assert load_journal(tmp_path / "s.json") is not None
    assert fake_env.installed == {}


def test_dry_run_reports_pending_recovery_and_exits_2(runner, tmp_path, fake_env):
    assert _invoke(runner, tmp_path, "small-fake-a==0.1\n").exit_code == 0
    fake_env.fail_next_install = True
    assert (
        _invoke(runner, tmp_path, "small-fake-a==0.1\nsmall-fake-b==0.2\n").exit_code
        == 1
    )

    out = _invoke(runner, tmp_path, "small-fake-a==0.1\n", extra=("--dry-run",))
    assert out.exit_code == 2
    assert "pending recovery" in out.stderr


def test_foreign_and_corrupt_state_files_exit_2(runner, tmp_path, fake_env):
    state = tmp_path / "s.json"
    _write_state(state)
    # simulate a ledger written by another environment
    data = json.loads(state.read_text())
    data["environment"]["prefix"] = "/some/other/venv"
    state.write_text(json.dumps(data), encoding="utf-8")

    out = _invoke(runner, tmp_path, "small-fake-a==0.1\n")
    assert out.exit_code == 2
    assert "different environment" in out.stderr
    assert fake_env.pip_calls == []

    state.write_text("{broken", encoding="utf-8")
    out = _invoke(runner, tmp_path, "small-fake-a==0.1\n")
    assert out.exit_code == 2
    assert "corrupt" in out.stderr
    assert fake_env.pip_calls == []


# ---------------------------------------------------------------------------
# End-to-end: real venvs and the repository's small wheels
# ---------------------------------------------------------------------------


def _host_pythonpath():
    repo_root = Path(__file__).resolve().parent.parent
    paths = [str(repo_root)]
    with contextlib.suppress(Exception):
        paths.extend(site.getsitepackages())
    paths.append(site.getusersitepackages())
    return os.pathsep.join(dict.fromkeys(paths))


@pytest.fixture
def shared_venv(tmp_path):
    """A pip-less venv plus helpers to run pip-sync and inspect it."""
    venv_dir = tmp_path / "venv"
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", os.fspath(venv_dir)],
        check=True,
    )
    bin_dir = venv_dir / ("Scripts" if os.name == "nt" else "bin")
    python = bin_dir / "python"

    env = os.environ.copy()
    env["PYTHONPATH"] = _host_pythonpath()
    env["PIP_CONFIG_FILE"] = os.devnull
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"

    def run_piptools(*args):
        return subprocess.run(
            [os.fspath(python), "-m", "piptools", *args],
            env=env,
            capture_output=True,
            text=True,
        )

    def sync(profile, state, lock, *extra):
        return run_piptools(
            "sync",
            "--profile",
            profile,
            "--profile-state",
            os.fspath(state),
            "--no-index",
            "--find-links",
            MINIMAL_WHEELS_PATH,
            *extra,
            os.fspath(lock),
        )

    def installed():
        result = subprocess.run(
            [
                os.fspath(python),
                "-c",
                "import importlib.metadata as m, json\n"
                "print(json.dumps({d.metadata['Name']: d.version "
                "for d in m.distributions()}))",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return {
            k: v
            for k, v in json.loads(result.stdout).items()
            if k.startswith("small-fake")
        }

    def pip_install(*pins):
        subprocess.run(
            [
                os.fspath(python),
                "-m",
                "pip",
                "install",
                "--no-index",
                "--find-links",
                MINIMAL_WHEELS_PATH,
                *pins,
            ],
            env=env,
            capture_output=True,
            check=True,
        )

    environment_id = subprocess.run(
        [
            os.fspath(python),
            "-c",
            "from piptools.profiles import current_environment_id as f;" "print(f())",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    return {
        "dir": venv_dir,
        "sync": sync,
        "installed": installed,
        "pip_install": pip_install,
        "environment_id": environment_id,
        "run_piptools": run_piptools,
    }


def _write_lock(tmp_path, name, *pins):
    lock = tmp_path / name
    lock.write_text("".join(f"{pin}\n" for pin in pins), encoding="utf-8")
    return lock


def test_e2e_profiles_share_environment(shared_venv, tmp_path):
    state = tmp_path / "state.json"
    app1 = _write_lock(tmp_path, "app1.lock", "small-fake-a==0.1", "small-fake-b==0.2")
    app2 = _write_lock(
        tmp_path, "app2.lock", "small-fake-b==0.2", "small-fake-with-deps==0.1"
    )

    result = shared_venv["sync"]("app1", state, app1)
    assert result.returncode == 0, result.stderr
    result = shared_venv["sync"]("app2", state, app2)
    assert result.returncode == 0, result.stderr
    assert shared_venv["installed"]() == {
        "small-fake-a": "0.1",
        "small-fake-b": "0.2",
        "small-fake-with-deps": "0.1",
    }

    # Updating app1 must not remove packages still used by app2.
    empty = _write_lock(tmp_path, "empty.lock")
    result = shared_venv["sync"]("app1", state, empty)
    assert result.returncode == 0, result.stderr
    assert shared_venv["installed"]() == {
        "small-fake-b": "0.2",
        "small-fake-with-deps": "0.1",
    }

    result = shared_venv["sync"]("app2", state, empty)
    assert result.returncode == 0, result.stderr
    assert shared_venv["installed"]() == {}


def test_e2e_resend_same_manifest_does_not_reinstall(shared_venv, tmp_path):
    state = tmp_path / "state.json"
    lock = _write_lock(tmp_path, "app.lock", "small-fake-a==0.1")
    assert shared_venv["sync"]("app", state, lock).returncode == 0
    result = shared_venv["sync"]("app", state, lock)
    assert result.returncode == 0
    assert "Everything up-to-date" in result.stdout
    assert "Successfully installed" not in result.stdout


def test_e2e_borrowed_unmanaged_package_is_kept(shared_venv, tmp_path):
    state = tmp_path / "state.json"
    shared_venv["pip_install"]("small-fake-a==0.1")

    lock = _write_lock(tmp_path, "app.lock", "small-fake-a==0.1")
    result = shared_venv["sync"]("app", state, lock)
    assert result.returncode == 0, result.stderr
    assert "Successfully installed" not in result.stdout

    empty = _write_lock(tmp_path, "empty.lock")
    result = shared_venv["sync"]("app", state, empty)
    assert result.returncode == 0, result.stderr
    assert shared_venv["installed"]() == {"small-fake-a": "0.1"}


def test_e2e_unmanaged_version_mismatch_exits_2(shared_venv, tmp_path):
    state = tmp_path / "state.json"
    shared_venv["pip_install"]("small-fake-a==0.1")
    lock = _write_lock(tmp_path, "app.lock", "small-fake-a==0.2")
    result = shared_venv["sync"]("app", state, lock)
    assert result.returncode == 2
    assert "not managed by any profile" in result.stderr
    assert shared_venv["installed"]() == {"small-fake-a": "0.1"}
    assert not state.exists()


def test_e2e_failed_sync_then_recovery_rolls_back(shared_venv, tmp_path):
    state = tmp_path / "state.json"
    good = _write_lock(tmp_path, "good.lock", "small-fake-a==0.1")
    bad = _write_lock(tmp_path, "bad.lock", "small-fake-a==0.1", "small-fake-zz==9.9")

    assert shared_venv["sync"]("app", state, good).returncode == 0
    result = shared_venv["sync"]("app", state, bad)
    assert result.returncode == 1
    # The failed plan must not be recorded as successful.
    ledger = json.loads(state.read_text())
    assert ledger["profiles"] == {"app": {"small-fake-a": "0.1"}}
    assert journal_path_for(state).exists()

    # A dry run reports the pending recovery and exits 2.
    result = shared_venv["sync"]("app", state, good, "--dry-run")
    assert result.returncode == 2
    assert "pending recovery" in result.stderr

    # The next real run rolls the impossible change back and syncs.
    result = shared_venv["sync"]("app", state, good)
    assert result.returncode == 0, result.stderr
    assert shared_venv["installed"]() == {"small-fake-a": "0.1"}
    assert not journal_path_for(state).exists()
    ledger = json.loads(state.read_text())
    assert ledger["profiles"] == {"app": {"small-fake-a": "0.1"}}


def test_e2e_interrupted_sync_completes_when_wheels_appear(shared_venv, tmp_path):
    state = tmp_path / "state.json"
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    lock = _write_lock(tmp_path, "app.lock", "small-fake-a==0.1")

    # The wheel is missing: the sync fails after journaling its plan.
    result = shared_venv["run_piptools"](
        "sync",
        "--profile",
        "app",
        "--profile-state",
        os.fspath(state),
        "--no-index",
        "--find-links",
        os.fspath(wheels),
        os.fspath(lock),
    )
    assert result.returncode == 1
    assert not state.exists()  # created on first *successful* sync only
    assert journal_path_for(state).exists()

    # Provide the wheel: the next run completes the pending change.
    source = Path(MINIMAL_WHEELS_PATH) / "small_fake_a-0.1-py2.py3-none-any.whl"
    (wheels / source.name).write_bytes(source.read_bytes())
    result = shared_venv["run_piptools"](
        "sync",
        "--profile",
        "app",
        "--profile-state",
        os.fspath(state),
        "--no-index",
        "--find-links",
        os.fspath(wheels),
        os.fspath(lock),
    )
    assert result.returncode == 0, result.stderr
    assert "Completed the interrupted sync" in result.stderr
    assert shared_venv["installed"]() == {"small-fake-a": "0.1"}
    ledger = json.loads(state.read_text())
    assert ledger["profiles"] == {"app": {"small-fake-a": "0.1"}}
    assert not journal_path_for(state).exists()


def test_e2e_recovery_completes_pending_uninstall(shared_venv, tmp_path):
    state = tmp_path / "state.json"
    lock = _write_lock(tmp_path, "app.lock", "small-fake-a==0.1")
    assert shared_venv["sync"]("app", state, lock).returncode == 0

    # Simulate a crash right after the journal was written for an
    # uninstalling sync: the package is still installed.
    journal = {
        "version": 1,
        "environment": {"prefix": shared_venv["environment_id"]},
        "profile": "app",
        "to_install": {},
        "to_uninstall": {"small-fake-a": "0.1"},
        "install_flags": ["--no-index", "--find-links", MINIMAL_WHEELS_PATH],
        "ledger_existed": True,
        "pre_profiles": {"app": {"small-fake-a": "0.1"}},
        "pre_managed": {"small-fake-a": "0.1"},
        "final_profiles": {"app": {}},
        "final_managed": {},
    }
    journal_path_for(state).write_text(json.dumps(journal), encoding="utf-8")

    empty = _write_lock(tmp_path, "empty.lock")
    result = shared_venv["sync"]("app", state, empty)
    assert result.returncode == 0, result.stderr
    assert "Completed the interrupted sync" in result.stderr
    assert shared_venv["installed"]() == {}
    assert not journal_path_for(state).exists()


def test_e2e_ledger_from_other_environment_exits_2(shared_venv, tmp_path):
    state = tmp_path / "state.json"
    lock = _write_lock(tmp_path, "app.lock", "small-fake-a==0.1")
    assert shared_venv["sync"]("app", state, lock).returncode == 0

    ledger = json.loads(state.read_text())
    ledger["environment"]["prefix"] = "/some/other/venv"
    state.write_text(json.dumps(ledger), encoding="utf-8")

    result = shared_venv["sync"]("app", state, lock)
    assert result.returncode == 2
    assert "different environment" in result.stderr


def test_e2e_concurrent_syncs_behave_sequentially(shared_venv, tmp_path):
    state = tmp_path / "state.json"
    locks = {
        "app1": _write_lock(tmp_path, "app1.lock", "small-fake-a==0.1"),
        "app2": _write_lock(tmp_path, "app2.lock", "small-fake-b==0.2"),
        "app3": _write_lock(tmp_path, "app3.lock", "small-fake-with-deps==0.1"),
    }

    env = os.environ.copy()
    env["PYTHONPATH"] = _host_pythonpath()
    env["PIP_CONFIG_FILE"] = os.devnull
    python = shared_venv["dir"] / ("Scripts" if os.name == "nt" else "bin") / "python"
    procs = [
        subprocess.Popen(
            [
                os.fspath(python),
                "-m",
                "piptools",
                "sync",
                "--profile",
                profile,
                "--profile-state",
                os.fspath(state),
                "--no-index",
                "--find-links",
                MINIMAL_WHEELS_PATH,
                os.fspath(lock),
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        for profile, lock in locks.items()
    ]
    for proc in procs:
        proc.wait()
        assert proc.returncode == 0

    # Every profile's claims and packages landed exactly once, as if the
    # syncs had run one after another.
    ledger = json.loads(state.read_text())
    assert set(ledger["profiles"]) == {"app1", "app2", "app3"}
    assert shared_venv["installed"]() == {
        "small-fake-a": "0.1",
        "small-fake-b": "0.2",
        "small-fake-with-deps": "0.1",
    }
