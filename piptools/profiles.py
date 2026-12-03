"""
Shared-environment profile sync for ``pip-sync``.

Several applications ("profiles") can share one virtual environment while
each keeps its own lock file.  ``pip-sync --profile NAME --profile-state
FILE LOCK`` synchronizes only the packages claimed by ``NAME`` and never
removes packages that other profiles still claim:

* ``LOCK`` is a complete ``name==version`` manifest for one application.
  Blank lines and ``#`` comments are allowed; an empty manifest withdraws
  all of the profile's claims.
* ``FILE`` is a JSON ledger, created on the first successful sync, that
  records which profile claims which package version and which packages
  were installed by managed syncs.  The ledger is bound to the current
  virtual environment and is rejected anywhere else.
* A package version claimed by another profile, or a pre-existing
  unmanaged package with a non-matching version, makes the sync exit with
  code 2 before pip is called.  Unmanaged packages whose version matches
  the lock are borrowed and always kept.
* Before any package is touched, the planned change is journaled next to
  the ledger.  If a sync is interrupted, the next real run of any profile
  first completes the pending change or rolls the environment back to its
  pre-change state.

Omitting both options keeps the classic whole-environment pip-sync
behaviour.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from subprocess import run  # nosec

import click
from pip._vendor.packaging.version import InvalidVersion, Version

from ._compat import canonicalize_name
from .exceptions import PipToolsError
from .logging import log

LEDGER_FORMAT_VERSION = 1

_LOCK_ENTRY_RE = re.compile(r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)==(?P<version>\S+)$")


class ProfileError(PipToolsError):
    """Any violation of the profile-sync contract.

    The CLI layer maps this exception to exit code 2 without touching the
    environment, the state file or the journal.
    """


@dataclass
class Ledger:
    """The committed shared-environment state.

    ``profiles`` maps a profile name to its claimed ``{package: version}``
    pins; ``managed`` records the packages that managed syncs installed
    (and may therefore uninstall once the last claim is withdrawn).
    """

    profiles: dict[str, dict[str, str]] = field(default_factory=dict)
    managed: dict[str, str] = field(default_factory=dict)


@dataclass
class Journal:
    """An in-flight sync plan, recorded before any package is touched."""

    profile: str
    to_install: dict[str, str]
    to_uninstall: dict[str, str]
    install_flags: list[str]
    ledger_existed: bool
    pre_profiles: dict[str, dict[str, str]]
    pre_managed: dict[str, str]
    final_profiles: dict[str, dict[str, str]]
    final_managed: dict[str, str]


@dataclass
class Plan:
    """The package changes and resulting ledger state for one sync."""

    to_install: dict[str, str]
    to_uninstall: dict[str, str]
    final_profiles: dict[str, dict[str, str]]
    final_managed: dict[str, str]

    @property
    def has_changes(self) -> bool:
        return bool(self.to_install or self.to_uninstall)


def current_environment_id() -> str:
    """Identify the current virtual environment for ledger binding."""
    return os.path.normcase(os.path.realpath(sys.prefix))


def versions_match(version_a: str, version_b: str) -> bool:
    """Compare two version strings with the usual PEP 440 rules."""
    try:
        return Version(version_a) == Version(version_b)
    except InvalidVersion:
        return False


# ---------------------------------------------------------------------------
# Lock manifest parsing
# ---------------------------------------------------------------------------


def parse_profile_lock_text(text: str, source: str = "<lock>") -> dict[str, str]:
    """
    Parse a profile lock manifest into ``{canonical name: version}``.

    Every non-blank, non-comment line must be exactly ``name==version``.
    An empty manifest is valid and withdraws all of the profile's claims.
    """
    entries: dict[str, str] = {}
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        match = _LOCK_ENTRY_RE.fullmatch(line)
        if match is None:
            raise ProfileError(
                f"{source}:{line_number}: invalid lock entry {line!r}; "
                "expected exactly 'name==version'."
            )
        name = canonicalize_name(match.group("name"))
        version = match.group("version")
        try:
            Version(version)
        except InvalidVersion as exc:
            raise ProfileError(
                f"{source}:{line_number}: invalid version {version!r} "
                f"in lock entry {line!r}."
            ) from exc
        if name in entries:
            raise ProfileError(
                f"{source}:{line_number}: duplicate lock entry for "
                f"package {name!r}."
            )
        entries[name] = version
    return entries


def parse_profile_lock(path: str | os.PathLike[str]) -> dict[str, str]:
    """Read and parse a profile lock manifest from disk."""
    lock_path = Path(path)
    try:
        text = lock_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ProfileError(
            f"Lock file {lock_path} must be UTF-8 encoded: {exc}"
        ) from exc
    except OSError as exc:
        raise ProfileError(f"Cannot read lock file {lock_path}: {exc}") from exc
    return parse_profile_lock_text(text, source=str(lock_path))


# ---------------------------------------------------------------------------
# State file (ledger) and journal persistence
# ---------------------------------------------------------------------------


def lock_path_for(state_path: Path) -> Path:
    """Return the path of the inter-process lock guarding the ledger."""
    return Path(str(state_path) + ".lock")


def journal_path_for(state_path: Path) -> Path:
    """Return the path of the pending-change journal."""
    return Path(str(state_path) + ".journal")


def _write_json_atomically(path: Path, payload: Mapping[str, object]) -> None:
    """Write JSON to ``path`` atomically, preserving any existing file mode."""
    try:
        target_mode = path.stat().st_mode & 0o777
    except OSError:
        target_mode = 0o644

    temporary_name: str | None = None
    fd: int | None = None
    try:
        fd, temporary_name = tempfile.mkstemp(
            dir=str(path.parent),
            prefix=".piptools-profile-",
            suffix=".tmp",
        )
        os.fchmod(fd, target_mode)
        with os.fdopen(fd, "w", encoding="utf-8") as temporary:
            fd = None  # owned by the context manager now
            json.dump(payload, temporary, indent=2, sort_keys=True)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_name, path)
        temporary_name = None
    except OSError as exc:
        raise ProfileError(f"Cannot write profile state file {path}: {exc}") from exc
    finally:
        if fd is not None:
            os.close(fd)
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except OSError:
                pass


def _claims_from_json(value: object, state_path: Path) -> dict[str, dict[str, str]]:
    """Validate and normalize a ``{profile: {package: version}}`` mapping."""
    if not isinstance(value, dict):
        raise ProfileError(
            f"Profile state file {state_path} is corrupt: expected a mapping "
            "of profile claims."
        )
    result: dict[str, dict[str, str]] = {}
    for profile, claims in value.items():
        if not isinstance(profile, str) or not profile.strip():
            raise ProfileError(
                f"Profile state file {state_path} is corrupt: invalid "
                f"profile name {profile!r}."
            )
        result[profile] = _pins_from_json(claims, state_path)
    return result


def _pins_from_json(value: object, state_path: Path) -> dict[str, str]:
    """Validate and normalize a ``{package: version}`` mapping."""
    if not isinstance(value, dict):
        raise ProfileError(
            f"Profile state file {state_path} is corrupt: expected a mapping "
            "of package pins."
        )
    result: dict[str, str] = {}
    for name, version in value.items():
        if not isinstance(name, str) or not isinstance(version, str):
            raise ProfileError(
                f"Profile state file {state_path} is corrupt: invalid " f"pin {name!r}."
            )
        canonical = canonicalize_name(name)
        try:
            Version(version)
        except InvalidVersion as exc:
            raise ProfileError(
                f"Profile state file {state_path} is corrupt: invalid "
                f"version {version!r} for package {name!r}."
            ) from exc
        if canonical in result:
            raise ProfileError(
                f"Profile state file {state_path} is corrupt: package "
                f"{canonical!r} is recorded more than once."
            )
        result[canonical] = version
    return result


def _check_ledger_consistency(ledger: Ledger, state_path: Path) -> None:
    """Enforce the invariants every committed ledger must satisfy."""
    owners: dict[str, tuple[str, str]] = {}
    for profile, claims in ledger.profiles.items():
        for name, version in claims.items():
            owner = owners.get(name)
            if owner is not None and not versions_match(owner[1], version):
                raise ProfileError(
                    f"Profile state file {state_path} is corrupt: package "
                    f"{name!r} is claimed at conflicting versions "
                    f"({owner[1]!r} by profile {owner[0]!r}, {version!r} "
                    f"by profile {profile!r})."
                )
            owners.setdefault(name, (profile, version))
    for name, managed_version in ledger.managed.items():
        owner = owners.get(name)
        if owner is None:
            raise ProfileError(
                f"Profile state file {state_path} is corrupt: package "
                f"{name!r} is recorded as managed but is not claimed by "
                "any profile."
            )
        if not versions_match(owner[1], managed_version):
            raise ProfileError(
                f"Profile state file {state_path} is corrupt: managed "
                f"version {managed_version!r} of package {name!r} does not "
                f"match the claimed version {owner[1]!r}."
            )


def _read_json_file(path: Path, what: str) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProfileError(f"{what} {path} is corrupt: {exc}") from exc


def _check_environment_marker(data: object, path: Path, what: str) -> None:
    if not isinstance(data, dict) or data.get("version") != LEDGER_FORMAT_VERSION:
        raise ProfileError(
            f"{what} {path} is corrupt or has an unsupported format version."
        )
    environment = data.get("environment")
    if not isinstance(environment, dict) or not isinstance(
        environment.get("prefix"), str
    ):
        raise ProfileError(f"{what} {path} is corrupt: missing environment marker.")
    current = current_environment_id()
    if environment["prefix"] != current:
        raise ProfileError(
            f"{what} {path} belongs to a different environment "
            f"({environment['prefix']}); it is only valid for the current "
            f"virtual environment ({current})."
        )


def load_ledger(state_path: Path) -> Ledger:
    """
    Load and validate the ledger, returning an empty one if it does not exist.

    A corrupt ledger or one belonging to a different environment is a
    :class:`ProfileError`.
    """
    if not state_path.exists():
        return Ledger()
    data = _read_json_file(state_path, "Profile state file")
    _check_environment_marker(data, state_path, "Profile state file")
    assert isinstance(data, dict)  # for type checkers
    if "profiles" not in data or "managed" not in data:
        raise ProfileError(
            f"Profile state file {state_path} is corrupt: missing 'profiles' "
            "or 'managed'."
        )
    ledger = Ledger(
        profiles=_claims_from_json(data["profiles"], state_path),
        managed=_pins_from_json(data["managed"], state_path),
    )
    _check_ledger_consistency(ledger, state_path)
    return ledger


def save_ledger(state_path: Path, ledger: Ledger) -> None:
    """Atomically write the ledger, stamped with the current environment."""
    payload = {
        "version": LEDGER_FORMAT_VERSION,
        "environment": {"prefix": current_environment_id()},
        "profiles": ledger.profiles,
        "managed": ledger.managed,
    }
    _write_json_atomically(state_path, payload)


def load_journal(state_path: Path) -> Journal | None:
    """
    Load the pending-change journal, or return ``None`` if there is none.

    A corrupt journal or one belonging to a different environment is a
    :class:`ProfileError`: without a trustworthy journal no recovery is
    possible, so nothing may be changed at all.
    """
    journal_path = journal_path_for(state_path)
    if not journal_path.exists():
        return None
    data = _read_json_file(journal_path, "Pending sync journal")
    _check_environment_marker(data, journal_path, "Pending sync journal")
    assert isinstance(data, dict)  # for type checkers

    profile = data.get("profile")
    install_flags = data.get("install_flags")
    ledger_existed = data.get("ledger_existed")
    if (
        not isinstance(profile, str)
        or not profile.strip()
        or not isinstance(install_flags, list)
        or not all(isinstance(flag, str) for flag in install_flags)
        or not isinstance(ledger_existed, bool)
    ):
        raise ProfileError(
            f"Pending sync journal {journal_path} is corrupt: invalid "
            "profile, install flags or ledger marker."
        )
    try:
        return Journal(
            profile=profile,
            to_install=_pins_from_json(data["to_install"], state_path),
            to_uninstall=_pins_from_json(data["to_uninstall"], state_path),
            install_flags=list(install_flags),
            ledger_existed=ledger_existed,
            pre_profiles=_claims_from_json(data["pre_profiles"], state_path),
            pre_managed=_pins_from_json(data["pre_managed"], state_path),
            final_profiles=_claims_from_json(data["final_profiles"], state_path),
            final_managed=_pins_from_json(data["final_managed"], state_path),
        )
    except KeyError as exc:
        raise ProfileError(
            f"Pending sync journal {journal_path} is corrupt: missing " f"key {exc}."
        ) from exc


def save_journal(state_path: Path, journal: Journal) -> None:
    """Atomically record the in-flight plan next to the ledger."""
    payload = {
        "version": LEDGER_FORMAT_VERSION,
        "environment": {"prefix": current_environment_id()},
        "profile": journal.profile,
        "to_install": journal.to_install,
        "to_uninstall": journal.to_uninstall,
        "install_flags": journal.install_flags,
        "ledger_existed": journal.ledger_existed,
        "pre_profiles": journal.pre_profiles,
        "pre_managed": journal.pre_managed,
        "final_profiles": journal.final_profiles,
        "final_managed": journal.final_managed,
    }
    _write_json_atomically(journal_path_for(state_path), payload)


def remove_journal(state_path: Path) -> None:
    """Drop the journal once its plan has fully landed in the ledger."""
    try:
        journal_path_for(state_path).unlink(missing_ok=True)
    except OSError as exc:
        raise ProfileError(
            f"Cannot remove pending sync journal "
            f"{journal_path_for(state_path)}: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Inter-process locking
# ---------------------------------------------------------------------------

if sys.platform == "win32":  # pragma: no cover - Windows only

    import msvcrt

    def _lock_fd(fd: int) -> None:
        if os.fstat(fd).st_size == 0:
            os.write(fd, b"\0")
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_LOCK, 1)

    def _unlock_fd(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

else:

    import fcntl

    def _lock_fd(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX)

    def _unlock_fd(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


@contextlib.contextmanager
def ledger_lock(state_path: Path, *, create: bool) -> Iterator[None]:
    """
    Serialize ledger access across processes.

    Real runs always take the lock (creating the lock file if needed) so
    concurrent syncs of the same ledger behave as if they ran one after
    the other.  Read-only callers pass ``create=False`` and simply skip
    locking when no lock file exists yet, leaving the filesystem untouched.
    """
    lock_path = lock_path_for(state_path)
    if not create and not lock_path.exists():
        yield
        return
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        _lock_fd(fd)
        try:
            yield
        finally:
            _unlock_fd(fd)
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


def compute_plan(
    *,
    profile: str,
    manifest: Mapping[str, str],
    ledger: Ledger,
    installed: Mapping[str, str],
) -> Plan:
    """
    Compute the package changes for syncing ``profile`` to ``manifest``.

    Only the profile's own claims are replaced; every other profile's
    claims are left untouched.  A version still claimed by another
    profile, or a pre-existing unmanaged package with a non-matching
    version, is a conflict and raises :class:`ProfileError` before
    anything is changed.
    """
    others_claims: dict[str, tuple[str, str]] = {}
    for other_profile, claims in ledger.profiles.items():
        if other_profile == profile:
            continue
        for name, version in claims.items():
            others_claims[name] = (other_profile, version)

    for name, version in manifest.items():
        other = others_claims.get(name)
        if other is not None and not versions_match(other[1], version):
            raise ProfileError(
                f"Package {name!r} is claimed by profile {other[0]!r} at "
                f"version {other[1]!r}, which conflicts with the lock "
                f"version {version!r}."
            )
        if (
            name not in ledger.managed
            and name in installed
            and not versions_match(installed[name], version)
        ):
            raise ProfileError(
                f"Package {name!r} is installed at version "
                f"{installed[name]!r} but is not managed by any profile; "
                f"the lock requests {version!r}. Refusing to modify "
                "unmanaged packages."
            )

    to_install = {
        name: version
        for name, version in manifest.items()
        if not (name in installed and versions_match(installed[name], version))
    }

    final_profiles = {**ledger.profiles, profile: dict(manifest)}
    remaining_claims = {
        name: version
        for claims in final_profiles.values()
        for name, version in claims.items()
    }

    # Withdrawing the last claim on a package only uninstalls it when a
    # managed sync installed it; borrowed unmanaged packages are kept.
    to_uninstall = {
        name: installed[name]
        for name in ledger.managed
        if name not in remaining_claims and name in installed
    }

    final_managed = {
        name: remaining_claims[name]
        for name in remaining_claims
        if name in ledger.managed or name in to_install
    }

    return Plan(
        to_install=to_install,
        to_uninstall=to_uninstall,
        final_profiles=final_profiles,
        final_managed=final_managed,
    )


# ---------------------------------------------------------------------------
# pip invocation
# ---------------------------------------------------------------------------


def _pip_uninstall(names: list[str]) -> None:
    if not names:
        return
    run(  # nosec
        [sys.executable, "-m", "pip", "uninstall", "-y", *sorted(names)],
        check=True,
    )


def _pip_install(pins: Mapping[str, str], install_flags: list[str]) -> None:
    if not pins:
        return
    req_lines = [f"{name}=={version}" for name, version in sorted(pins.items())]
    tmp_req_file = tempfile.NamedTemporaryFile(mode="wt", delete=False)
    try:
        tmp_req_file.write("\n".join(req_lines))
        tmp_req_file.close()
        run(  # nosec
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "-r",
                tmp_req_file.name,
                *install_flags,
            ],
            check=True,
        )
    finally:
        os.unlink(tmp_req_file.name)


# ---------------------------------------------------------------------------
# Recovery of interrupted syncs
# ---------------------------------------------------------------------------


def _recover_interrupted_sync(
    journal: Journal,
    state_path: Path,
    get_installed: Callable[[], dict[str, str]],
) -> bool:
    """
    Finish or roll back the interrupted sync recorded in ``journal``.

    Returns ``True`` when the environment is consistent again (the pending
    change either completed or was rolled back) and the caller may proceed
    with a new sync.  Returns ``False`` when recovery itself failed; in
    that case the journal is kept and nothing else may change.
    """
    log.warning(
        f"A previous pip-sync run for profile {journal.profile!r} was "
        "interrupted; attempting to complete its pending changes."
    )
    installed = get_installed()
    remaining_install = {
        name: version
        for name, version in journal.to_install.items()
        if not (name in installed and versions_match(installed[name], version))
    }
    remaining_uninstall = [name for name in journal.to_uninstall if name in installed]
    try:
        _pip_uninstall(remaining_uninstall)
        _pip_install(remaining_install, journal.install_flags)
    except subprocess.CalledProcessError:
        log.warning(
            "Could not complete the pending changes; attempting to "
            "restore the environment to its previous state."
        )
        installed = get_installed()
        rollback_uninstall = [
            name
            for name, version in journal.to_install.items()
            if name in installed and versions_match(installed[name], version)
        ]
        rollback_install = {
            name: version
            for name, version in journal.to_uninstall.items()
            if name not in installed
        }
        try:
            _pip_uninstall(rollback_uninstall)
            _pip_install(rollback_install, journal.install_flags)
        except subprocess.CalledProcessError as exc:
            log.error(
                f"Recovery of the interrupted sync failed: {exc}. The "
                "environment may be inconsistent; the pending change is "
                "kept in the journal for the next run. No new changes "
                "will be made."
            )
            return False
        if journal.ledger_existed:
            save_ledger(
                state_path,
                Ledger(profiles=journal.pre_profiles, managed=journal.pre_managed),
            )
        remove_journal(state_path)
        log.warning(
            f"Rolled back the interrupted sync of profile " f"{journal.profile!r}."
        )
        return True

    save_ledger(
        state_path,
        Ledger(profiles=journal.final_profiles, managed=journal.final_managed),
    )
    remove_journal(state_path)
    log.warning(f"Completed the interrupted sync of profile {journal.profile!r}.")
    return True


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def sync_profile(
    *,
    profile: str,
    state_path: str | os.PathLike[str],
    manifest: Mapping[str, str],
    get_installed: Callable[[], dict[str, str]],
    install_flags: list[str],
    dry_run: bool,
) -> int:
    """
    Synchronize the current environment with ``manifest`` for ``profile``.

    Returns the process exit code: 0 on success, 1 when a dry run found
    pending changes or pip failed, 2 when a recovery is pending during a
    dry run.  Contract violations raise :class:`ProfileError` (exit 2)
    before pip is called.
    """
    state = Path(state_path)

    if dry_run:
        # A dry run changes nothing: no journal, no ledger, no lock file.
        with ledger_lock(state, create=False):
            journal = load_journal(state)
            if journal is not None:
                log.error(
                    f"A previous pip-sync run for profile "
                    f"{journal.profile!r} was interrupted and its changes "
                    "are pending recovery. Re-run without --dry-run to "
                    "recover."
                )
                return 2
            ledger = load_ledger(state)
            plan = compute_plan(
                profile=profile,
                manifest=manifest,
                ledger=ledger,
                installed=get_installed(),
            )
            if not plan.has_changes:
                log.info("Everything up-to-date", err=False)
                return 0
            if plan.to_uninstall:
                click.echo("Would uninstall:")
                for name in sorted(plan.to_uninstall):
                    click.echo(f"  {name}")
            if plan.to_install:
                click.echo("Would install:")
                for name, version in sorted(plan.to_install.items()):
                    click.echo(f"  {name}=={version}")
            return 1

    try:
        state.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ProfileError(
            f"Cannot create directory for profile state file {state}: {exc}"
        ) from exc

    with ledger_lock(state, create=True):
        journal = load_journal(state)
        if journal is not None and not _recover_interrupted_sync(
            journal, state, get_installed
        ):
            return 1

        ledger = load_ledger(state)
        plan = compute_plan(
            profile=profile,
            manifest=manifest,
            ledger=ledger,
            installed=get_installed(),
        )

        if not plan.has_changes:
            # Never reinstall an unchanged environment; only record the
            # claims if they actually moved.
            if (
                plan.final_profiles != ledger.profiles
                or plan.final_managed != ledger.managed
                or not state.exists()
            ):
                save_ledger(
                    state,
                    Ledger(
                        profiles=plan.final_profiles,
                        managed=plan.final_managed,
                    ),
                )
            log.info("Everything up-to-date", err=False)
            return 0

        # Record the plan before touching any package, so an interrupted
        # run can be completed or rolled back by the next run.
        save_journal(
            state,
            Journal(
                profile=profile,
                to_install=plan.to_install,
                to_uninstall=plan.to_uninstall,
                install_flags=list(install_flags),
                ledger_existed=state.exists(),
                pre_profiles=ledger.profiles,
                pre_managed=ledger.managed,
                final_profiles=plan.final_profiles,
                final_managed=plan.final_managed,
            ),
        )
        try:
            _pip_uninstall(sorted(plan.to_uninstall))
            _pip_install(plan.to_install, install_flags)
        except subprocess.CalledProcessError as exc:
            log.error(
                f"pip-sync for profile {profile!r} failed: {exc}. The "
                "pending change is recorded next to the profile state "
                "file and will be recovered on the next run."
            )
            return 1

        save_ledger(
            state,
            Ledger(profiles=plan.final_profiles, managed=plan.final_managed),
        )
        remove_journal(state)
    return 0
