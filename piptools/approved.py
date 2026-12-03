"""
Hash-approved wheels mode for ``pip-compile`` and ``pip-sync``.

When ``--approved-wheels FILE`` is passed, pip-tools switches to a strictly
closed-world workflow:

* ``FILE`` is a UTF-8 manifest of SHA-256 hexdigests (one per non-blank
  line, each exactly 64 lowercase hex characters).
* The only artifact source is the local ``--find-links`` directory (or
  directories).  Only wheel files whose actual bytes hash to an approved
  digest and whose tags are compatible with the running interpreter are
  considered.
* Direct and transitive dependencies are solved from the selected wheels'
  own ``METADATA`` (``Requires-Dist``), evaluating markers against the
  current interpreter.
* Every lock entry pins exactly one selected wheel and carries exactly one
  ``--hash=sha256:<digest>`` option.

The module is intentionally independent of pip's network/finder machinery:
the catalog is built from the exact bytes on disk, which makes selection
deterministic and lets ``pip-sync`` re-verify the same bytes before handing
them to pip.
"""

from __future__ import annotations

import email
import hashlib
import os
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

from pip._internal.models.wheel import Wheel
from pip._vendor.packaging.markers import Marker, default_environment
from pip._vendor.packaging.requirements import InvalidRequirement, Requirement
from pip._vendor.packaging.specifiers import SpecifierSet
from pip._vendor.packaging.tags import Tag, sys_tags
from pip._vendor.packaging.utils import canonicalize_name
from pip._vendor.packaging.version import InvalidVersion, Version

from .exceptions import PipToolsError

APPROVED_HASH_ALGORITHM = "sha256"
APPROVED_HASH_HEX_LENGTH = 64
_APPROVED_HASH_RE = re.compile(r"[0-9a-f]{64}\Z")
_LOCK_ENTRY_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)"
    r"==(?P<version>[0-9A-Za-z.!_+-]+)"
    r"(?:[ \t]+--hash[= ](?P<algorithm>sha256):"
    r"(?P<digest>[0-9a-f]{64}))?$"
)
_WHEEL_METADATA_RE = re.compile(r"[^/]+\.dist-info/METADATA\Z")
_CHUNK_SIZE = 64 * 1024


class ApprovedModeError(PipToolsError):
    """Any violation of the approved-wheels contract.

    The CLI layers map this exception to exit code 2 without touching the
    previous lock file or the installed environment.
    """


@dataclass(frozen=True)
class ApprovedWheel:
    """A single wheel artifact that is present, compatible and approved."""

    path: Path
    filename: str
    digest: str
    name: str
    version: str
    tags: frozenset[Tag]
    requires: tuple[Requirement, ...]

    @property
    def version_obj(self) -> Version:
        return Version(self.version)


@dataclass(frozen=True)
class ApprovedRootRequirement:
    """A validated, marker-effective requirement from the input file."""

    name: str
    specifier: SpecifierSet
    source_line: str


@dataclass(frozen=True)
class LockEntry:
    """One strict lock entry: canonical name, exact version, one digest."""

    name: str
    version: str
    digest: str
    source_line: str


@dataclass(frozen=True)
class WheelCatalog:
    """The deterministic set of approved wheels discovered on disk."""

    wheels: tuple[ApprovedWheel, ...]
    by_name: dict[str, list[ApprovedWheel]]
    by_identity: dict[tuple[str, str, str], ApprovedWheel]


def current_marker_environment() -> dict[str, Any]:
    """Return the packaging marker environment for the running interpreter.

    ``extra`` is set to the empty string because approved mode never requests
    extras, so ``extra == ...`` markers evaluate to false.
    """
    env: dict[str, Any] = dict(default_environment())
    env["extra"] = ""
    return env


def marker_is_effective(marker: Marker | None) -> bool:
    """Evaluate a PEP 508 marker against the current interpreter."""
    if marker is None:
        return True
    try:
        return bool(marker.evaluate(current_marker_environment()))
    except Exception as exc:  # pragma: no cover - defensive across packaging versions
        raise ApprovedModeError(f"Cannot evaluate marker {marker!r}: {exc}") from exc


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of the file's actual bytes."""
    digest = hashlib.new(APPROVED_HASH_ALGORITHM)
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ApprovedModeError(f"Cannot read wheel {path}: {exc}") from exc
    return digest.hexdigest()


def load_approved_digests(path: str | os.PathLike[str]) -> frozenset[str]:
    """
    Load and validate the approved-wheels manifest.

    Blank (including whitespace-only) lines are ignored.  Every other line
    must consist of exactly 64 lowercase hexadecimal characters.
    """
    manifest_path = Path(path)
    try:
        text = manifest_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ApprovedModeError(
            f"Approved wheels file {manifest_path} must be UTF-8 encoded: {exc}"
        ) from exc
    except OSError as exc:
        raise ApprovedModeError(
            f"Cannot read approved wheels file {manifest_path}: {exc}"
        ) from exc

    digests: set[str] = set()
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        if not raw_line.strip():
            continue
        if not _APPROVED_HASH_RE.fullmatch(raw_line):
            shown = raw_line[:80] + ("..." if len(raw_line) > 80 else "")
            raise ApprovedModeError(
                f"Invalid SHA-256 digest on line {line_number} of approved "
                f"wheels file {manifest_path}: {shown!r}. "
                "Each non-blank line must contain exactly 64 lowercase "
                "hexadecimal characters."
            )
        digests.add(raw_line)
    return frozenset(digests)


def validate_find_links(directories: Sequence[str]) -> list[Path]:
    """Validate the ``--find-links`` values used by approved mode."""
    if not directories:
        raise ApprovedModeError(
            "--approved-wheels requires exactly one local --find-links DIR "
            "containing the approved wheel files."
        )
    result: list[Path] = []
    for raw in directories:
        path = Path(raw)
        if not path.is_dir():
            raise ApprovedModeError(
                f"--find-links directory {raw!r} does not exist or is not a "
                "local directory; in --approved-wheels mode DIR is the only "
                "artifact source and must be a directory of wheels."
            )
        result.append(path)
    return result


def _read_wheel_metadata(path: Path) -> tuple[str, str, tuple[Requirement, ...]]:
    """Read name, version and Requires-Dist from a wheel's METADATA."""
    try:
        with zipfile.ZipFile(path) as wheel_zip:
            metadata_names = [
                name for name in wheel_zip.namelist() if _WHEEL_METADATA_RE.match(name)
            ]
            if not metadata_names:
                raise ApprovedModeError(
                    f"Wheel {path} does not contain a .dist-info/METADATA file."
                )
            metadata_bytes = wheel_zip.read(metadata_names[0])
    except zipfile.BadZipFile as exc:
        raise ApprovedModeError(
            f"{path} is not a valid wheel zip archive: {exc}"
        ) from exc
    except OSError as exc:
        raise ApprovedModeError(f"Cannot read wheel {path}: {exc}") from exc

    message = email.message_from_bytes(metadata_bytes)
    metadata_name = message.get("Name")
    metadata_version = message.get("Version")
    if not metadata_name or not metadata_version:
        raise ApprovedModeError(
            f"Wheel {path} metadata is missing Name or Version headers."
        )

    requires: list[Requirement] = []
    for raw_requirement in message.get_all("Requires-Dist") or ():
        try:
            requires.append(Requirement(raw_requirement))
        except InvalidRequirement as exc:
            raise ApprovedModeError(
                f"Wheel {path} declares an unparseable dependency "
                f"{raw_requirement!r}: {exc}"
            ) from exc
    return metadata_name, metadata_version, tuple(requires)


def scan_approved_wheels(
    directories: Sequence[Path | str],
    approved_digests: frozenset[str] | set[str],
    *,
    supported_tags: Sequence[Tag] | None = None,
) -> WheelCatalog:
    """
    Scan ``directories`` for compatible wheels whose byte digest is approved.

    The returned catalog is deterministically ordered: for each canonical
    package name, newer versions come first and equal-version variants are
    ordered by (filename, digest) ascending so backtracking has a stable
    "first artifact" order.
    """
    tags = list(supported_tags) if supported_tags is not None else list(sys_tags())
    approved = frozenset(approved_digests)

    wheels: list[ApprovedWheel] = []
    for directory in directories:
        directory_path = Path(directory)
        try:
            filenames = sorted(os.listdir(directory_path))
        except OSError as exc:
            raise ApprovedModeError(
                f"Cannot list --find-links directory {directory_path}: {exc}"
            ) from exc

        for filename in filenames:
            if not filename.endswith(".whl"):
                continue
            wheel_path = directory_path / filename
            if not wheel_path.is_file():
                continue
            try:
                wheel_info = Wheel(filename)
            except Exception:
                # Not a valid PEP 427 wheel filename; ignore non-wheels.
                continue
            if not wheel_info.supported(tags):
                continue

            digest = sha256_file(wheel_path)
            if digest not in approved:
                continue

            metadata_name, metadata_version, requires = _read_wheel_metadata(wheel_path)
            canonical = canonicalize_name(metadata_name)
            try:
                Version(metadata_version)
            except InvalidVersion as exc:
                raise ApprovedModeError(
                    f"Wheel {filename} has an invalid metadata version "
                    f"{metadata_version!r}: {exc}"
                ) from exc

            wheels.append(
                ApprovedWheel(
                    path=wheel_path,
                    filename=filename,
                    digest=digest,
                    name=canonical,
                    version=metadata_version,
                    tags=frozenset(wheel_info.file_tags),
                    requires=requires,
                )
            )

    by_name: dict[str, list[ApprovedWheel]] = {}
    by_identity: dict[tuple[str, str, str], ApprovedWheel] = {}
    for wheel in wheels:
        by_name.setdefault(wheel.name, []).append(wheel)
        identity = (wheel.name, wheel.version, wheel.digest)
        # Identical bytes may be present under more than one filename; the
        # first deterministic occurrence is the canonical one.
        by_identity.setdefault(identity, wheel)

    for group in by_name.values():
        # Stable sorts: tie-break ascending first, then versions descending.
        group.sort(key=lambda wheel: (wheel.filename, wheel.digest))
        group.sort(key=lambda wheel: wheel.version_obj, reverse=True)

    return WheelCatalog(wheels=tuple(wheels), by_name=by_name, by_identity=by_identity)


def _logical_lines(text: str) -> Iterator[str]:
    """Yield logical requirement/lock lines, joining backslash continuations."""
    buffered = ""
    for physical in text.splitlines():
        if buffered:
            buffered += " " + physical.strip()
        else:
            buffered = physical
        if buffered.rstrip().endswith("\\"):
            buffered = buffered.rstrip()[:-1]
            continue
        yield buffered.strip()
        buffered = ""
    if buffered.strip():
        yield buffered.strip()


def _strip_comment(line: str) -> str:
    if "#" in line:
        return line.split("#", 1)[0].strip()
    return line.strip()


def parse_approved_requirements_text(
    text: str, source: str = "<requirements>"
) -> list[ApprovedRootRequirement]:
    """
    Parse a requirements.in-style file under approved-mode restrictions.

    Only plain package names with version specifiers (and marker expressions
    effective on the current interpreter) are accepted.  Extras, direct URL
    references, editable requirements and option lines are rejected.
    """
    roots: list[ApprovedRootRequirement] = []
    for line_number, logical in enumerate(_logical_lines(text), start=1):
        line = _strip_comment(logical)
        if not line:
            continue
        if line.startswith("-"):
            raise ApprovedModeError(
                f"{source}:{line_number}: requirement file options (such as "
                f"{line!r}) are not supported with --approved-wheels; only "
                "plain package names and version constraints are allowed."
            )
        try:
            requirement = Requirement(line)
        except InvalidRequirement as exc:
            raise ApprovedModeError(
                f"{source}:{line_number}: invalid requirement {line!r}: {exc}"
            ) from exc

        if requirement.url is not None:
            raise ApprovedModeError(
                f"{source}:{line_number}: direct URL requirements are not "
                f"supported with --approved-wheels: {line!r}"
            )
        if requirement.extras:
            raise ApprovedModeError(
                f"{source}:{line_number}: extras are not supported with "
                f"--approved-wheels: {line!r}"
            )

        if requirement.marker is not None and not marker_is_effective(
            requirement.marker
        ):
            continue

        roots.append(
            ApprovedRootRequirement(
                name=canonicalize_name(requirement.name),
                specifier=requirement.specifier,
                source_line=line,
            )
        )
    return roots


def parse_approved_requirements_file(
    path: str | os.PathLike[str],
) -> list[ApprovedRootRequirement]:
    requirements_path = Path(path)
    try:
        text = requirements_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ApprovedModeError(
            f"Requirements file {requirements_path} must be UTF-8 encoded: {exc}"
        ) from exc
    except OSError as exc:
        raise ApprovedModeError(
            f"Cannot read requirements file {requirements_path}: {exc}"
        ) from exc
    return parse_approved_requirements_text(text, source=str(requirements_path))


def parse_approved_lock(path: str | os.PathLike[str]) -> list[LockEntry]:
    """
    Strictly parse an approved-mode lock file.

    Accepted entries are exactly ``name==version`` followed by exactly one
    ``--hash=sha256:<64 lowercase hex>`` (optionally split across a
    backslash continuation).  Comments and blank lines are allowed.  Any
    other pin shape, extra hash/algorithm, option or duplicate package is a
    format error.
    """
    lock_path = Path(path)
    try:
        text = lock_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ApprovedModeError(
            f"Lock file {lock_path} must be UTF-8 encoded: {exc}"
        ) from exc
    except OSError as exc:
        raise ApprovedModeError(f"Cannot read lock file {lock_path}: {exc}") from exc

    entries: list[LockEntry] = []
    seen_names: set[str] = set()
    for line_number, logical in enumerate(_logical_lines(text), start=1):
        line = _strip_comment(logical)
        if not line:
            continue
        match = _LOCK_ENTRY_RE.fullmatch(line)
        if match is None:
            raise ApprovedModeError(
                f"Lock file {lock_path}:{line_number} has an unsupported entry "
                f"{line!r}. Approved locks must contain one exact pin per "
                "package with exactly one '--hash=sha256:<64 lowercase hex>'."
            )
        digest = match.group("digest")
        if digest is None or match.group("algorithm") != APPROVED_HASH_ALGORITHM:
            raise ApprovedModeError(
                f"Lock file {lock_path}:{line_number}: every package must have "
                f"exactly one --hash={APPROVED_HASH_ALGORITHM}:<digest> option."
            )
        name = canonicalize_name(match.group("name"))
        if name in seen_names:
            raise ApprovedModeError(
                f"Lock file {lock_path}:{line_number}: duplicate package {name!r}."
            )
        seen_names.add(name)
        entries.append(
            LockEntry(
                name=name,
                version=match.group("version"),
                digest=digest,
                source_line=line,
            )
        )
    if not entries:
        raise ApprovedModeError(f"Lock file {lock_path} contains no package entries.")
    return entries


def _matching_candidates(
    wheels: Sequence[ApprovedWheel], specifier: SpecifierSet, allow_prereleases: bool
) -> list[ApprovedWheel]:
    """Return preference-ordered wheels satisfying the specifier."""
    versions = [wheel.version_obj for wheel in wheels]
    if allow_prereleases:
        matched_versions = set(specifier.filter(versions, prereleases=True))
    else:
        # prereleases=None applies PEP 440: prereleases are only used when no
        # final release matches (mirrors pip's default resolver).
        matched_versions = set(specifier.filter(versions, prereleases=None))
    return [wheel for wheel in wheels if wheel.version_obj in matched_versions]


def _search(
    constraints: dict[str, SpecifierSet],
    chosen: dict[str, ApprovedWheel],
    catalog_by_name: dict[str, list[ApprovedWheel]],
    allow_prereleases: bool,
) -> dict[str, ApprovedWheel] | None:
    """Depth-first backtracking search over deterministic artifact choices."""
    pending = sorted(name for name in constraints if name not in chosen)
    if not pending:
        return dict(chosen)

    name = pending[0]
    specifier = constraints[name]
    candidates = _matching_candidates(
        catalog_by_name.get(name, []), specifier, allow_prereleases
    )

    for wheel in candidates:
        next_chosen = dict(chosen)
        next_chosen[name] = wheel
        next_constraints = dict(constraints)
        branch_ok = True

        for dependency in wheel.requires:
            if dependency.marker is not None and not marker_is_effective(
                dependency.marker
            ):
                continue
            dependency_name = canonicalize_name(dependency.name)
            merged = (
                next_constraints.get(dependency_name, SpecifierSet())
                & dependency.specifier
            )
            next_constraints[dependency_name] = merged

            if dependency_name in next_chosen:
                pinned = next_chosen[dependency_name]
                if not merged.contains(pinned.version_obj):
                    branch_ok = False
                    break

        if not branch_ok:
            continue

        solution = _search(
            next_constraints, next_chosen, catalog_by_name, allow_prereleases
        )
        if solution is not None:
            return solution

    return None


def solve_approved(
    roots: Sequence[ApprovedRootRequirement],
    catalog: WheelCatalog,
    *,
    allow_prereleases: bool = False,
) -> dict[str, ApprovedWheel]:
    """
    Solve the full dependency closure from approved wheel metadata.

    Returns a mapping of canonical package name to the selected wheel.  The
    search is deterministic: packages are visited by canonical name and
    artifacts are tried in catalog preference order, including every
    same-name/same-version byte variant when an earlier variant's dependency
    graph is unsatisfiable.
    """
    constraints: dict[str, SpecifierSet] = {}
    for root in roots:
        constraints[root.name] = constraints.get(root.name, SpecifierSet()) & (
            root.specifier
        )

    solution = _search(constraints, {}, catalog.by_name, allow_prereleases)
    if solution is None:
        requested = ", ".join(root.name for root in roots) or "<none>"
        raise ApprovedModeError(
            "No resolvable set of approved wheels exists for the requested "
            f"requirements ({requested}) and their dependencies. Each "
            "requirement must be satisfied by a hash-approved, "
            "interpreter-compatible wheel in the --find-links directory."
        )
    return solution


def match_lock_entries(
    entries: Sequence[LockEntry], catalog: WheelCatalog
) -> list[ApprovedWheel]:
    """
    Resolve every lock entry to the exact catalog wheel identified by
    (canonical name, version, SHA-256 digest).
    """
    selected: list[ApprovedWheel] = []
    for entry in entries:
        wheel = catalog.by_identity.get((entry.name, entry.version, entry.digest))
        if wheel is None:
            # The lock version spelling may differ from the metadata spelling
            # only by PEP 440 normalization; the digest is the strong identity.
            digest_wheels = [
                candidate
                for candidate in catalog.wheels
                if candidate.digest == entry.digest and candidate.name == entry.name
            ]
            for candidate in digest_wheels:
                try:
                    if Version(entry.version) == candidate.version_obj:
                        wheel = candidate
                        break
                except InvalidVersion:
                    continue
        if wheel is None:
            raise ApprovedModeError(
                "No approved, interpreter-compatible wheel in the --find-links "
                f"directory matches lock entry {entry.name}=={entry.version} "
                f"with sha256:{entry.digest}. The digest may have been "
                "withdrawn from --approved-wheels or the wheel file is missing."
            )
        selected.append(wheel)
    return selected


def verify_dependency_closure(
    entries: Sequence[LockEntry], selected: Sequence[ApprovedWheel]
) -> None:
    """
    Verify that every marker-effective dependency of every selected wheel is
    represented in the lock by a pinned version satisfying its specifier.
    """
    lock_by_name = {entry.name: entry for entry in entries}

    for wheel in selected:
        for dependency in wheel.requires:
            if dependency.marker is not None and not marker_is_effective(
                dependency.marker
            ):
                continue
            dependency_name = canonicalize_name(dependency.name)
            entry = lock_by_name.get(dependency_name)
            if entry is None:
                raise ApprovedModeError(
                    f"Dependency {dependency.name} ({dependency.specifier}) of "
                    f"approved wheel {wheel.filename} is missing from the lock; "
                    "the lock must contain an entry satisfying the constraint."
                )
            try:
                pinned_version = Version(entry.version)
            except InvalidVersion as exc:
                raise ApprovedModeError(
                    f"Lock entry {dependency_name} has invalid version "
                    f"{entry.version!r}: {exc}"
                ) from exc
            if not dependency.specifier.contains(pinned_version):
                raise ApprovedModeError(
                    f"Lock entry {dependency_name}=={entry.version} does not "
                    f"satisfy dependency constraint {dependency.specifier} "
                    f"required by approved wheel {wheel.filename}."
                )


def render_approved_lock(
    selected: Sequence[ApprovedWheel], *, include_header: bool = True
) -> str:
    """Render the deterministic, single-hash-per-package requirements lock."""
    lines: list[str] = []
    if include_header:
        lines.extend(
            [
                "# This file was generated by pip-tools in --approved-wheels mode.",
                "# Each package is pinned to exactly one SHA-256-approved wheel.",
            ]
        )
    for wheel in sorted(selected, key=lambda item: item.name):
        lines.append(f"{wheel.name}=={wheel.version} \\")
        lines.append(f"    --hash={APPROVED_HASH_ALGORITHM}:{wheel.digest}")
    return "\n".join(lines) + "\n"


def write_lock_atomically(output_name: str, payload: str) -> None:
    """
    Write the lock to ``output_name`` atomically.

    The previous lock file is left untouched if anything fails before the
    final ``os.replace``.  ``-`` writes to stdout.
    """
    if output_name == "-":
        import sys

        sys.stdout.write(payload)
        return

    target = Path(output_name)
    try:
        target_mode = target.stat().st_mode & 0o777
    except OSError:
        target_mode = 0o644

    temporary_name: str | None = None
    fd: int | None = None
    try:
        fd, temporary_name = tempfile.mkstemp(
            dir=str(target.parent) if str(target.parent) else None,
            prefix=".piptools-approved-lock-",
            suffix=".tmp",
        )
        os.fchmod(fd, target_mode)
        with os.fdopen(fd, "w", encoding="utf-8") as temporary:
            fd = None  # owned by the context manager now
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_name, target)
        temporary_name = None
    except OSError as exc:
        raise ApprovedModeError(f"Cannot write lock file {target}: {exc}") from exc
    finally:
        if fd is not None:
            os.close(fd)
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except OSError:
                pass


def stage_wheels(
    selected: Sequence[ApprovedWheel], staging_directory: Path
) -> list[Path]:
    """
    Copy the just-verified wheels into a private staging directory and
    re-hash the copies so the bytes handed to pip are immune to later
    changes in the original --find-links directory.
    """
    staged: list[Path] = []
    staging_directory.mkdir(parents=True, exist_ok=True)
    for wheel in selected:
        destination = staging_directory / wheel.filename
        if destination.exists():
            # Defensive: never let two artifacts share a staged filename.
            destination = staging_directory / (
                f"{wheel.name}-{wheel.version}-{wheel.digest[:12]}.whl"
            )
        shutil.copy2(wheel.path, destination)
        if sha256_file(destination) != wheel.digest:
            raise ApprovedModeError(
                f"Staged copy of {wheel.filename} failed SHA-256 verification; "
                "refusing to install unverified bytes."
            )
        staged.append(destination)
    return staged


_FORBIDDEN_PIP_ARG_PREFIXES = (
    "--index-url",
    "--extra-index-url",
    "--find-links",
    "-i",
    "-f",
)


def find_forbidden_pip_args(pip_args_str: str | None) -> list[str]:
    """Return source-selection tokens hidden inside ``--pip-args``."""
    if not pip_args_str:
        return []
    import shlex

    forbidden: list[str] = []
    try:
        tokens = shlex.split(pip_args_str)
    except ValueError:
        # Let pip's own argument parser report malformed args in non-approved
        # mode; in approved mode any unparseable passthrough is a conflict.
        return [pip_args_str]
    for token in tokens:
        base = token.split("=", 1)[0]
        if base in _FORBIDDEN_PIP_ARG_PREFIXES:
            forbidden.append(token)
        elif base.startswith(("-i", "-f")) and len(base) > 2:
            forbidden.append(token)
    return forbidden
