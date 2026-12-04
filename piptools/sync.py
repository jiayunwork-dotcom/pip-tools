from __future__ import annotations

import collections
import os
import sys
import tempfile
from collections.abc import Iterable, Mapping, ValuesView
from subprocess import run  # nosec

import click
from pip._internal.models.direct_url import ArchiveInfo
from pip._internal.req import InstallRequirement
from pip._internal.utils.compat import stdlib_pkgs
from pip._internal.utils.direct_url_helpers import (
    direct_url_as_pep440_direct_reference,
    direct_url_from_link,
)
from pip._vendor.packaging.markers import Marker

from ._compat import Distribution, canonicalize_name, get_dev_pkgs
from .exceptions import IncompatibleRequirements
from .logging import log
from .utils import (
    flat_map,
    format_requirement,
    get_hashes_from_ireq,
    is_url_requirement,
    key_from_ireq,
    key_from_req,
)

#: PEP 508 marker variables as reported by the environment being synced.
#: ``None`` means "evaluate against the interpreter running pip-tools",
#: preserving the historical behavior when no target snapshot is supplied.
MarkerEnvironment = Mapping[str, str]

PACKAGES_TO_IGNORE = [
    "-markerlib",
    "pip",
    "pip-tools",
    "pip-review",
    "pkg-resources",
    *stdlib_pkgs,
    *get_dev_pkgs(),
]


def marker_is_active(
    marker: Marker | None, marker_environment: MarkerEnvironment | None
) -> bool:
    """Evaluate a PEP 508 marker against the sync target environment.

    A missing marker always matches.  When ``marker_environment`` is ``None``
    the marker is evaluated against the current (initiating) interpreter,
    matching :meth:`InstallRequirement.match_markers` for the default sync
    path.  Otherwise the target's marker variables override the current
    process defaults and ``extra`` is forced to the empty string, i.e. no
    extras are requested by ``pip-sync``.
    """
    if marker is None:
        return True
    if marker_environment is None:
        return marker.evaluate({"extra": ""})
    return marker.evaluate({**marker_environment, "extra": ""})


def requirement_matches_target(
    ireq: InstallRequirement, marker_environment: MarkerEnvironment | None
) -> bool:
    """Return whether a lock requirement's markers hold in the target."""
    if marker_environment is None:
        # Keep the exact historical evaluation path for the default sync.
        return ireq.match_markers()
    return marker_is_active(ireq.markers, marker_environment)


def dependency_tree(
    installed_keys: Mapping[str, Distribution],
    root_key: str,
    marker_environment: MarkerEnvironment | None = None,
) -> set[str]:
    """Calculate the dependency tree for a package.

    Return a collection of all of the package's dependencies.
    Uses a DFS traversal algorithm.

    ``installed_keys`` should be a {key: requirement} mapping, e.g.
    {'django': from_line('django==1.8')}
    :param root_key: the key to return the dependency tree for
    :type root_key: str
    :param marker_environment: PEP 508 marker variables of the environment
        being synced.  A dependency edge is followed only when its marker
        holds in this environment *and* the installed version satisfies the
        declared specifier.  ``None`` evaluates markers in the current
        process, preserving the default sync behavior.
    """
    dependencies = set()
    queue: collections.deque[Distribution] = collections.deque()

    if root_key in installed_keys:
        dep = installed_keys[root_key]
        queue.append(dep)

    while queue:
        v = queue.popleft()
        key = canonicalize_name(v.key)
        if key in dependencies:
            continue

        dependencies.add(key)

        for dep_specifier in v.requires:
            dep_name = key_from_req(dep_specifier)
            if dep_name in installed_keys:
                dep = installed_keys[dep_name]

                if marker_is_active(
                    dep_specifier.marker, marker_environment
                ) and dep_specifier.specifier.contains(dep.version):
                    queue.append(dep)

    return dependencies


def get_dists_to_ignore(
    installed: Iterable[Distribution],
    marker_environment: MarkerEnvironment | None = None,
) -> list[str]:
    """Return a collection of package names to ignore by ``pip-sync``.

    Based on the currently installed environment.  For example, when pip-tools
    is installed in the local environment, it should be ignored, including all
    of its dependencies (e.g. click).  When pip-tools is not installed
    locally, click should also be installed/uninstalled depending on the given
    requirements.

    Protection is propagated along declared dependency edges only when the
    edge's marker holds in ``marker_environment`` (the targeted environment
    for ``--python-executable`` syncs) and the installed version satisfies
    the declaration.
    """
    installed_keys = {canonicalize_name(r.key): r for r in installed}
    return list(
        flat_map(
            lambda req: dependency_tree(installed_keys, req, marker_environment),
            PACKAGES_TO_IGNORE,
        )
    )


def merge(
    requirements: Iterable[InstallRequirement],
    ignore_conflicts: bool,
    marker_environment: MarkerEnvironment | None = None,
) -> ValuesView[InstallRequirement]:
    by_key: dict[str, InstallRequirement] = {}

    for ireq in requirements:
        # Limitation: URL requirements are merged by precise string match, so
        # "file:///example.zip#egg=example", "file:///example.zip", and
        # "example==1.0" will not merge with each other
        if requirement_matches_target(ireq, marker_environment):
            key = key_from_ireq(ireq)

            if not ignore_conflicts:
                existing_ireq = by_key.get(key)
                if existing_ireq:
                    # NOTE: We check equality here since we can assume that the
                    # requirements are all pinned
                    if (
                        ireq.req
                        and existing_ireq.req
                        and ireq.specifier != existing_ireq.specifier
                    ):
                        raise IncompatibleRequirements(ireq, existing_ireq)

            # TODO: Always pick the largest specifier in case of a conflict
            by_key[key] = ireq
    return by_key.values()


def diff_key_from_ireq(ireq: InstallRequirement) -> str:
    """Calculate key for comparing a compiled requirement with installed modules.

    For URL requirements, only provide a useful key if the url includes
    a hash, e.g. #sha1=..., in any of the supported hash algorithms.
    Otherwise return ``ireq.link`` so the key will not match and the package will
    reinstall. Reinstall is necessary to ensure that packages will reinstall
    if the contents at the URL have changed but the version has not.
    """
    if is_url_requirement(ireq):
        if getattr(ireq.req, "name", None) and ireq.link.has_hash:
            return str(
                direct_url_as_pep440_direct_reference(
                    direct_url_from_link(ireq.link), ireq.req.name
                )
            )
        # TODO: Also support VCS and editable installs.
        return str(ireq.link)
    return key_from_ireq(ireq)


def diff_key_from_req(req: Distribution) -> str:
    """Get a unique key for the requirement."""
    key = canonicalize_name(req.key)
    if (
        req.direct_url
        and isinstance(req.direct_url.info, ArchiveInfo)
        and req.direct_url.info.hash
    ):
        key = direct_url_as_pep440_direct_reference(req.direct_url, key)
    # TODO: Also support VCS and editable installs.
    return key


def diff(
    compiled_requirements: Iterable[InstallRequirement],
    installed_dists: Iterable[Distribution],
    marker_environment: MarkerEnvironment | None = None,
) -> tuple[set[InstallRequirement], set[str]]:
    """Calculate which packages should be installed or uninstalled.

    Compared are the compiled requirements and a list of currently
    installed modules.  Marker applicability is judged against
    ``marker_environment`` when given (the target of a
    ``--python-executable`` sync); otherwise the running interpreter is
    used, as in the default sync path.
    """
    requirements_lut = {diff_key_from_ireq(r): r for r in compiled_requirements}

    satisfied = set()  # holds keys
    to_install = set()  # holds InstallRequirement objects
    to_uninstall = set()  # holds keys

    pkgs_to_ignore = get_dists_to_ignore(installed_dists, marker_environment)
    for dist in installed_dists:
        key = diff_key_from_req(dist)
        if key not in requirements_lut or not requirement_matches_target(
            requirements_lut[key], marker_environment
        ):
            to_uninstall.add(key)
        elif requirements_lut[key].specifier.contains(dist.version):
            satisfied.add(key)

    for key, requirement in requirements_lut.items():
        if key not in satisfied and requirement_matches_target(
            requirement, marker_environment
        ):
            to_install.add(requirement)

    # Make sure to not uninstall any packages that should be ignored
    to_uninstall -= set(pkgs_to_ignore)

    return (to_install, to_uninstall)


def sync(
    to_install: Iterable[InstallRequirement],
    to_uninstall: Iterable[InstallRequirement],
    dry_run: bool = False,
    install_flags: list[str] | None = None,
    ask: bool = False,
    python_executable: str | None = None,
) -> int:
    """Install and uninstall the given sets of modules."""
    exit_code = 0

    python_executable = python_executable or sys.executable

    if not to_uninstall and not to_install:
        log.info("Everything up-to-date", err=False)
        return exit_code

    pip_flags = []
    if log.verbosity < 0:
        pip_flags += ["-q"]

    if ask:
        dry_run = True

    if dry_run:
        if to_uninstall:
            click.echo("Would uninstall:")
            for pkg in sorted(to_uninstall):
                click.echo(f"  {pkg}")

        if to_install:
            click.echo("Would install:")
            for ireq in sorted(to_install, key=key_from_ireq):
                click.echo(f"  {format_requirement(ireq)}")

        exit_code = 1

    if ask and click.confirm("Would you like to proceed with these changes?"):
        dry_run = False
        exit_code = 0

    if not dry_run:
        if to_uninstall:
            run(  # nosec
                [
                    python_executable,
                    "-m",
                    "pip",
                    "uninstall",
                    "-y",
                    *pip_flags,
                    *sorted(to_uninstall),
                ],
                check=True,
            )

        if to_install:
            if install_flags is None:
                install_flags = []
            # prepare requirement lines
            req_lines = []
            for ireq in sorted(to_install, key=key_from_ireq):
                ireq_hashes = get_hashes_from_ireq(ireq)
                req_lines.append(format_requirement(ireq, hashes=ireq_hashes))

            # save requirement lines to a temporary file
            tmp_req_file = tempfile.NamedTemporaryFile(mode="wt", delete=False)
            tmp_req_file.write("\n".join(req_lines))
            tmp_req_file.close()

            try:
                run(  # nosec
                    [
                        python_executable,
                        "-m",
                        "pip",
                        "install",
                        "-r",
                        tmp_req_file.name,
                        *pip_flags,
                        *install_flags,
                    ],
                    check=True,
                )
            finally:
                os.unlink(tmp_req_file.name)

    return exit_code
