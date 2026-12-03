from __future__ import annotations

import itertools
import os
import shlex
import shutil
import sys
import tempfile
import typing as _t
from pathlib import Path

import click
from click.core import ParameterSource
from pip._internal.commands import create_command
from pip._internal.commands.install import InstallCommand
from pip._internal.index.package_finder import PackageFinder
from pip._internal.metadata import get_environment
from pip._internal.req import InstallRequirement

from .. import approved as approved_mode
from .. import profiles as profile_mode
from .. import sync
from .._compat import Distribution, canonicalize_name, parse_requirements
from .._internal import _pip_api
from ..exceptions import PipToolsError
from ..logging import log
from ..repositories import PyPIRepository
from ..utils import (
    flat_map,
    get_required_pip_specification,
    get_sys_path_for_python_executable,
)
from . import options
from ._deprecations import filter_deprecated_pip_args

DEFAULT_REQUIREMENTS_FILE = "requirements.txt"

# Options that may not be combined with --profile/--profile-state mode.
# Only --dry-run, --no-index and --find-links are allowed there.
_PROFILE_MODE_FORBIDDEN_OPTIONS = (
    "ask",
    "force",
    "approved_wheels",
    "index_url",
    "extra_index_url",
    "trusted_host",
    "python_executable",
    "user_only",
    "cert",
    "client_cert",
    "pip_args_str",
    "verbose",
    "quiet",
)


@click.command(
    name="pip-sync", context_settings={"help_option_names": options.help_option_names}
)
@options.version
@options.ask
@options.dry_run
@options.force
@options.find_links
@options.approved_wheels
@options.profile
@options.profile_state
@options.index_url
@options.extra_index_url
@options.trusted_host
@options.no_index
@options.python_executable
@options.verbose
@options.quiet
@options.user
@options.cert
@options.client_cert
@options.src_files
@options.pip_args
@options.config
@options.no_config
def cli(
    ask: bool,
    dry_run: bool,
    force: bool,
    find_links: tuple[str, ...],
    index_url: str | None,
    extra_index_url: tuple[str, ...],
    trusted_host: tuple[str, ...],
    no_index: bool,
    python_executable: str | None,
    verbose: int,
    quiet: int,
    user_only: bool,
    cert: str | None,
    client_cert: str | None,
    src_files: tuple[str, ...],
    pip_args_str: str | None,
    config: Path | None,
    no_config: bool,
    approved_wheels: str | None,
    profile_name: str | None,
    profile_state_file: str | None,
) -> None:
    """Synchronize virtual environment with requirements.txt."""
    log.verbosity = verbose - quiet

    if profile_name is not None or profile_state_file is not None:
        sys.exit(
            _sync_profile_mode(
                profile_name=profile_name,
                profile_state_file=profile_state_file,
                src_files=src_files,
                dry_run=dry_run,
                no_index=no_index,
                find_links=find_links,
            )
        )

    if not src_files:
        if os.path.exists(DEFAULT_REQUIREMENTS_FILE):
            src_files = (DEFAULT_REQUIREMENTS_FILE,)
        else:
            msg = "No requirement files given and no {} found in the current directory"
            log.error(msg.format(DEFAULT_REQUIREMENTS_FILE))
            sys.exit(2)

    if any(src_file.endswith(".in") for src_file in src_files):
        msg = (
            "Some input files have the .in extension, which is most likely an error "
            "and can cause weird behaviour. You probably meant to use "
            "the corresponding *.txt file?"
        )
        if force:
            log.warning("WARNING: " + msg)
        else:
            log.error("ERROR: " + msg)
            sys.exit(2)

    if config:
        log.debug(f"Using pip-tools configuration defaults found in '{config !s}'.")

    if approved_wheels is not None:
        sys.exit(
            _sync_approved_wheels(
                approved_wheels_file=approved_wheels,
                find_links=find_links,
                src_files=src_files,
                dry_run=dry_run,
                ask=ask,
                force=force,
                user_only=user_only,
                python_executable=python_executable,
                index_url=index_url,
                extra_index_url=extra_index_url,
                pip_args_str=pip_args_str,
            )
        )

    if python_executable:
        _validate_python_executable(python_executable)

    install_command = _t.cast(InstallCommand, create_command("install"))
    options, _ = install_command.parse_args([])
    session = install_command._build_session(options)
    finder = install_command._build_package_finder(options=options, session=session)

    # Parse requirements file. Note, all options inside requirements file
    # will be collected by the finder.
    requirements = flat_map(
        lambda src: parse_requirements(src, finder=finder, session=session), src_files
    )

    try:
        merged_requirements = sync.merge(requirements, ignore_conflicts=force)
    except PipToolsError as e:
        log.error(str(e))
        sys.exit(2)

    paths = (
        None
        if python_executable is None
        else get_sys_path_for_python_executable(python_executable)
    )
    installed_dists = _get_installed_distributions(
        user_only=user_only,
        local_only=python_executable is None,
        paths=paths,
    )
    to_install, to_uninstall = sync.diff(merged_requirements, installed_dists)

    install_flags = _compose_install_flags(
        finder,
        no_index=no_index,
        index_url=index_url,
        extra_index_url=extra_index_url,
        trusted_host=trusted_host,
        find_links=find_links,
        user_only=user_only,
        cert=cert,
        client_cert=client_cert,
    ) + shlex.split(pip_args_str or "")
    install_flags = filter_deprecated_pip_args(install_flags)

    sys.exit(
        sync.sync(
            to_install,
            to_uninstall,
            dry_run=dry_run,
            install_flags=install_flags,
            ask=ask,
            python_executable=python_executable,
        )
    )


def _validate_python_executable(python_executable: str) -> None:
    """
    Validates incoming python_executable argument passed to CLI.
    """
    resolved_python_executable = shutil.which(python_executable)
    if resolved_python_executable is None:
        msg = "Could not resolve '{}' as valid executable path or alias."
        log.error(msg.format(python_executable))
        sys.exit(2)

    # Ensure that target python executable has the right version of pip installed
    pip_version = _pip_api.get_pip_version_for_python_executable(python_executable)
    required_pip_specification = get_required_pip_specification()
    if not required_pip_specification.contains(pip_version, prereleases=True):
        msg = (
            "Target python executable '{}' has pip version {} installed. "
            "Version {} is expected."
        )
        log.error(
            msg.format(python_executable, pip_version, required_pip_specification)
        )
        sys.exit(2)


def _compose_install_flags(
    finder: PackageFinder,
    no_index: bool,
    index_url: str | None,
    extra_index_url: tuple[str, ...],
    trusted_host: tuple[str, ...],
    find_links: tuple[str, ...],
    user_only: bool,
    cert: str | None,
    client_cert: str | None,
) -> list[str]:
    """
    Compose install flags with the given finder and CLI options.
    """
    result = []

    # Build --index-url/--extra-index-url/--no-index
    if no_index:
        result.append("--no-index")
    elif index_url is not None:
        result.extend(["--index-url", index_url])
    elif finder.index_urls:
        finder_index_url = finder.index_urls[0]
        if finder_index_url != PyPIRepository.DEFAULT_INDEX_URL:
            result.extend(["--index-url", finder_index_url])
        for extra_index in finder.index_urls[1:]:
            result.extend(["--extra-index-url", extra_index])
    else:
        result.append("--no-index")

    for extra_index in extra_index_url:
        result.extend(["--extra-index-url", extra_index])

    # Build --trusted-hosts
    for host in itertools.chain(trusted_host, finder.trusted_hosts):
        result.extend(["--trusted-host", host])

    # Build --find-links
    for link in itertools.chain(find_links, finder.find_links):
        result.extend(["--find-links", link])

    # Build format controls --no-binary/--only-binary
    for format_control in ("no_binary", "only_binary"):
        formats = getattr(finder.format_control, format_control)
        if not formats:
            continue
        result.extend(
            ["--" + format_control.replace("_", "-"), ",".join(sorted(formats))]
        )

    if user_only:
        result.append("--user")

    if cert is not None:
        result.extend(["--cert", cert])

    if client_cert is not None:
        result.extend(["--client-cert", client_cert])

    return result


def _get_installed_distributions(
    local_only: bool = True,
    user_only: bool = False,
    paths: list[str] | None = None,
) -> list[Distribution]:
    """Return a list of installed Distribution objects."""

    env = get_environment(paths)
    dists = env.iter_installed_distributions(
        local_only=local_only,
        user_only=user_only,
        skip=[],
    )
    return [Distribution.from_pip_distribution(dist) for dist in dists]


def _sync_approved_wheels(
    *,
    approved_wheels_file: str,
    find_links: tuple[str, ...],
    src_files: tuple[str, ...],
    dry_run: bool,
    ask: bool,
    force: bool,
    user_only: bool,
    python_executable: str | None,
    index_url: str | None,
    extra_index_url: tuple[str, ...],
    pip_args_str: str | None,
) -> int:
    """
    Verify the whole approved lock and synchronize the environment.

    Every check (manifest, lock shape, artifact identity, dependency closure
    and compatibility) happens before any uninstall/install action.  The
    verified wheels are copied into a private staging directory and
    re-hashed there, so pip receives exactly the bytes that were approved
    and verified even if the original --find-links directory changes later.
    """
    staging_directory: Path | None = None
    try:
        if python_executable is not None:
            raise approved_mode.ApprovedModeError(
                "--python-executable is not allowed with --approved-wheels: "
                "wheels are checked for the current interpreter and synced "
                "into the current environment."
            )
        if index_url is not None:
            raise approved_mode.ApprovedModeError(
                "--index-url is not allowed with --approved-wheels: the "
                "--find-links DIR is the only artifact source."
            )
        if extra_index_url:
            raise approved_mode.ApprovedModeError(
                "--extra-index-url is not allowed with --approved-wheels: the "
                "--find-links DIR is the only artifact source."
            )
        forbidden_args = approved_mode.find_forbidden_pip_args(pip_args_str)
        if forbidden_args:
            raise approved_mode.ApprovedModeError(
                "Source-selection arguments passed via --pip-args are not allowed "
                "with --approved-wheels: " + ", ".join(forbidden_args)
            )

        directories = approved_mode.validate_find_links(find_links)
        if len(src_files) != 1:
            raise approved_mode.ApprovedModeError(
                "pip-sync with --approved-wheels expects exactly one lock file "
                "argument."
            )

        approved_digests = approved_mode.load_approved_digests(approved_wheels_file)
        entries = approved_mode.parse_approved_lock(src_files[0])
        catalog = approved_mode.scan_approved_wheels(directories, approved_digests)
        selected = approved_mode.match_lock_entries(entries, catalog)
        approved_mode.verify_dependency_closure(entries, selected)

        # Build InstallRequirements carrying the exact approved digest so the
        # standard sync path emits one --hash per package for pip.
        requirements: list[InstallRequirement] = []
        for entry in entries:
            ireq = _pip_api.create_install_requirement_from_line(
                f"{entry.name}=={entry.version}"
            )
            ireq.hash_options = {approved_mode.APPROVED_HASH_ALGORITHM: [entry.digest]}
            requirements.append(ireq)

        try:
            merged_requirements = sync.merge(
                requirements,
                ignore_conflicts=force,
            )
        except PipToolsError as exc:
            raise approved_mode.ApprovedModeError(str(exc)) from exc

        installed_dists = _get_installed_distributions(
            user_only=user_only,
            local_only=True,
            paths=None,
        )
        _, to_uninstall = sync.diff(merged_requirements, installed_dists)

        # Approved mode reinstalls every locked wheel from the verified bytes,
        # even when the same version is already installed.
        to_install = set(merged_requirements)

        staging_directory = Path(tempfile.mkdtemp(prefix="piptools-approved-wheels-"))
        approved_mode.stage_wheels(selected, staging_directory)

        install_flags = [
            "--no-index",
            "--find-links",
            str(staging_directory),
            "--only-binary",
            ":all:",
            "--force-reinstall",
        ]
        if user_only:
            install_flags.append("--user")

        log.debug(
            "Approved-wheels sync staging directory: "
            f"{staging_directory} ({len(selected)} wheel(s))"
        )

        return sync.sync(
            to_install,
            to_uninstall,
            dry_run=dry_run,
            install_flags=install_flags,
            ask=ask,
            python_executable=None,
        )
    except approved_mode.ApprovedModeError as exc:
        log.error(str(exc))
        return 2
    finally:
        if staging_directory is not None:
            shutil.rmtree(staging_directory, ignore_errors=True)


def _profile_forbidden_options() -> list[str]:
    """Return the options passed on the command line that profile mode rejects."""
    ctx = click.get_current_context()
    params = {param.name: param for param in ctx.command.params}
    forbidden = []
    for name in _PROFILE_MODE_FORBIDDEN_OPTIONS:
        if ctx.get_parameter_source(name) != ParameterSource.COMMANDLINE:
            continue
        param = params.get(name)
        if isinstance(param, click.Option) and param.opts:
            forbidden.append(param.opts[-1])
        else:
            forbidden.append("--" + name.replace("_", "-"))
    return forbidden


def _sync_profile_mode(
    *,
    profile_name: str | None,
    profile_state_file: str | None,
    src_files: tuple[str, ...],
    dry_run: bool,
    no_index: bool,
    find_links: tuple[str, ...],
) -> int:
    """
    Synchronize one profile's packages in a shared virtual environment.

    Every contract violation (unpaired or empty options, disallowed
    options, an invalid lock manifest, a corrupt or foreign ledger, or a
    version conflict) exits with code 2 before pip is called.
    """
    try:
        if profile_name is None or profile_state_file is None:
            raise profile_mode.ProfileError(
                "--profile and --profile-state must be used together."
            )
        if not profile_name.strip():
            raise profile_mode.ProfileError("--profile NAME must not be empty.")
        forbidden = _profile_forbidden_options()
        if forbidden:
            raise profile_mode.ProfileError(
                "pip-sync with --profile only allows --dry-run, --no-index "
                "and --find-links; not allowed: " + ", ".join(forbidden)
            )
        if len(src_files) != 1:
            raise profile_mode.ProfileError(
                "pip-sync with --profile expects exactly one LOCK file " "argument."
            )

        manifest = profile_mode.parse_profile_lock(src_files[0])

        install_flags: list[str] = []
        if no_index:
            install_flags.append("--no-index")
        for link in find_links:
            install_flags.extend(["--find-links", link])

        def _installed() -> dict[str, str]:
            return {
                canonicalize_name(dist.key): dist.version
                for dist in _get_installed_distributions(
                    user_only=False,
                    local_only=True,
                    paths=None,
                )
            }

        return profile_mode.sync_profile(
            profile=profile_name,
            state_path=profile_state_file,
            manifest=manifest,
            get_installed=_installed,
            install_flags=install_flags,
            dry_run=dry_run,
        )
    except profile_mode.ProfileError as exc:
        log.error(str(exc))
        return 2
