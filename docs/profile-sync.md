# Profile mode: several applications in one virtual environment

Classic `pip-sync` makes the **whole** environment match one requirements
file: everything not listed is uninstalled. That is exactly right when one
application owns the environment, but it breaks down when several
applications — each with its own lock file — share a single virtual
environment: syncing one application would uninstall the others' packages.

Profile mode solves this with per-application *claims* recorded in a shared
ledger:

<!-- pyml disable-num-lines 2 commands-show-output -->
```console
$ pip-sync --profile NAME --profile-state STATE.json LOCK
```

* `LOCK` is a complete `name==version` manifest for **one** application
  (one pin per line; blank lines and `#` comments are allowed; an empty
  file withdraws all of the profile's claims).
* `NAME` identifies the application. Each sync only replaces `NAME`'s
  claims; every other profile's claims are left untouched.
* `STATE.json` is a JSON ledger shared by all profiles in the
  environment. It is created on the first successful sync and records
  which profile claims which package version, and which packages were
  installed by managed syncs. The ledger is bound to the **current
  virtual environment**; a ledger written by another environment is
  rejected with exit status `2`.

When `--profile`/`--profile-state` are omitted, `pip-sync` behaves exactly
as before. The two options must always be passed together, and `NAME`
must not be empty.

## What may be combined with profile mode

Only `--dry-run`, `--no-index` and `--find-links` may be used together
with `--profile`. Passing any other option exits with status `2`.

## Sharing rules

* The same package version may be claimed by several profiles at once.
* If another profile still claims a package at a version that conflicts
  with the lock, the sync exits with status `2` before pip is called.
* Packages that already exist in the environment but are not managed by
  any profile are **borrowed** when their version matches the lock, and
  are always kept. If such an unmanaged package's version does not match
  the lock, the sync exits with status `2` — profile mode never replaces
  or removes packages it does not manage.
* Withdrawing the last claim on a package (for example by syncing an
  empty lock) uninstalls it only if a managed sync installed it.
* Installs and uninstalls are limited to the planned packages
  (`pip install --no-deps`); nothing else in the environment is touched.
* Re-sending the same lock when the environment has not changed does not
  reinstall anything.

## Example

```console
# Application "web" and application "worker" share one environment.
$ pip-sync --profile web --profile-state shared.json \
    --no-index --find-links ./wheels web.lock
$ pip-sync --profile worker --profile-state shared.json \
    --no-index --find-links ./wheels worker.lock

# Both locks pin small-fake-b==0.2: it is installed once and survives
# either profile's updates. Deploying a new web.lock only touches web's
# own packages.

# Retire the "web" application: withdraw all of its claims. Packages
# still claimed by "worker" stay installed.
$ echo -n "" > web.lock
$ pip-sync --profile web --profile-state shared.json web.lock
```

## Safety guarantees

Before any package is touched, the planned change is journaled next to
the state file (`STATE.json.journal`). If pip fails or the process dies
mid-sync, the state file keeps the last **completed** state — an
unfinished plan is never recorded as successful. The next real run of any
profile first completes the pending change or rolls the environment back
to its pre-change state; if recovery itself fails, the command exits
non-zero and makes no new changes. While a recovery is pending,
`--dry-run` reports it and exits with status `2`.

`--dry-run` lists the packages that would be installed and uninstalled
under the same rules and leaves both the environment and the state file
untouched.

Concurrent syncs against the same ledger are serialized with an
inter-process lock (`STATE.json.lock`), so claims and package changes
always behave as if the syncs ran one after another.

An invalid lock, a corrupt ledger, a ledger belonging to another
environment, or a version conflict all exit with status `2` before pip
is called.
