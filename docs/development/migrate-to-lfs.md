# Git LFS migration for selected branches

Status: operational runbook for a coordinated repository-history migration and
recovery of affected checkouts. It is not part of ordinary installation. The
migration completion status is not established here; use the steps only in the
context of that coordinated operation. For routine setup, see
[missing or unreadable assets](../guides/troubleshooting.md#missing-or-unreadable-assets).

- main, selected branches and all tags will move agx files to git lfs
- oldmain is kept as reference for unmigrated branches
- GitLab mirrors all tags to GitHub, and GitHub rejects files over 100 MB. Never create a tag on a commit from the old
  history (oldmain or an unmigrated branch): the mirror fails until that tag is removed or migrated.

## Before the migration

- Announce a code freeze: nobody pushes to the migrated branches until the migration is done.
- Open merge requests for migrated branches keep working, GitLab follows the branch name, not the commits:
  - MRs from a migrated branch show the rewritten commits as a new MR version. Line comments on the old version may
    be marked outdated, and approvals may be reset depending on the project settings.
  - MRs from an unmigrated branch show a broken diff and cannot be merged until the branch is rebased and force-pushed
    (see "Unmigrated branches" below).
  - Merged and closed MRs keep pointing at the old commits, which GitLab keeps reachable.

## Do the migration - bring all .agx files into LFS

```bash
# Branches to migrate, main first (an array, so this works in both bash and zsh)
BRANCHES=(main feature/f1 feature/f2)

# Make sure every branch to migrate exists locally and matches origin
git fetch origin
for b in "${BRANCHES[@]}"; do
  git switch "$b"
  git reset --hard "origin/$b"
done

# Backup main to oldmain on origin. Do not create a local oldmain before the
# rewrite: git lfs migrate would rewrite it too, since it points at the same commit as main.
git switch main
git rev-parse main > /tmp/oldmain-sha
git push origin "$(cat /tmp/oldmain-sha):refs/heads/oldmain"

# Fetch all existing LFS objects
git lfs fetch --all origin "${BRANCHES[@]}"

INCLUDE_REFS=()
for b in "${BRANCHES[@]}"; do INCLUDE_REFS+=("--include-ref=refs/heads/$b"); done
git lfs migrate import --include='*.agx' "${INCLUDE_REFS[@]}"

# Create local oldmain from the saved SHA, then verify - must print "oldmain untouched"
git branch oldmain "$(cat /tmp/oldmain-sha)"
test "$(git rev-parse oldmain)" = "$(cat /tmp/oldmain-sha)" && echo "oldmain untouched"

# Verify the rewrite: .agx files are LFS pointers on every migrated branch
grep agx .gitattributes
for b in "${BRANCHES[@]}"; do
  echo "== $b"
  git lfs ls-files "$b" | grep '\.agx$'
  git lfs fsck --pointers "$b"
done

# Upload LFS objects, then publish exactly the rewritten branches.
git lfs push --all origin "${BRANCHES[@]}"
for b in "${BRANCHES[@]}"; do
  git push --force-with-lease origin "${b}:refs/heads/${b}"   # braces needed: in zsh "$b:r..." is a modifier
done

# The migration also rewrote local tags pointing into the migrated history. Check that no tag still holds .agx files
# outside LFS, then publish the tags (temporarily lift GitLab tag protection if release tags are protected).
git lfs fsck --pointers $(git tag)
git lfs push origin --all $(git tag)
git push --force origin --tags
```

GitLab mirrors all tags to GitHub, so do not keep the old tags on GitLab under other names; `oldmain` is the
reference for the old history.

## After the migration

- In GitLab, restore the branch protection (disallow force push) on `main` and other protected branches.
- Lift the code freeze and tell all developers to follow the next section.

## All Developers: update local clones after migration

Finish, commit, or stash uncommitted work first. Resetting a branch discards its old branch tip, and the rewritten
history cannot be merged directly with the old one. Local commits that were not pushed are kept on the backup branch;
bring them over with the procedure in "Unmigrated branches" below, treating the backup branch as `my-feature`.

```bash
# Save the old local tip, then align main with the migrated GitLab branch.
git fetch origin
git branch backup/main-before-lfs main
git switch main
git reset --hard origin/main
git lfs pull origin main

# Replace the old local tags with the migrated ones (a plain fetch keeps existing tags)
git fetch --tags --force origin
```

For each migrated feature branch you have locally, save its old tip and align it with the new remote branch. Replace the branch name below:

```bash
git branch backup/f1-before-lfs feature/f1
git switch feature/f1
git reset --hard origin/feature/f1
git lfs pull origin feature/f1
```

## Unmigrated branches: rebase onto new main after migration

Applies to every branch that was not migrated, including branches of external developers.

Suppose a developer has this history
```
A --- B --- C --- D    oldmain
       \
        E --- F        my-feature
```

The goal is:

```
A' --- B' --- C' --- D'    main
                     \
                      E' --- F'    my-feature
```

Commits `E` and `F` still store `.agx` files directly in git, while new `main` stores them as LFS pointers. A plain
rebase therefore gives conflicts on every `.agx` file the branch modified, and silently stores `.agx` files the branch
added outside LFS. Use one of the options below.

### Option 1 (recommended): migrate the branch, then rebase

`git lfs migrate import` is deterministic, so rewriting the branch with the same options turns `A` and `B` into the
same `A'` and `B'` that are already on the new main.

```bash
git fetch origin
git switch my-feature

# Save the original branch: the migration below rewrites it
git branch backup/my-feature my-feature

git lfs migrate import --include='*.agx' --include-ref=refs/heads/my-feature

# Must print the SHA of B' (a commit on origin/main). If it prints nothing, fall back to option 2.
git merge-base my-feature origin/main

git rebase origin/main
```

To fall back to option 2 (if the merge base is missing or the rebase fails), restore the original branch first:

```bash
git rebase --abort                          # only if a rebase is in progress
git reset --hard backup/my-feature
```

### Option 2: rebase from the old branch point and resolve .agx files manually

```bash
git fetch origin
OLD_BASE=$(git merge-base my-feature origin/oldmain)
git switch my-feature
git rebase --onto origin/main "$OLD_BASE"
```

For each conflicting `.agx` file, keep the branch version; `git add` stores it as an LFS pointer:

```bash
git checkout --theirs path/to/file.agx
git add path/to/file.agx
git rebase --continue
```

After the rebase, move any `.agx` files added by the branch into LFS:

```bash
git add --renormalize .
git commit -m "Move .agx files to LFS"
```

### Option 3: copy the branch changes onto new main as one commit

Use this if option 2 gives too many conflicts, for example when the branch contains merges from main.

Caveats:

- The branch history is lost: all changes end up in a single commit on a new branch, authored by whoever runs these steps.
  `git blame` and `git log` on the new branch show that commit, not the original ones.
- Keep the original history as a backup branch on GitLab (see the push step below), since pushing the result
  replaces `my-feature` on GitLab.

First merge `oldmain` into the branch, so that conflicts are resolved in the old history and the difference to
`oldmain` contains only the changes of the branch:

```bash
git fetch origin
git switch my-feature
git merge origin/oldmain
# Resolve any conflicts and commit the merge
```

Then create a new branch from new main and copy the changes onto it. Non-`.agx` files are applied as a patch, so
changes made on main after the migration are kept; `.agx` files are copied and stored as LFS pointers by
`git add --renormalize`:

```bash
git switch -c my-feature-lfs origin/main

# Apply all changes except .agx files; resolve any conflicts it reports
git diff --binary origin/oldmain my-feature -- . ':(exclude)*.agx' | git apply --3way --index

# Copy .agx files the branch added or modified, and delete the ones it removed
git diff --no-renames --name-only -z --diff-filter=AM origin/oldmain my-feature -- '*.agx' \
  | xargs -0 -r git checkout my-feature --
git diff --no-renames --name-only -z --diff-filter=D origin/oldmain my-feature -- '*.agx' \
  | xargs -0 -r git rm --

git add --renormalize .
git commit -m "Changes from my-feature, copied onto LFS-migrated main"
```

Review the result with `git diff origin/main my-feature-lfs` before pushing it.

Push the result to the original branch name, so that an open merge request for `my-feature` is kept together with
its discussions. Push the original history to a backup branch first:

```bash
git push origin my-feature:refs/heads/backup/my-feature
git push --force-with-lease origin my-feature-lfs:my-feature
```

### Verify (all options)

```bash
# Must report no .agx files stored outside LFS (use my-feature-lfs for option 3)
git lfs fsck --pointers my-feature
```
