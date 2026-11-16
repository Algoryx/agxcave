# Git LFS migration for selected branches

- main and selected branches will move agx files to git lfs
- oldmain is kept as reference for tags and other branches

## Before the migration

- Announce a code freeze: nobody pushes to the migrated branches until the migration is done.
- Open merge requests against migrated branches will show the rewritten history and must be rebased afterwards
  (see "Unmigrated branches" below).

## Do the migration - bring all .agx files into LFS

```bash
# Branches to migrate, main first
BRANCHES="main feature/f1 feature/f2"

# Make sure every branch to migrate exists locally and matches origin
git fetch origin
for b in $BRANCHES; do
  git switch "$b"
  git reset --hard "origin/$b"
done

# Backup main to oldmain for future reference
git switch main
git branch oldmain
git rev-parse oldmain > /tmp/oldmain-sha
git push origin oldmain

# Fetch all existing LFS objects
git lfs fetch --all origin $BRANCHES

INCLUDE_REFS=""
for b in $BRANCHES; do INCLUDE_REFS="$INCLUDE_REFS --include-ref=refs/heads/$b"; done
git lfs migrate import --include='*.agx' $INCLUDE_REFS

# Verify oldmain untouched - must print "oldmain untouched"
test "$(git rev-parse oldmain)" = "$(cat /tmp/oldmain-sha)" && echo "oldmain untouched"

# Verify the rewrite: .agx files are LFS pointers on every migrated branch
grep agx .gitattributes
for b in $BRANCHES; do
  echo "== $b"
  git lfs ls-files "$b" | grep '\.agx$'
  git lfs fsck --pointers "$b"
done

# Upload LFS objects, then publish exactly the rewritten branches.
git lfs push --all origin $BRANCHES
for b in $BRANCHES; do
  git push --force-with-lease origin "$b:refs/heads/$b"
done
```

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
git lfs migrate import --include='*.agx' --include-ref=refs/heads/my-feature

# Must print the SHA of B' (a commit on origin/main). If it prints nothing, use option 2.
git merge-base my-feature origin/main

git rebase origin/main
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

### Verify (both options)

```bash
# Must report no .agx files stored outside LFS
git lfs fsck --pointers my-feature
```
