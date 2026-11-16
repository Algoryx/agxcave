# Git LFS migration for selected branches

- main and selected branches will move agx files to git lfs
- oldmain is kept as reference for tags and other branches

## Do the migration - bring all .agx files into LFS

```bash

# Backup main to oldmain for future reference
git switch main
git pull
git branch oldmain
git rev-parse oldmain > /tmp/oldmain-sha
git push origin oldmain

# Fetch all existing LFS objects
git lfs fetch --all origin main feature/f1 feature/f2 <any additional branches>

git lfs migrate import \
  --include='*.agx' \
  --include-ref=refs/heads/main \
  --include-ref=refs/heads/feature/f1 \
  --include-ref=refs/heads/feature/f2 \
  <any additional branches>

# Verify oldmain untouched - fails with 128 and `fatal: bad object`
git diff --exit-code \
  "$(cat /tmp/oldmain-sha)" \
  oldmain

# Upload LFS objects, then publish exactly the rewritten branches.
git lfs push --all origin main feature/f1 feature/f2
git push --force-with-lease origin main:refs/heads/main
git push --force-with-lease origin feature/f1:refs/heads/feature/f1
git push --force-with-lease origin feature/f2:refs/heads/feature/f2
```


## All Developers: update local clones after migration

Finish, commit, or stash uncommitted work first. Save any local commits you need to keep: resetting a branch discards its old branch tip, and the rewritten history cannot be merged directly with the old one.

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

## External developers: Rebase unmigrated branch to new main after migration

Suppose a developer has this history
```
A --- B --- C --- D    oldmain
       \
        E --- F        my-feature
```

Find original branch point and rebase:

```bash
git fetch origin
OLD_BASE=$(git merge-base my-feature oldmain)
git switch my-feature
git rebase --onto main "$OLD_BASE"
```

This produces:

```
A' --- B' --- C' --- D'    main
                     \
                      E' --- F'    my-feature
```
