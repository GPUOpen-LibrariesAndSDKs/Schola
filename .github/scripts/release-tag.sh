#!/usr/bin/env bash
# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
#
# Checks a release tag for .github/workflows/release.yml.
#
#   release-tag.sh <repository> <tag> <commit>
#
# Fails unless <tag> is a Godot release name (godot-v<major>.<minor>.<patch>), no
# branch has the same name, and the tag is either absent or already points to
# <commit>. Prints "absent" or "present". Uses only the tags and branches APIs,
# so a tag is never confused with a branch or a commit SHA. Needs GH_TOKEN.
set -euo pipefail

repository=$1
tag=$2
commit=$3

if [[ ! "$tag" =~ ^godot-v[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  echo "Invalid release tag '$tag'. Use godot-v<major>.<minor>.<patch>, such as godot-v1.0.0." >&2
  exit 1
fi

if gh api "repos/$repository/branches/$tag" --silent 2>/dev/null; then
  echo "A branch is named '$tag'. Choose a tag that is not also a branch name." >&2
  exit 1
fi

# git/ref matches the exact ref; git/matching-refs would also match prefixes.
if ! ref=$(gh api "repos/$repository/git/ref/tags/$tag" --jq '.object.type + " " + .object.sha' 2>/dev/null); then
  echo absent
  exit 0
fi
read -r type sha <<< "$ref"
# An annotated tag points to a tag object; follow it to the commit.
while [[ "$type" == tag ]]; do
  read -r type sha <<< "$(gh api "repos/$repository/git/tags/$sha" --jq '.object.type + " " + .object.sha')"
done
if [[ "$type" != commit || "$sha" != "$commit" ]]; then
  echo "Tag '$tag' already points to $type $sha, not $commit. Publish a new tag instead of moving this one." >&2
  exit 1
fi
echo present
