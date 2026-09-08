# Exact dirty nested submodule patches — 2026-09-08

These patches were generated from `git diff --binary --full-index HEAD --`
without modifying either original repository. Both passed
`git apply --reverse --check` against their original dirty worktrees;
that was a read-only consistency check, not an applied change.

| Patch | Original repository / base commit | Tracked modifications |
| --- | --- | --- |
| `livox-SDK2-working-tree.patch` | `/home/jykd/unitree_g1_vibes/livox-SDK2`, `6a940156dd7151c3ab6a52442d86bc83613bd11b` | Six CMake/C++ files |
| `unitree_sdk2_python-working-tree.patch` | `/home/jykd/unitree_g1_vibes/unitree_sdk2_python`, `bc6cf6d823dcc3a938d1c8a8d5ac9a762954838b` | Two G1 locomotion API/client files |

Original remotes:

- `https://github.com/Livox-SDK/Livox-SDK2.git`
- `https://github.com/Sentdex/unitree_sdk2_python.git`

SHA-256:

- Livox patch: `7e45e0f28f95e7e3931cd1a0045a5613e008fa7f5242b0d7c568afdddea1a5a8`
- Python SDK patch: `6168a92c1c6b3d9ad3c2784f08e06da740922bde19c35b97ef4d3ba5cd507c7a`

The untracked Livox `build_system_spdlog_20260729/` directory is generated
and not included. Parent-repository gitlinks alone do not preserve these
dirty source changes. Include the patches with the source backup or preserve
them in separately reviewed fork commits; do not silently drop them.

These are specifically the nested checkouts beneath `unitree_g1_vibes`,
not a statement that every similarly named SDK elsewhere under the home
directory has the same source. Restore only in a separate checkout at the
recorded base and review/check the patch before applying it. No patch was
applied and no live checkout was reset during this task.

