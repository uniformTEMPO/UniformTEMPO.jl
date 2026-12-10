# UniformTEMPO.jl, branch `feature/1-convergence`

This branch adds convergence routines (issue #1): an observable computed over a grid of Trotter steps × SVD tolerances, with `max_rank` as the memory guard, results saved atomically, resumable runs and optional saved process tensors. The first implementation is in `src/convergence/convergence.jl` and `examples/convergence_test.jl`, plus a `verbose` keyword in `uniTEMPO`. The work here is to define the first principles of the convergence routines, design them on those principles, implement and test them, and finalize them for a merge into `main`. The existing code is an early, non-binding starting point: it may be obsolete, so the design does not follow it by default.

`convergence_plan.md` is the specification: principles (P1, ...), decisions (D1, ...), design, findings (CB01, ...) and the implementation steps (S1, ...). Keep it up to date as decisions are taken. The code was written by physicists; changes and tests should read that way.

**Resuming a session:** read `.claude/closing-convergence.md` first; it says where the work stopped and what is pending. (`closing.md` at the root is the handoff of `test/2-scipost`.)

## Scope

**Reading.** This branch's working tree and its own history. `main` and `test/2-scipost` read-only, and only to plan the integration: what they change in the files this branch touches (`src/unitempo_base.jl`, `Project.toml`, `src/UniformTEMPO.jl`, `test/`). Other branches (`docs/2-scipost`, other `feature/*`, `scipost-examples`) stay unread. Outside the repo, read only:
- installed dependency sources under `~/.julia/packages`, read-only
- the session scratchpad, for throwaway scripts and outputs
- the web and literature
- Claude's memory folder

**Editing.**

| Path | Rule |
|---|---|
| `src/convergence/`, `examples/convergence_test.jl` | the feature: change after the user's go on a proposal |
| new tests of the convergence module, `convergence_plan.md` | edit freely |
| other `src/`, `ext/` | only an approved fix (see Findings) |
| `Project.toml`, test environment, dependencies (`Pkg.resolve` included) | only after approval |
| `docs/`, `README.md`, `.github/`, other `examples/` | out of scope; ask first |

`CLAUDE.md` is committed, so these rules stay with the branch. `closing.md`, `CLAUDE.local.md` and `.claude/` stay local: keep them out of commits; scratch work goes to the scratchpad.

## Workflow

Work goes in the steps S1, S2, ... of `convergence_plan.md` §8. For each one:

0. **Propose** it before writing code: what changes and why, the suggested implementation, any change to the API, the file format, other `src/` files or `Project.toml`, and the open choices. Wait for the user's go. Scratchpad probes that inform the proposal are fine beforehand.
1. **Implement** it.
2. **Run** the convergence tests, then the full suite. Done when both pass and you know the runtime. Runs write files: use `mktempdir()`, never the repo or `pwd()`.
3. **On any failure**, stop and follow Findings.
4. **Present** it for validation: what changed, how it was checked, runtime, result, and any finding. Wait for the user's explicit OK; requested changes send you back to step 2.
5. **Commit** once approved: one commit per step, holding its code, its fixes, its `convergence_plan.md` updates and its documentation. Stage files by explicit path.

Commit message:

~~~
feat(S2): <short title>              <- fix(S1), test(S6), docs(S5), ...: the step ID links commit and plan

<1-3 lines: what changed and why>
Findings: CB03 (fixed)              <- only when findings were added

Co-Authored-By trailer               <- keep it (user's decision)
~~~

## Design notes

- The saved file format (JLD2 keys, metadata fields, folder layout) is an interface: old runs must stay readable. Settle it before the merge, and flag any change after it.
- Follow the conventions of the rest of the package (argument order of `uniTEMPO`, keyword `h_s`, docstring style). Write χ for the bond dimension.
- Keep the package light: a new dependency needs approval; prefer stdlibs.

## Code style

Write the module the way `src/` is written: physicist-readable code that reads top to bottom. The first `convergence.jl` (underscore helpers, closures carrying state, metadata `Dict`s, path modes) is the style to avoid.

- Short functions (about 20 lines, at most ~60), straight-line code, plain loops.
- Variants are methods of the same function (multiple dispatch), not flags or mode symbols.
- Typed signatures (`s::AbstractMatrix{<:Number}`), keywords with defaults; input checks with `@assert cond "message"`.
- Unexported helpers have plain names (`compute_cell`, not `_compute_cell`) and a docstring.
- Docstrings: signature line, a paragraph, then `# Arguments`, `# Keyword Arguments`, `# Example` as needed. String literals: Unicode, no LaTeX.
- Short comments that say what a block does. Unicode for physics symbols (`ρ_0`, `η`), snake_case otherwise.
- No closures that carry state, no callbacks, no abstract types, no generic storage layer. The only `Dict`s are the user's `model` and the provenance.
- One function writes `run.jld2`; the main loop shows the order over Δt (`j`) and `tol` (`k`) and the steps of a cell (`convergence_plan.md` §4.5).
- Progress with ProgressMeter in its simple form, as elsewhere in `src/`.
- Size: the whole module about 300 lines with docstrings. A step that grows well beyond its share is a finding to raise, not to absorb.

## Tests

- Small grids (2×2, 3×2), a cheap bath (an exponential bcf), and a `max_rank` small enough to force an abandoned row; seconds, not minutes.
- Independent references: grid values equal direct `uniTEMPO` + `value_func` calls; a resumed run equals an uninterrupted one; `convergence_from_process_tensors` reproduces the stored values; the error checks of `_resolve_paths` fire.
- Every `atol`/`rtol` gets a one-line comment with its origin. Seed randomness with `Random.seed!` inside the testset.
- Each test file runs standalone, with its own `using` lines. Physicist-readable Julia matching `src/`: plain arrays and loops, `UniformTEMPO.`-qualified calls for non-exported functions, a docstring on any helper, no test frameworks.

## Findings

Every failure and every bug is a **finding**: report it, propose a fix, wait for approval. Nothing gets fixed silently.

- A slip in code being written right now (typo, wrong index, wrong call signature): fix it and mention it at step 4. Changing a reference value, loosening a tolerance or dropping an assertion is never a slip; it is a finding.
- Anything else: report before changing anything, with a minimal reproduction, the origin (`file:line`, what goes wrong and why), a suggested fix as a code snippet, and severity minor or major.
- Log every confirmed finding in `convergence_plan.md` §6 (IDs `CB01`, `CB02`, ...; separate from the `B` numbers of `bug.md` on `test/2-scipost`), fixed or not, in the commit of the step that found it: problem with `file:line`, fix, status.
- Code outside the convergence module (`src/unitempo_base.jl`, ...) may already be fixed or reported on `test/2-scipost` (its `bug.md`, the open issues): check before reporting.

## Git

- Commit on `feature/1-convergence` after approval.
- Ask first, every time: push, opening a pull request, merging, and any history rewrite (amend, rebase, reset).
- Issues and comments on GitHub are posted in the user's name: ask first, and end each one with the same `Co-Authored-By` line as the commits. Never close an issue unless the user asks. Issue #1 tracks this branch.
- Issues and comments are short and direct. Every new issue gets a label (`bug`, `question`, `documentation`, ...). Prefer a figure to numbers and tables. `gh` cannot attach images: post with a hidden `<!-- figure: … -->` line where the figure goes, and give the user the absolute path of the PNG to drag in.
- Push: `git -c credential.helper= -c credential.helper='!gh auth git-credential' push origin feature/1-convergence`.

## Running

Local Julia is 1.11 (juliaup), 1.12 as `+release`; the docs CI uses 1.10.

- `Manifest.toml` is gitignored, so it follows every branch switch. This branch's Manifest is resolved (offline) with JLD2. The Manifest of `test/2-scipost` is kept at `.claude/Manifest.test-2-scipost.toml`: copy it back when switching to that branch.
- Full suite: `julia --project=. test/runtests.jl`.
- Julia 1.11.7 and 1.12.0 have LinearAlgebra.jl #1803 (B28 on `test/2-scipost`): the matrix `log` is wrong at random above 64 × 64. Keep χ·s_dim² ≤ 64 wherever `log(q)` is taken.
