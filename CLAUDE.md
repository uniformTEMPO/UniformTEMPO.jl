# UniformTEMPO.jl, branch `test/2-scipost`

This branch builds the test suite for the SciPost Codebases submission of UniformTEMPO.jl, testing the code as it stands on this branch. The code was written by physicists; tests and fixes should read that way.

**Resuming a session:** read `closing.md` first; it says where the work stopped and what is pending.

## Scope

**Reading.** Read code only from this branch: its working tree and its own history. Other branches (`main`, `docs/2-scipost`, `feature/*`, every `origin/*`) may hold different implementations or new functions that are out of scope, so they stay unread: no checkout, diff, `git show` or `git log` of them. Outside the repo, read only:
- installed dependency sources under `~/.julia/packages`, read-only
- the session scratchpad, for throwaway scripts and outputs
- the web and literature, for analytic results and published reference values (cite them in the test)
- Claude's memory folder

**Editing.**

| Path | Rule |
|---|---|
| new tests in `test/`, `bug.md` | edit freely |
| assertions already in `test/` (as of `b76a018`) | keep; change or delete only after approval |
| `src/`, `ext/` | only an approved fix (see Failures and bugs) |
| `Project.toml`, test environment, dependencies | only after approval |
| `docs/`, `examples/`, `README.md`, `.github/` | out of scope; ask first |

All fixes, docstrings in `src/` included, are made on this branch: the docs branch is created only after the test suite is complete. Files under `docs/` stay untouched, or are touched minimally.

`CLAUDE.md` is committed, so these rules stay with the branch. `closing.md` and `.claude/` are gitignored: keep them out of commits; scratch work goes to the scratchpad.

## Per-test workflow

Each test has an ID (`T01`, `T02`, ...) from `test_plan.md`, which specifies its setup, reference, checks and tolerances, and lists the known issues set aside (K1, ...) and the open decisions (D1, ...). For each one:

0. **Propose** it before writing any code: a brief overview of what it checks and the suggested implementation (reference, tolerances, any change to `src/` or `Project.toml` it brings, open choices). Wait for the user's go. Scratchpad probes that inform the proposal are fine beforehand.
1. **Write** it as its own file `test/<area>/tNN_<short_name>.jl` holding one `@testset "T03: <title>"`, with its own `using` lines so it runs on its own, and add it to `test/runtests.jl`. Areas (D4 in `test_plan.md`): `unitempo/`, `process_tensors/`, `physics_benchmarks/`, `extensions/`.
2. **Run** that file on its own, then the full suite (see Running tests). Done when both pass and you know the new test's runtime.
3. **On any failure**, stop and follow Failures and bugs.
4. **Present** it for validation: what it checks, the reference value and its source, each tolerance and where it comes from, runtime, result, and any finding. Wait for the user's explicit OK; requested changes send you back to step 2.
5. **Commit** once approved: one commit holding the test plus its approved fixes, `bug.md` entries and documentation. Stage files by explicit path.

Commit message:

~~~
test(T03): <short title>

<1-3 lines: what is checked, against which reference>
Bugs: B02 (fixed)              <- only when bug.md entries were added

Co-Authored-By trailer         <- keep it (user's decision)
~~~

## Writing tests

- **Independent references.** Compare against something the code under test did not produce: closed-form results, `UniformTEMPO.exact_gaussian_influence`, an independent method (a GKSL pseudomode model, exact diagonalisation of a small system), or published values with arXiv/DOI in a comment. A value the package itself produced (regression snapshot) needs approval and a `# regression value` comment.
- **Invariants** (trace preservation, positivity, hermiticity, convergence as Δt or the SVD cutoff shrinks) are the check of choice where no reference value exists.
- **Tolerances.** Every `atol`/`rtol` gets a one-line comment with its origin: SVD cutoff, Trotter error O(Δt²), Krylov tolerance, etc.
- **Randomness.** Seed with `Random.seed!` inside the testset, and choose tolerances so the test passes for any seed, not just the chosen draw.
- **Runtime.** Small systems, short times. Flag any single test above ~60 s when presenting it.
- **Self-contained.** Each testset builds its own inputs and every test file runs standalone; nothing leans on globals from another file.
- **Style.** Physicist-readable Julia matching `src/` and the existing tests: plain arrays and loops, `UniformTEMPO.`-qualified calls for non-exported functions, short comments that give context, a docstring on any helper function. Repeat a few setup lines rather than build helpers, abstractions or test frameworks.

## Failures and bugs

Every failure and every bug is a **finding**: report it, propose a fix, wait for approval. Nothing gets fixed silently.

- A slip in the test you are writing right now (typo, wrong index, wrong call signature): fix it and mention it at step 4. Changing a reference value, loosening a tolerance or dropping an assertion to make a test pass is never a slip; it is a finding.
- Anything else (a bug in `src/` or `ext/`, a wrong docstring, a numerical or physics discrepancy, an infrastructure problem): report before changing anything, with
  - the failing test and a minimal reproduction
  - the origin: `file:line`, what goes wrong and why
  - a suggested fix as a code snippet, and severity minor or major

Log every confirmed finding in `bug.md` at the repo root, fixed or not, in the commit of the test that found it. IDs run `B01`, `B02`, .... The commit hash does not exist yet when the entry is written; the test ID links them (`git log --grep T03`). Length: major at most one page (~50 lines), minor at most a third of a page (~15 lines).

~~~markdown
## B02: <title> (minor | major)
Found in T03 (`test(T03): <title>`). Status: fixed in T03 | open

**Problem.** What goes wrong and why, at `src/unitempo_base.jl:123`:
```julia
<offending snippet>
```
**Fix.** What changed:
```julia
<fixed snippet>
```
~~~

## Git

- Commit on `test/2-scipost` after step-4 approval.
- Ask first, every time: push, opening a pull request, merging, and any history rewrite (amend, rebase, reset).
- Issues and comments on GitHub are posted in the user's name: ask first, and end each one with the same `Co-Authored-By` line as the commits. Never close an issue unless the user asks (issue #3, B03, stays open until it is discussed before merging).
- Issues and comments are short and direct. Every new issue gets a label (`bug`, `question`, `documentation`, ...). Prefer a figure to numbers and tables. `gh` cannot attach images: post with a hidden `<!-- figure: … -->` line where the figure goes, and give the user the absolute path of the PNG to drag in.
- Finish: once every planned test is committed and the full suite passes, ask to push and open a pull request into `main` for code review. Merging goes through that reviewed pull request.

## Running tests

Local Julia is 1.11 (juliaup); the docs CI uses 1.10.

- One file: `julia --project=. test/unitempo/t01_compute_eta.jl`
- Full suite: `julia --project=. test/runtests.jl` (baseline at `b76a018`: 22/22 pass, ~35 s; after T01: 52 pass, 3 broken by design, ~36 s; after T03: 95 pass, 3 broken, ~37 s; after T04: 102 pass, 3 broken, ~38 s; after T05: 128 pass, 3 broken, ~41 s; after T06: 146 pass, 3 broken, ~51 s; after T07: 166 pass, 3 broken, ~53 s; after T08: 187 pass, 3 broken, ~58 s; after T09: 207 pass, 3 broken, ~60–70 s; after T10: 229 pass, 3 broken, ~56 s; after T11: 261 pass, 3 broken, ~61 s; after T12: 278 pass, 3 broken, ~64 s; after T13: 303 pass, 3 broken, ~75 s; after the B03 fix: 306 pass, 0 broken, ~70 s; after T14: 338 pass, 0 broken, ~100 s; after T15: 365 pass, 0 broken, ~107 s; after T16: 373 pass, 0 broken, ~106 s; after T17: 386 pass, 0 broken, ~104 s; after T22: 394 pass, 0 broken, ~113 s; after T21: 411 pass, 3 broken (B24, issue #10), ~166 s; after the B24 fix: 414 pass, 0 broken, ~157 s; after T24: 443 pass, 4 broken (B25, issue #12), ~171 s; after T26: quick run 443 pass, 4 broken, ~171 s (T26 skipped), `Pkg.test()` 466 pass, 5 broken (B25 ×4, B29), ~259 s; after T27: quick run 443 pass, 4 broken, ~174 s (T26, T27 skipped), `Pkg.test()` 474 pass, 5 broken, ~254 s; after D5: quick run unchanged, ~179 s; after T18: quick run 457 pass, 4 broken, ~184 s; after T19: 466/4, ~187 s; after T20 (B33, B34 fixed): 480/4, ~195 s; after T23: 487/4, ~202 s; after T25: 496 pass, 4 broken (B25), ~197 s; `Pkg.test()` 527 pass, 5 broken (B25 ×4, B29), ~310 s; after the cleanup (old files retired, T28, T29): quick 490 pass, 4 broken, ~199 s, `Pkg.test()` 521 pass, 5 broken, ~293 s)
- `Pkg.test()` works since T01 (B04). Its first run precompiles the test sandbox (about 4 min); later runs reuse it.
- Extension tests (`test/extensions/`, from T26) need their weak dependency (ITensors, OrdinaryDiffEq), which only the test target installs: they run under `Pkg.test()`, and `julia --project=. test/runtests.jl` skips them with a note. Never install them in the global environment (keep the package light). To run one on its own, use a scratch environment in the scratchpad (`Pkg.develop(path=repo)`, `Pkg.add("ITensors")`, offline).
