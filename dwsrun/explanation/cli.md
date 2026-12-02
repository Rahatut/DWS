`dwsrun/cli.py` is the **command-line interface** (`python -m dwsrun ...`) that exposes the entire evaluation lifecycle through five sequential subcommands—from inspecting parameters and dry-running costs to executing sharded sweeps and generating final reports.

### Shared Setup (`_setup`)

For commands that operate on an experiment configuration (`plan`, `show`, `run`), `_setup(path)` loads the YAML file (`load_config`), expands it into valid `Variant` objects (`build_plan`), loads the dataset JSONL (`dataset.load_rows`), and applies the deterministic `select` filters (`spec_regex`, `per_spec`, `instance_ids`) using `seed`.

### The Five Subcommands

| Command | Arguments | What It Does |
| --- | --- | --- |
| **`axes`** | *(none)* | Calls `config.catalog()` to print all 25 available `view.*`, `prompt.*`, `decode.*`, and `scope` knobs, their valid options, and the total combinatorial space. |
| **`plan`** | `CONFIG` | Dry-runs `build_plan` and `runner.estimate` without loading any models. Prints each valid condition's index, prompt count, approximate input token budget, and label—alongside totals and the first 10 `skipped` invalid combinations. |
| **`show`** | `CONFIG` `[--variant N]` `[--probe M]` | Builds and prints the exact prompt (either formatted `[role]` chat messages plus any `prefill`, or raw completion text) and its `gold` answer for a single `(variant, probe)` pair so you can inspect prompt templates before spending compute. |
| **`run`** | `CONFIG --out DIR` `[--shard i/n]` `[--max-prompts K]` `[--chunk C]` | Executes `runner.run_plan` and prints a JSON summary (`lines_written`, `variants`). Supports resumable append-only execution, `--max-prompts` for quick pilot caps, and `--shard i/n` (e.g., `0/4` through `3/4`) to split variants across parallel workers. |
| **`analyze`** | `DIR` | Calls `analyze.analyze(out_dir)` on a completed output directory to aggregate `results.shard*.jsonl` into summary tables, error-category breakdowns, and CSV exports. |

### Typical Workflow

A standard experiment moves straight down the CLI subcommands:

1. `python -m dwsrun plan configs/eval_slm_sweep.yaml` — verify condition count and token cost.
2. `python -m dwsrun show configs/eval_slm_sweep.yaml --variant 0 --probe 0` — sanity-check the rendered prompt.
3. `python -m dwsrun run configs/eval_slm_sweep.yaml --out runs/sweep1` — run (and resume if interrupted).
4. `python -m dwsrun analyze runs/sweep1` — generate metrics and CSV reports.