# Agent Instructions: dft-delta-learning

This file contains high-signal, repo-specific context to help agents avoid mistakes.

## Project Alignment & Documentation (`PROJECT.md`)
- **Single Source of Truth:** Always read `PROJECT.md` to understand the scope, research questions, and active methods. Ensure your actions align with these goals.
- **Documenting Experiments:** When you run new experiments or make significant changes, you MUST update `PROJECT.md`. In the Results section, refer to the specific experiment directory (in `experiments/`) containing the config/results, provide a quick summary, and list any interesting findings.
- **Keeping Documentation Up-to-Date:** When adding or removing models, featurizers, or significant pipeline functionality, you MUST update the `Methods` and `Codebase Structure & Design Decisions` sections in `PROJECT.md` so that the available options are accurately documented.
  - **Scalable Kernel Methods:** When implementing new scalable kernel approximation methods (e.g., Nyström, Random Fourier Features), document their use cases in `PROJECT.md`. Ensure configurations are added to `pipeline/models.py` and builders in `pipeline/factory.py`.
  - **Nested CV with Scaffold Splitting:** When implementing nested cross-validation for model selection, document the splitting logic (e.g., BitBirch clustering) and output schema in `PROJECT.md`. Add configurations to `config/nested_cv_*example.json` and runners in `training/nested_cv.py`.
  - **Precomputed Feature Caching:** The nested CV module pre-computes molecular features once per unique featurizer config and caches them to temporary parquet files. This avoids redundant DScribe computation across CV splits.

## Literature Processing
- **Reading PDFs:** Agents cannot natively read PDFs. Relevant research papers are located in the `literature/` directory.
- **Conversion:** `markitdown` is installed as a development dependency. To read a PDF, convert it to markdown on-the-fly using bash. Example: `uv run markitdown literature/some_paper.pdf > temp.md` (or simply capture the stdout). Do not commit generated markdown versions of papers unless explicitly asked.

## Dependency Management & Execution
- **Tool**: This project uses `uv` exclusively. Do **not** use `pip`.
- **Install**: Run `uv sync` to set up the environment.
- **Add Packages**: Use `uv add <package-name>` (or `--dev` for dev dependencies).
- **Run Scripts**: Always use `uv run python <path_to_script>`.
- **Jupyter**: Run `uv run --with jupyter jupyter lab` to start notebooks.

## Formatting, Linting & Typechecking
Code quality is enforced strictly via `pre-commit`. Do not bypass these checks.
- **Format**: `uvx ruff format src`
- **Lint**: `uvx ruff check --fix src`
- **Typecheck**: `uvx ty check src/`
- *Note:* Notebooks (`*.ipynb`) are globally excluded from `ruff` and `ty` checks via `pyproject.toml`.

## Git Workflow
- **Branching**: Direct commits to the main branch are prohibited. Always create a new branch: `git switch -c <branch-name>`.
- **Pre-commit**: You must run `pre-commit install` before making any commits so hooks automatically check your code.

## Architecture & Quirks
- **Data Directories**:
  - `raw_data/`: Download datasets here.
  - `data/`: Processed data artifacts (parquet, db, json).
  - `experiments/`: Experiment run outputs.
- **Testing**: There are currently no automated test suites (e.g., `pytest`) in this repository. When generating tests, make sure to add the necessary testing frameworks first.
- **Interaction Workflow**:
  - **Plan Mode**: For complex tasks, agents will provide a detailed implementation plan before executing changes. Always review and approve the plan before proceeding.
  - **Validation**: Agents will verify changes using linting (`ruff`), formatting (`ruff format`), and type checking (`ty check`) before considering tasks complete.
- **Molecular Features are Pure Functions**: Coulomb matrix descriptors depend only on molecular geometry, not on training statistics. This means features can be safely pre-computed on the full dataset without data leakage.
- **Pipeline Memory Removed**: The codebase previously used `joblib.Memory` for pipeline caching. This has been replaced with explicit pre-computed feature caching via `PrecomputedFeatureSelector` and temporary parquet files.
