# DFT $\Delta$-Learning

## Installation

First, clone the repository:

```bash
git clone https://gitlab.ethz.ch/yuanyi/dft-delta-learning.git
cd dft-delta-learning
```

This project uses `uv` for dependency management. **Make sure to have it installed.** See the [uv documentation](https://docs.astral.sh/uv/getting-started/installation/) for installation instructions depending on your system.

When `uv` has been successfully installed, you can create a virtual environment and install the dependencies by running the following command in the project root directory:

```bash
uv sync
```

From there on all python scripts can be run using `uv run` followed by the script name, e.g. `uv run python scripts/process_data.py`. You can also start a Jupyter notebook server using `uv run --with jupyter jupyter lab` and open the notebooks in the `notebooks/` directory.

If you need to add any new dependencies, this can be done using `uv add <package-name>`. Please use this **instead of** `pip install <package-name>` to ensure that the environment is properly updated.

## Dataset Setup
The raw datasets can be found here [https://doi.org/10.11583/DTU.c.6185986](https://doi.org/10.11583/DTU.c.6185986) at the bottom of the page. If you want to reproduce the experiments from the raw data, you can download all the relevant files with the following commands. **Note that these files contain additional logs and are therefore way larger then the cleaned datasets**.

```bash
curl -OL https://data.dtu.dk/ndownloader/files/42494559 --output-dir raw_data
curl -OL https://data.dtu.dk/ndownloader/files/37337677 --output-dir raw_data
curl -OL https://data.dtu.dk/ndownloader/files/42444129 --output-dir raw_data
curl -OL https://data.dtu.dk/ndownloader/files/42441345 --output-dir raw_data
curl -OL https://data.dtu.dk/ndownloader/files/42443925 --output-dir raw_data
curl -OL https://data.dtu.dk/ndownloader/files/42444300 --output-dir raw_data
curl -OL https://data.dtu.dk/ndownloader/files/36907921 --output-dir raw_data
curl -OL https://data.dtu.dk/ndownloader/files/35143624 --output-dir raw_data
```

After all the data has been downloaded, execute
```bash
uv run python scripts/process_data.py
```
to create the cleaned and pre-processed datasets in the `data/` directory.

The cleaned datasets are also provided here **#TODO: add link** and can be downloaded directly into the `data/` directory using the following command:

```bash
#TODO: add command
```


## Development
We are using pre-commit to ensure code quality and consistency. To set up the pre-commit hooks, run the following command in the project root directory:

```bash
pre-commit install
```

**Make sure to run this command before making your first commit.** After running this command, the pre-commit hooks will automatically run before each commit, checking for code quality issues and formatting your code according to the defined standards.

### Collaboration
If you want to add new features or make changes **please always create a new branch** using the following command:

```bash
git -switch -c <branch-name>
# e.g. git switch -c add-tree-regressor
```

Any changes you make on this branch will be isolated from the main repository and ensure that we do not accidentally break our code.

When you are done with your changes, you can **create a merge request to merge your branch into the main branch**. This allows us to review your changes and ensure that they meet our quality standards before merging them into the main codebase.