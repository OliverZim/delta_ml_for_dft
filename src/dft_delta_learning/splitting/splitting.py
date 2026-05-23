"""Cluster-aware train/val/test splitting."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.model_selection import GroupShuffleSplit


def cluster_aware_split(
    df: pd.DataFrame,
    holdout_cluster_min_size: int = 1000,
    test_size: float = 0.10,
    val_size: float = 0.10,
    random_state: int = 42,
) -> tuple[NDArray[np.int_], NDArray[np.int_], NDArray[np.int_], NDArray[np.int_]]:
    """Perform cluster-aware train/val/test splitting.

    Small clusters (below ``holdout_cluster_min_size`` molecules) are
    isolated as a holdout set — they are too rare to reliably evaluate
    generalization.  The remaining data is split with
    :class:`~sklearn.model_selection.GroupShuffleSplit` so that no
    cluster appears in more than one split.

    Args:
        df: DataFrame containing a ``cluster_id`` column.
        holdout_cluster_min_size: Minimum cluster size (in molecules) to
            be eligible for train/val/test.  Clusters below this
            threshold go to the holdout set.  Defaults to 1000.
        test_size: Fraction of the **non-holdout** data used for the
            final test set.  Defaults to 0.10.
        val_size: Fraction of the **non-holdout** data used for the
            validation set.  Defaults to 0.10.
        random_state: Random seed for reproducibility.  Defaults to 42.

    Returns:
        Tuple ``(holdout_indices, train_indices, val_indices,
        test_indices)``, each a 1-D numpy array of integer indices into
        ``df``.

    """
    df = df.reset_index(drop=False)  # preserve original index as "index" column
    cluster_id = df["cluster_id"]

    # Step 1: Identify small clusters -> holdout
    cluster_counts = cluster_id.value_counts()
    small_clusters = cluster_counts[
        cluster_counts < holdout_cluster_min_size
    ].index.tolist()
    holdout_mask = cluster_id.isin(small_clusters).to_numpy()

    holdout_indices = df.loc[holdout_mask, "index"].to_numpy(dtype=np.intp)
    df_remaining = df.loc[~holdout_mask].reset_index(drop=True)

    # Step 2: First split — train vs combined val+test
    gss1 = GroupShuffleSplit(
        n_splits=1,
        test_size=val_size + test_size,
        random_state=random_state,
    )
    train_pos, temp_pos = next(
        gss1.split(X=df_remaining, groups=df_remaining["cluster_id"])
    )

    # Step 3: Second split — val vs test
    temp_df = df_remaining.iloc[temp_pos]
    gss2 = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size / (val_size + test_size),
        random_state=random_state,
    )
    val_pos, test_pos = next(gss2.split(X=temp_df, groups=temp_df["cluster_id"]))

    train_indices = df_remaining.iloc[train_pos]["index"].to_numpy(dtype=np.intp)
    val_indices = temp_df.iloc[val_pos]["index"].to_numpy(dtype=np.intp)
    test_indices = temp_df.iloc[test_pos]["index"].to_numpy(dtype=np.intp)

    return (holdout_indices, train_indices, val_indices, test_indices)
