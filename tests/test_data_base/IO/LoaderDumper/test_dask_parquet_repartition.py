"""Round-trip coverage for Dask partition reduction in the Parquet dumper."""

import dask.dataframe
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from data_base.IO.LoaderDumper import dask_to_parquet


@pytest.mark.parametrize("known_divisions", [True, False])
@pytest.mark.parametrize(("npartitions", "should_reduce"), [(11, False), (30, True)])
def test_parquet_partition_reduction(tmp_path, known_divisions, npartitions, should_reduce):
    frame = pd.DataFrame({"value": range(npartitions)})
    source = dask.dataframe.from_pandas(frame, npartitions=npartitions)
    if not known_divisions:
        source = source.clear_divisions()

    dask_to_parquet.dump(source, tmp_path, repartition=11)

    restored = dask_to_parquet.Loader(frame.iloc[:0]).get(tmp_path)
    assert restored.npartitions == (11 if should_reduce else source.npartitions)
    assert restored.known_divisions == known_divisions
    if known_divisions:
        assert restored.divisions[0] == source.divisions[0]
        assert restored.divisions[-1] == source.divisions[-1]
    assert_frame_equal(restored.compute(), frame)
