import argparse
import os
import shutil
import typing

import anndata
import numpy
import pandas
import pyarrow
import pyarrow.parquet
import scipy.sparse
import tqdm

import notebook_pdf
import step00

region_pattern = r"^(?P<Chromosome>.+)_(?P<Start>\d+)_(?P<End>\d+)$"
schema = pyarrow.schema(fields=[pyarrow.field(name="Sample", type=pyarrow.string()), pyarrow.field(name="Chromosome", type=pyarrow.string()), pyarrow.field(name="Start", type=pyarrow.int32()), pyarrow.field(name="End", type=pyarrow.int32()), pyarrow.field(name="Beta", type=pyarrow.float64()), pyarrow.field(name="Depth", type=pyarrow.int32())])
writer_options = {"compression": "zstd", "use_dictionary": ["Sample", "Chromosome", "Beta"], "column_encoding": {"Start": "DELTA_BINARY_PACKED", "End": "DELTA_BINARY_PACKED", "Depth": "DELTA_BINARY_PACKED"}, "write_statistics": True}


def directory_size(path: str) -> int:
    return sum(os.path.getsize(filename=f"{root}/{name}") for root, _, names in os.walk(top=path) for name in names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("input", help="Input H5AD file from Step 01 (cells x regions, methylation in percent, NaN if not covered)", type=str)
    parser.add_argument("output", help="Output Parquet dataset directory (.parquet)", type=str)

    args = parser.parse_args()

    step00.check_suffix(filename=args.input, suffixes={".h5ad"})
    step00.check_suffix(filename=args.output, suffixes={".parquet"})
    assert (not os.path.isfile(path=args.output)), f"{args.output} is a file, not a directory!!"

    notebook = notebook_pdf.Notebook(title="Region methylation per cell", script=__file__, packages=("anndata", "numpy", "pandas", "pyarrow"))

    with notebook.cell(title="Read H5AD"):
        input_data = anndata.read_h5ad(filename=args.input)
        print(input_data)
        assert (not scipy.sparse.issparse(x=input_data.X)), "X must be dense: uncovered regions are expected as NaN!!"
        assert (step00.sample_column in input_data.obs.columns), f"{step00.sample_column} is not in obs!!"
        assert (not input_data.obs_names.duplicated().any()), "Duplicated cells!!"

        regions = input_data.var_names.to_series().str.extract(pat=region_pattern)
        assert (not regions.isna().any(axis=None)), f"Region names not matching {region_pattern}: {regions.loc[regions.isna().any(axis=1)].index[:5].tolist()}!!"
        chromosomes = regions["Chromosome"].to_numpy()
        starts = regions["Start"].astype(dtype=numpy.int64).to_numpy()
        ends = regions["End"].astype(dtype=numpy.int64).to_numpy()
        assert (starts < ends).all() and (ends <= numpy.iinfo(int_type=numpy.int32).max).all(), "Invalid region coordinates!!"

        order = numpy.asarray(a=sorted(range(input_data.n_vars), key=lambda index: (step00.chromosome_order(chromosome=chromosomes[index]), starts[index], ends[index])), dtype=numpy.int64)
        chromosome_codes = pandas.Categorical(values=chromosomes[order])
        starts = starts[order].astype(dtype=numpy.int32)
        ends = ends[order].astype(dtype=numpy.int32)
        matrix = numpy.asarray(a=input_data.X)[:, order]
        print("Value range:", float(numpy.nanmin(a=matrix)), float(numpy.nanmax(a=matrix)), "/ dtype:", matrix.dtype)
        assert (numpy.nanmin(a=matrix) >= 0) and (numpy.nanmax(a=matrix) <= 100), "Values must be methylation percentages in [0, 100]!!"

        samples = input_data.obs_names.to_numpy()
        individuals = input_data.obs[step00.sample_column].astype(dtype=str).to_numpy()
        individual_list = list(dict.fromkeys(individuals))
        print("Cells:", len(samples), "/ Regions:", len(order), "/ Individuals:", {individual: int((individuals == individual).sum()) for individual in individual_list})

    with notebook.cell(title="Write Parquet dataset", note=f"One row per covered (non-NaN) cell-region pair. Columns: Sample (cell name), Chromosome, Start and End (numbers taken as written in the region name, chr_start_end; no coordinate conversion), Beta (value / 100, float64), Depth (null: the input has no read or CpG counts). The schema and encodings are the same as for the ALLC-based dataset. The dataset is partitioned by individual ({step00.sample_column}=<name>/part-0.parquet); reading the directory adds {step00.sample_column} as a column. Each cell is one row group. Regions are sorted by chromosome, Start and End; cells follow obs order within each individual."):
        partial = f"{args.output}.partial"
        if os.path.isdir(s=partial):
            shutil.rmtree(path=partial)

        summary_rows: typing.List[typing.Dict[str, typing.Any]] = list()
        writer: typing.Optional[pyarrow.parquet.ParquetWriter] = None
        try:
            for individual in tqdm.tqdm(iterable=individual_list, postfix=step00.main_file()):
                partition = f"{partial}/{step00.sample_column}={individual}"
                os.makedirs(name=partition)
                writer = pyarrow.parquet.ParquetWriter(where=f"{partition}/part-0.parquet", schema=schema, **writer_options)
                for row in tqdm.tqdm(iterable=numpy.flatnonzero(a=(individuals == individual)), leave=False, postfix=step00.main_file()):
                    covered = ~numpy.isnan(matrix[row])
                    n_rows = int(covered.sum())
                    beta = matrix[row, covered].astype(dtype=numpy.float64) / 100.0
                    if n_rows > 0:
                        output_data = pandas.DataFrame(data={"Sample": pandas.Categorical.from_codes(codes=numpy.zeros(shape=n_rows, dtype=numpy.int8), categories=[samples[row]]), "Chromosome": pandas.Categorical.from_codes(codes=chromosome_codes.codes[covered], categories=chromosome_codes.categories), "Start": starts[covered], "End": ends[covered], "Beta": beta, "Depth": pandas.arrays.IntegerArray(values=numpy.zeros(shape=n_rows, dtype=numpy.int32), mask=numpy.ones(shape=n_rows, dtype=bool))})
                        writer.write_table(table=pyarrow.Table.from_pandas(df=output_data, preserve_index=False).cast(target_schema=schema), row_group_size=n_rows)
                    summary_rows.append({"Sample": samples[row], step00.sample_column: individual, "rows": n_rows, "mean_beta": float(beta.mean()) if n_rows else numpy.nan})
                writer.close()
                writer = None
        finally:
            if writer is not None:
                writer.close()

        if os.path.isdir(s=args.output):
            shutil.rmtree(path=args.output)
        os.replace(src=partial, dst=args.output)

        summary_data = pandas.DataFrame(data=summary_rows)
        print("Rows written:", int(summary_data["rows"].sum()), "/ Cells without covered regions:", int((summary_data["rows"] == 0).sum()))
        print("Output size (GiB):", round(number=directory_size(path=args.output) / 1024 ** 3, ndigits=3))

    with notebook.cell(title="Check Parquet files"):
        assert (summary_data["rows"].sum() == int((~numpy.isnan(matrix)).sum())), "Total rows differ from covered values!!"
        for individual in individual_list:
            metadata = pyarrow.parquet.ParquetFile(source=f"{args.output}/{step00.sample_column}={individual}/part-0.parquet").metadata
            expected = summary_data.loc[(summary_data[step00.sample_column] == individual)]
            assert (metadata.num_rows == expected["rows"].sum()), f"{individual}: row count differs!!"
            assert (metadata.num_row_groups == (expected["rows"] > 0).sum()), f"{individual}: row group count differs!!"
            print(individual, "rows:", metadata.num_rows, "/ row groups (cells):", metadata.num_row_groups)

    with notebook.cell(title="Summary per individual", note="Per-cell statistics of the rows written; mean_beta is the unweighted mean of region Beta values in a cell, the same quantity as mean_methylation / 100 in Step 02."):
        print(summary_data.groupby(by=step00.sample_column, sort=False)[["rows", "mean_beta"]].describe().T)

    with notebook.cell(title="Read back with pandas"):
        print(pandas.read_parquet(path=args.output, filters=[("Sample", "==", samples[0])]).head(n=10))

    notebook.write_pdf(path=args.output)
