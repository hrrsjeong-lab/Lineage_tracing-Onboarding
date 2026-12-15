import argparse
import glob
import multiprocessing
import os
import re
import shutil
import typing

import numpy
import pandas
import pyarrow
import pyarrow.parquet
import tqdm

import notebook_pdf
import step00

allc_columns = ["chromosome", "position", "strand", "context", "mc", "cov", "methylated"]
schema = pyarrow.schema(fields=[pyarrow.field(name="Sample", type=pyarrow.string()), pyarrow.field(name="Chromosome", type=pyarrow.string()), pyarrow.field(name="Start", type=pyarrow.int32()), pyarrow.field(name="End", type=pyarrow.int32()), pyarrow.field(name="Beta", type=pyarrow.float64()), pyarrow.field(name="Depth", type=pyarrow.int32())])
writer_options = {"compression": "zstd", "use_dictionary": ["Sample", "Chromosome", "Beta"], "column_encoding": {"Start": "DELTA_BINARY_PACKED", "End": "DELTA_BINARY_PACKED", "Depth": "DELTA_BINARY_PACKED"}, "write_statistics": True}


def cell_name(filename: str) -> str:
    return re.sub(pattern=r"\.allc\..*$", repl="", string=os.path.basename(p=filename))


def convert_cell(filename: str) -> typing.Tuple[pyarrow.Table, typing.Dict[str, typing.Any]]:
    data = pandas.read_csv(filepath_or_buffer=filename, sep="\t", header=None, names=allc_columns, usecols=["chromosome", "position", "context", "mc", "cov"], dtype={"chromosome": str, "position": numpy.int64, "context": str, "mc": numpy.int64, "cov": numpy.int64})
    is_cg = data["context"].str.startswith(pat="CG").to_numpy()
    data = data.loc[is_cg]
    position = data["position"].to_numpy()
    mc = data["mc"].to_numpy()
    cov = data["cov"].to_numpy()
    assert ((cov > 0) & (mc >= 0) & (mc <= cov)).all(), f"{filename}: invalid mc or cov!!"
    assert ((position > 0) & (position <= numpy.iinfo(int_type=numpy.int32).max)).all(), f"{filename}: position out of int32 range!!"

    sample = cell_name(filename=filename)
    output_data = pandas.DataFrame(data={"Sample": pandas.Categorical.from_codes(codes=numpy.zeros(shape=len(data), dtype=numpy.int8), categories=[sample]), "Chromosome": pandas.Categorical(values=data["chromosome"]), "Start": (position - 1).astype(dtype=numpy.int32), "End": position.astype(dtype=numpy.int32), "Beta": mc / cov, "Depth": cov.astype(dtype=numpy.int32)})
    summary = {"Sample": sample, "rows": len(output_data), "mc": int(mc.sum()), "depth": int(cov.sum()), "non_cg_rows": int((~is_cg).sum())}
    return pyarrow.Table.from_pandas(df=output_data, preserve_index=False), summary


def directory_size(path: str) -> int:
    return sum(os.path.getsize(filename=f"{root}/{name}") for root, _, names in os.walk(top=path) for name in names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("input", help="Input directories with per-cell ALLC files (one directory per individual)", type=str, nargs="+")
    parser.add_argument("output", help="Output Parquet dataset directory (.parquet)", type=str)
    parser.add_argument("--names", help="Individual (mouse) names in the same order as input", type=str, nargs="+", required=True)
    parser.add_argument("--cpus", help="Number of CPUs", type=int, default=1)

    args = parser.parse_args()

    step00.check_suffix(filename=args.output, suffixes={".parquet"})
    step00.check_cpus(cpus=args.cpus)
    assert (len(args.input) == len(args.names)), f"{len(args.input)} inputs vs {len(args.names)} names!!"
    assert (len(set(args.names)) == len(args.names)), f"Duplicated names: {args.names}!!"
    assert (not os.path.isfile(path=args.output)), f"{args.output} is a file, not a directory!!"

    notebook = notebook_pdf.Notebook(title="CpG methylation per cell", script=__file__, packages=("numpy", "pandas", "pyarrow"))

    with notebook.cell(title="List ALLC files"):
        files: typing.List[str] = list()
        individuals: typing.List[str] = list()
        for directory, name in zip(args.input, args.names):
            individual_files = sorted(glob.glob(pathname=f"{directory}/*.allc.*.tsv.gz"))
            assert individual_files, f"{name}: no ALLC file in {directory}!!"
            files.extend(individual_files)
            individuals.extend([name] * len(individual_files))
            print(name, len(individual_files), "cells:", directory)
        print("Total cells:", len(files), "/ CPUs:", args.cpus)

        samples = [cell_name(filename=file) for file in files]
        assert (len(set(samples)) == len(samples)), "Duplicated cells!!"

    with notebook.cell(title="Write Parquet dataset", note=f"One row per CG-context ALLC row (a CpG cytosine on one strand). Columns: Sample (cell name), Chromosome, Start and End (0-based half-open, BED: Start = ALLC position - 1, End = ALLC position), Beta (mc / cov, float64), Depth (cov). The dataset is partitioned by individual ({step00.sample_column}=<name>/part-0.parquet); reading the directory adds {step00.sample_column} as a column. Each cell is one row group, so filters on Sample skip other cells. Encoding: zstd; dictionary for Sample, Chromosome and Beta; delta for Start, End and Depth. Cells are written in --names order, files sorted by name within each individual, rows in ALLC order."):
        partial = f"{args.output}.partial"
        if os.path.isdir(s=partial):
            shutil.rmtree(path=partial)

        summary_rows: typing.List[typing.Dict[str, typing.Any]] = list()
        current: typing.Optional[str] = None
        writer: typing.Optional[pyarrow.parquet.ParquetWriter] = None
        try:
            with multiprocessing.Pool(processes=args.cpus) as pool:
                for individual, (table, summary) in zip(individuals, tqdm.tqdm(iterable=pool.imap(func=convert_cell, iterable=files, chunksize=1), total=len(files), postfix=step00.main_file())):
                    if individual != current:
                        if writer is not None:
                            writer.close()
                        partition = f"{partial}/{step00.sample_column}={individual}"
                        os.makedirs(name=partition)
                        writer = pyarrow.parquet.ParquetWriter(where=f"{partition}/part-0.parquet", schema=schema, **writer_options)
                        current = individual
                    if table.num_rows > 0:
                        writer.write_table(table=table.cast(target_schema=schema), row_group_size=table.num_rows)
                    summary_rows.append(summary)
        finally:
            if writer is not None:
                writer.close()

        if os.path.isdir(s=args.output):
            shutil.rmtree(path=args.output)
        os.replace(src=partial, dst=args.output)

        summary_data = pandas.DataFrame(data=summary_rows)
        summary_data.insert(loc=1, column=step00.sample_column, value=individuals)
        assert (summary_data["Sample"].tolist() == samples), "Cell order changed!!"
        summary_data["pooled_beta"] = summary_data["mc"] / summary_data["depth"]
        print("Rows written:", int(summary_data["rows"].sum()), "/ Non-CG rows dropped:", int(summary_data["non_cg_rows"].sum()), "/ Cells without CG rows:", int((summary_data["rows"] == 0).sum()))
        print("Output size (GiB):", round(number=directory_size(path=args.output) / 1024 ** 3, ndigits=3))

    with notebook.cell(title="Check Parquet files"):
        for individual in args.names:
            metadata = pyarrow.parquet.ParquetFile(source=f"{args.output}/{step00.sample_column}={individual}/part-0.parquet").metadata
            expected = summary_data.loc[(summary_data[step00.sample_column] == individual)]
            assert (metadata.num_rows == expected["rows"].sum()), f"{individual}: row count differs!!"
            assert (metadata.num_row_groups == (expected["rows"] > 0).sum()), f"{individual}: row group count differs!!"
            print(individual, "rows:", metadata.num_rows, "/ row groups (cells):", metadata.num_row_groups)

    with notebook.cell(title="Summary per individual", note="Per-cell statistics of the rows written; pooled_beta = sum(mc) / sum(Depth) over all rows of a cell."):
        print(summary_data.groupby(by=step00.sample_column, sort=False)[["rows", "depth", "pooled_beta"]].describe().T)

    with notebook.cell(title="Read back with pandas"):
        print(pandas.read_parquet(path=args.output, filters=[("Sample", "==", samples[0])]).head(n=10))

    notebook.write_pdf(path=args.output)

