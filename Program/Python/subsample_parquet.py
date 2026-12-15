import argparse
import glob
import os
import shutil
import typing

import numpy
import pandas
import pyarrow
import pyarrow.parquet
import tqdm

import notebook_pdf
import step00

writer_options = {"compression": "zstd", "use_dictionary": ["Sample", "Chromosome", "Beta"], "column_encoding": {"Start": "DELTA_BINARY_PACKED", "End": "DELTA_BINARY_PACKED", "Depth": "DELTA_BINARY_PACKED"}, "write_statistics": True}


def directory_size(path: str) -> int:
    return sum(os.path.getsize(filename=f"{root}/{name}") for root, _, names in os.walk(top=path) for name in names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("input", help="Input Parquet dataset directory from Step 05 (.parquet)", type=str)
    parser.add_argument("output", help="Output Parquet dataset directory (.parquet)", type=str)
    parser.add_argument("--fraction", help="Fraction of rows kept in each cell", type=float, default=0.001)
    parser.add_argument("--seed", help="Random seed", type=int, default=42)

    args = parser.parse_args()

    step00.check_suffix(filename=args.input, suffixes={".parquet"})
    step00.check_suffix(filename=args.output, suffixes={".parquet"})
    assert (0.0 < args.fraction <= 1.0), "Fraction must be in (0, 1]!!"
    assert os.path.isdir(s=args.input), f"{args.input} is not a directory!!"
    assert (not os.path.isfile(path=args.output)), f"{args.output} is a file, not a directory!!"
    assert (os.path.abspath(path=args.input) != os.path.abspath(path=args.output)), "Input and output are the same!!"

    notebook = notebook_pdf.Notebook(title="Subsample Parquet dataset", script=__file__, packages=("numpy", "pandas", "pyarrow"))

    with notebook.cell(title="List partitions"):
        files = sorted(glob.glob(pathname=f"{args.input}/*=*/part-0.parquet"))
        assert files, f"No partition file in {args.input}!!"
        for file in files:
            metadata = pyarrow.parquet.ParquetFile(source=file).metadata
            print(os.path.basename(p=os.path.dirname(p=file)), "rows:", metadata.num_rows, "/ row groups (cells):", metadata.num_row_groups)
        print("Fraction:", args.fraction, "/ Seed:", args.seed)

    with notebook.cell(title="Subsample rows per cell", note=f"Each row group holds one cell. In each row group, round({args.fraction} x rows) rows (at least one) are drawn without replacement with numpy.random.default_rng(seed={args.seed}), and the drawn rows keep their input order. Row groups are visited in file order, so the same input, fraction and seed give the same output. Schema, encodings and partitioning follow the input."):
        generator = numpy.random.default_rng(seed=args.seed)
        partial = f"{args.output}.partial"
        if os.path.isdir(s=partial):
            shutil.rmtree(path=partial)

        summary_rows: typing.List[typing.Dict[str, typing.Any]] = list()
        writer: typing.Optional[pyarrow.parquet.ParquetWriter] = None
        try:
            for file in tqdm.tqdm(iterable=files, postfix=step00.main_file()):
                partition = os.path.basename(p=os.path.dirname(p=file))
                source = pyarrow.parquet.ParquetFile(source=file)
                os.makedirs(name=f"{partial}/{partition}")
                writer = pyarrow.parquet.ParquetWriter(where=f"{partial}/{partition}/part-0.parquet", schema=source.schema_arrow, **writer_options)
                for index in tqdm.tqdm(iterable=range(source.metadata.num_row_groups), leave=False, postfix=step00.main_file()):
                    table = source.read_row_group(i=index)
                    samples = table["Sample"].unique().to_pylist()
                    assert (len(samples) == 1), f"{file} row group {index}: {len(samples)} cells!!"
                    n_keep = max(1, int(table.num_rows * args.fraction + 0.5))
                    keep = numpy.sort(a=generator.choice(a=table.num_rows, size=n_keep, replace=False))
                    writer.write_table(table=table.take(indices=keep), row_group_size=n_keep)
                    summary_rows.append({"Sample": samples[0], "Partition": partition, "input_rows": table.num_rows, "output_rows": n_keep})
                writer.close()
                writer = None
        finally:
            if writer is not None:
                writer.close()

        if os.path.isdir(s=args.output):
            shutil.rmtree(path=args.output)
        os.replace(src=partial, dst=args.output)

        summary_data = pandas.DataFrame(data=summary_rows)
        print("Cells:", len(summary_data), "/ Input rows:", int(summary_data["input_rows"].sum()), "/ Output rows:", int(summary_data["output_rows"].sum()), "/ Realized fraction:", float(summary_data["output_rows"].sum() / summary_data["input_rows"].sum()))
        print("Output size (GiB):", round(number=directory_size(path=args.output) / 1024 ** 3, ndigits=4))

    with notebook.cell(title="Check Parquet files"):
        for partition, expected in summary_data.groupby(by="Partition", sort=False):
            metadata = pyarrow.parquet.ParquetFile(source=f"{args.output}/{partition}/part-0.parquet").metadata
            assert (metadata.num_rows == expected["output_rows"].sum()), f"{partition}: row count differs!!"
            assert (metadata.num_row_groups == len(expected)), f"{partition}: row group count differs!!"
            print(partition, "rows:", metadata.num_rows, "/ row groups (cells):", metadata.num_row_groups)

    with notebook.cell(title="Summary per partition"):
        print(summary_data.groupby(by="Partition", sort=False)[["input_rows", "output_rows"]].describe().T)

    with notebook.cell(title="Read back with pandas"):
        print(pandas.read_parquet(path=args.output, filters=[("Sample", "==", summary_data["Sample"].iloc[0])]).head(n=10))

    notebook.write_pdf(path=args.output)
